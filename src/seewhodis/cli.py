"""Command-line interface for seewhodis."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

from seewhodis.adapters.base import ModelAdapter
from seewhodis.adapters.bundle import (
    ModelBundle,
    build_adapter,
    build_image_folder_loader,
    build_preprocess,
    load_weights,
    resolve_model_from_factory,
)
from seewhodis.contracts import IMAGENET_MEAN, IMAGENET_STD, validate_bundle
from seewhodis.jlens import VisionJLensAnalyzer
from seewhodis.layercam import CAMMode, LayerCAMAnalyzer
from seewhodis.metrics import WorkspaceEvaluator, spatial_cosine_sim
from seewhodis.objectives import SaliencyObjective, resolve_objective
from seewhodis.render import (
    render_layer_map,
    render_storyboard,
    render_trajectory_gif,
    render_trajectory_plot,
)


def _select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _add_model_source_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--bundle", type=Path, default=None, help="Path to BundleContract directory."
    )
    parser.add_argument(
        "--model-factory", type=str, default=None, help="e.g. timm:resnet50 or pkg:fn."
    )
    parser.add_argument("--arch", type=str, default="cnn", help="cnn | swin | vit | custom.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Optional checkpoint override (.safetensors/.pt).",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        default=224,
        help="Square input size when not using --bundle.",
    )
    parser.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda | mps.")
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow executing colocated bundle model.py files.",
    )


def _load_source(
    args: argparse.Namespace,
    validate_model: bool = True,
) -> tuple[ModelBundle | None, ModelAdapter, object, torch.device, tuple[int, int, int]]:
    device = _select_device(args.device)
    if args.bundle is not None:
        bundle = ModelBundle.load(
            args.bundle,
            weights_path=args.weights,
            device=device,
            validate=validate_model,
            trust_remote_code=args.trust_remote_code,
        )
        return bundle, bundle.adapter, bundle.preprocess, device, bundle.manifest.input_size

    if args.model_factory is None:
        raise ValueError("Provide either --bundle or --model-factory.")

    model = resolve_model_from_factory(args.model_factory, {})
    if args.weights is not None:
        load_weights(model, args.weights, device=device)
    else:
        model.to(device).eval()

    input_size = (3, int(args.input_size), int(args.input_size))
    adapter = build_adapter(args.arch, model)
    if validate_model:
        adapter.validate(input_size)
    preprocess = build_preprocess(input_size, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    return None, adapter, preprocess, device, input_size


def _encode_image(
    model: torch.nn.Module,
    preprocess: object,
    path: Path,
    device: torch.device,
) -> torch.Tensor:
    with Image.open(path) as img:
        tensor = preprocess(img.convert("RGB")).unsqueeze(0).to(device)  # type: ignore[operator]
    with torch.no_grad():
        return model(tensor)[0].detach().cpu()


def _resolve_target_for_image(
    args: argparse.Namespace,
    bundle: ModelBundle | None,
    adapter: ModelAdapter,
    preprocess: object,
    device: torch.device,
) -> tuple[Image.Image, torch.Tensor, SaliencyObjective]:
    target_vec: torch.Tensor | None = None
    confuser_vec: torch.Tensor | None = None

    if getattr(args, "probe_idx", None) is not None:
        if bundle is None or not bundle.probes:
            raise ValueError("--probe-idx requires a --bundle containing probe_triplets.json.")
        probe = bundle.probes[args.probe_idx]
        img_path = Path(probe.image_path)
        if not img_path.is_absolute():
            img_path = bundle.bundle_dir / img_path
        if probe.true_id:
            target_vec = bundle.gallery_vector_for_id(probe.true_id)
        if probe.confuser_id:
            confuser_vec = bundle.gallery_vector_for_id(probe.confuser_id)
    else:
        if args.image is None:
            raise ValueError("Provide --image (or --probe-idx with --bundle).")
        img_path = Path(args.image)
        if args.target_image is not None:
            target_vec = _encode_image(adapter.model, preprocess, Path(args.target_image), device)
        if args.confuser_image is not None:
            confuser_vec = _encode_image(
                adapter.model, preprocess, Path(args.confuser_image), device
            )

    with Image.open(img_path) as img:
        orig_img = img.convert("RGB")
    x = preprocess(orig_img).unsqueeze(0).to(device)  # type: ignore[operator]
    alpha = args.alpha if args.mode in ("finercam", "both", "jlens") else 0.0
    obj = resolve_objective(
        target_vec=target_vec,
        confuser_vec=confuser_vec,
        alpha=alpha,
        target_class=getattr(args, "target_class", None),
        confuser_class=getattr(args, "confuser_class", None),
    )
    return orig_img, x, obj


def _cmd_validate(args: argparse.Namespace) -> int:
    if args.bundle is not None:
        manifest = validate_bundle(
            args.bundle,
            require_calib=args.require_calib,
            require_probes=args.require_probes,
        )
        print(f"Contract valid: arch={manifest.arch_family}, input_size={manifest.input_size}")
    bundle, adapter, _, _, input_size = _load_source(args, validate_model=False)
    acts = adapter.validate(input_size)
    print(f"Runtime validation passed: {len(acts)} hooked layers verified on {input_size}.")
    if bundle is not None:
        print(
            f"Bundle assets: calib_records={len(bundle.calib_records)}, probes={len(bundle.probes)}"
        )
    return 0


def _cmd_layers(args: argparse.Namespace) -> int:
    _, adapter, _, device, input_size = _load_source(args, validate_model=False)
    dummy = torch.zeros((1, *input_size), device=device)
    _, acts = adapter.capture_activations(dummy)
    print(f"{'Stage':<6} {'Layout':<11} {'Shape [B,C,H,W]':<22} {'Name'}")
    for spec in adapter.hook_specs:
        shape = tuple(acts[spec.name].spatial.shape)
        print(f"{spec.stage_idx:<6} {spec.layout:<11} {str(shape):<22} {spec.name}")
    return 0


def _cmd_fit(args: argparse.Namespace) -> int:
    bundle, adapter, preprocess, _, _ = _load_source(args, validate_model=True)
    if args.calib_dir is not None:
        calib_loader = build_image_folder_loader(
            args.calib_dir,
            transform=preprocess,  # type: ignore[arg-type]
            batch_size=args.batch_size,
        )
    elif bundle is not None:
        calib_loader = bundle.make_calib_loader(
            batch_size=args.batch_size,
            max_samples=args.max_samples,
        )
    else:
        raise ValueError("Provide --calib-dir when fitting without a bundle calib_manifest.csv.")

    lens = VisionJLensAnalyzer(adapter)
    lens.fit(
        calib_loader,
        chunk_size=args.chunk_size,
        sketch_probes=args.sketch_probes,
        max_samples=args.max_samples,
        show_progress=args.show_progress,
    )
    saved = lens.save(args.output)
    print(f"Saved fitted Jacobian lens ({lens.state.num_samples} samples) to {saved}")  # type: ignore[union-attr]
    return 0


def _resolve_cam_mode(args: argparse.Namespace) -> CAMMode:
    if getattr(args, "cam_mode", None) is not None:
        return args.cam_mode  # type: ignore[return-value]
    if args.mode in ("gradcam", "signed_layercam", "layercam_abs"):
        return args.mode  # type: ignore[return-value]
    return "auto"


def _cmd_map(args: argparse.Namespace) -> int:
    bundle, adapter, preprocess, device, _ = _load_source(args, validate_model=True)
    orig_img, x, obj = _resolve_target_for_image(args, bundle, adapter, preprocess, device)

    if args.mode in ("layercam", "signed_layercam", "layercam_abs", "finercam", "gradcam"):
        cam_mode = _resolve_cam_mode(args)
        analyzer = LayerCAMAnalyzer(adapter, cam_mode=cam_mode)
        res = analyzer.attribute(
            x,
            objective=obj,
            layers=[args.layer],
            normalize_mode=args.normalize_mode,
        )
    elif args.mode == "jlens":
        if args.lens is None:
            raise ValueError("--mode jlens requires --lens <path>.")
        lens = VisionJLensAnalyzer.from_file(adapter, args.lens)
        res = lens.attribute(
            x,
            objective=obj,
            layers=[args.layer],
            center=args.center,
            activation_mode=args.jlens_activation,
            normalize_mode=args.jlens_normalize_mode or args.normalize_mode,
        )
    else:
        raise ValueError(f"Unsupported map mode {args.mode!r}.")

    title = f"{args.layer} ({args.mode})"
    render_layer_map(
        orig_img,
        res.maps[args.layer][0],
        title=title,
        output_path=args.output,
        alpha=args.alpha_overlay,
    )
    print(f"Saved layer map to {args.output}")
    return 0


def _cmd_gif(args: argparse.Namespace) -> int:
    bundle, adapter, preprocess, device, _ = _load_source(args, validate_model=True)
    orig_img, x, obj = _resolve_target_for_image(args, bundle, adapter, preprocess, device)

    cam_res = None
    jlens_res = None
    if args.mode in ("layercam", "signed_layercam", "layercam_abs", "finercam", "gradcam", "both"):
        cam_mode = _resolve_cam_mode(args)
        cam_res = LayerCAMAnalyzer(adapter, cam_mode=cam_mode).attribute(
            x, objective=obj, normalize_mode=args.normalize_mode
        )
    if args.mode in ("jlens", "both"):
        if args.lens is None:
            raise ValueError(f"--mode {args.mode} requires --lens <path>.")
        ref_maps = (
            cam_res.maps if cam_res is not None and args.jlens_activation == "auto" else None
        )
        jlens_res = VisionJLensAnalyzer.from_file(adapter, args.lens).attribute(
            x,
            objective=obj,
            center=args.center,
            activation_mode=args.jlens_activation,
            normalize_mode=args.jlens_normalize_mode or args.normalize_mode,
            reference_maps=ref_maps,
        )

    if args.mode in ("layercam", "signed_layercam", "layercam_abs", "finercam", "gradcam"):
        assert cam_res is not None
        primary_maps = {k: v[0] for k, v in cam_res.maps.items()}
        secondary_maps = None
        raw_shapes = cam_res.raw_shapes
        label_map = {
            "gradcam": "Grad-CAM",
            "finercam": "Finer-CAM",
            "signed_layercam": "Signed LayerCAM",
            "layercam_abs": "Abs LayerCAM",
        }
        primary_label = label_map.get(args.mode, "LayerCAM")
        secondary_label = ""
        metrics_seq = None
    elif args.mode == "jlens":
        assert jlens_res is not None
        primary_maps = {k: v[0] for k, v in jlens_res.maps.items()}
        secondary_maps = None
        raw_shapes = jlens_res.raw_shapes
        primary_label = "J-Lens"
        secondary_label = ""
        metrics_seq = None
    else:
        assert cam_res is not None and jlens_res is not None
        primary_maps = {k: v[0] for k, v in cam_res.maps.items()}
        secondary_maps = {k: v[0] for k, v in jlens_res.maps.items()}
        raw_shapes = cam_res.raw_shapes
        primary_label = "Finer-CAM" if args.alpha > 0 else "LayerCAM"
        secondary_label = "J-Lens"
        metrics_seq = [
            (spatial_cosine_sim(primary_maps[k], secondary_maps[k]), None)
            for k in primary_maps
        ]

    render_trajectory_gif(
        image=orig_img,
        primary_maps=primary_maps,
        secondary_maps=secondary_maps,
        output_path=args.output,
        raw_shapes=raw_shapes,
        layer_metrics=metrics_seq,
        primary_label=primary_label,
        secondary_label=secondary_label,
        duration_ms=args.duration_ms,
        alpha=args.alpha_overlay,
    )
    print(f"Saved animated GIF to {args.output}")

    if args.storyboard is not None:
        render_storyboard(
            image=orig_img,
            primary_maps=primary_maps,
            secondary_maps=secondary_maps,
            output_path=args.storyboard,
            raw_shapes=raw_shapes,
            primary_label=primary_label,
            secondary_label=secondary_label or "J-Lens",
            alpha=args.alpha_overlay,
        )
        print(f"Saved storyboard to {args.storyboard}")
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    if args.bundle is None:
        raise ValueError("seewhodis analyze requires --bundle.")
    bundle, adapter, _, _, _ = _load_source(args, validate_model=True)
    assert bundle is not None

    lens = VisionJLensAnalyzer(adapter)
    if args.lens is not None:
        lens.load(args.lens)
    else:
        lens.fit(bundle.make_calib_loader(batch_size=args.batch_size), chunk_size=args.chunk_size)

    cam = LayerCAMAnalyzer(adapter)
    evaluator = WorkspaceEvaluator(bundle, cam, lens)
    report = evaluator.run(
        max_probes=args.max_probes,
        alpha=args.alpha,
        compute_faithfulness=args.compute_faithfulness,
        jlens_activation_mode=args.jlens_activation,
        jlens_normalize_mode=args.jlens_normalize_mode,
        mask_background=args.mask_background,
        cam_mode=args.cam_mode,
    )
    out_path = Path(args.output)
    if out_path.suffix == ".csv":
        report.to_csv(out_path)
    else:
        report.to_parquet(out_path)
    print(f"Saved workspace report ({len(report.dataframe)} layers) to {out_path}")

    if args.plot is not None:
        render_trajectory_plot(report.dataframe, output_path=args.plot)
        print(f"Saved trajectory plot to {args.plot}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="seewhodis",
        description="Layer-wise vision saliency & Jacobian Lens CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate bundle contract, hooks, and gradients.")
    _add_model_source_args(p_val)
    p_val.add_argument("--require-calib", action="store_true")
    p_val.add_argument("--require-probes", action="store_true")

    p_layers = sub.add_parser("layers", help="List discovered/configured hooked layers.")
    _add_model_source_args(p_layers)

    p_fit = sub.add_parser("fit", help="Fit and save a Vision Jacobian Lens.")
    _add_model_source_args(p_fit)
    p_fit.add_argument("--calib-dir", type=Path, default=None)
    p_fit.add_argument("--output", type=Path, required=True)
    p_fit.add_argument("--batch-size", type=int, default=32)
    p_fit.add_argument("--chunk-size", type=int, default=32)
    p_fit.add_argument("--sketch-probes", type=int, default=None)
    p_fit.add_argument("--max-samples", type=int, default=None)
    p_fit.add_argument("--show-progress", action="store_true")

    for cmd_name in ("map", "gif"):
        p_vis = sub.add_parser(cmd_name, help=f"Render {cmd_name} visualization.")
        _add_model_source_args(p_vis)
        p_vis.add_argument("--lens", type=Path, default=None)
        p_vis.add_argument("--image", type=Path, default=None)
        p_vis.add_argument("--probe-idx", type=int, default=None)
        p_vis.add_argument("--target-image", type=Path, default=None)
        p_vis.add_argument("--confuser-image", type=Path, default=None)
        p_vis.add_argument("--target-class", type=int, default=None)
        p_vis.add_argument("--confuser-class", type=int, default=None)
        p_vis.add_argument("--alpha", type=float, default=0.5, help="Contrastive Finer-CAM weight.")
        p_vis.add_argument(
            "--alpha-overlay", type=float, default=0.45, help="Heatmap overlay opacity."
        )
        p_vis.add_argument(
            "--center",
            choices=["calib_mean", "spatial_mean", "none"],
            default="calib_mean",
            help="Spatial activation centering for J-Lens maps.",
        )
        p_vis.add_argument(
            "--normalize-mode",
            choices=["per_layer", "global"],
            default=None,
            help="Heatmap normalization across spatial layers ('per_layer' or 'global').",
        )
        p_vis.add_argument(
            "--jlens-normalize-mode",
            choices=["per_layer", "global"],
            default=None,
            help="Override heatmap normalization for J-Lens maps ('per_layer' or 'global').",
        )
        p_vis.add_argument(
            "--jlens-activation",
            choices=["relu", "abs", "signed", "auto"],
            default="relu",
            help="Projection sign handling for J-Lens maps.",
        )
        p_vis.add_argument(
            "--cam-mode",
            choices=["layercam", "signed_layercam", "layercam_abs", "gradcam", "auto"],
            default=None,
            help="Override gradient CAM formulation ('auto' selects signed_layercam on ViTs).",
        )
        p_vis.add_argument("--output", type=Path, required=True)
        if cmd_name == "map":
            p_vis.add_argument("--layer", type=str, required=True)
            p_vis.add_argument(
                "--mode",
                choices=[
                    "layercam",
                    "signed_layercam",
                    "layercam_abs",
                    "finercam",
                    "gradcam",
                    "jlens",
                ],
                default="layercam",
            )
        else:
            p_vis.add_argument(
                "--mode",
                choices=[
                    "layercam",
                    "signed_layercam",
                    "layercam_abs",
                    "finercam",
                    "gradcam",
                    "jlens",
                    "both",
                ],
                default="both",
            )
            p_vis.add_argument("--duration-ms", type=int, default=400)
            p_vis.add_argument("--storyboard", type=Path, default=None)

    p_ana = sub.add_parser("analyze", help="Run quantitative Global Identity Workspace evaluation.")
    _add_model_source_args(p_ana)
    p_ana.add_argument("--lens", type=Path, default=None)
    p_ana.add_argument("--output", type=Path, required=True)
    p_ana.add_argument("--plot", type=Path, default=None)
    p_ana.add_argument("--batch-size", type=int, default=32)
    p_ana.add_argument("--chunk-size", type=int, default=32)
    p_ana.add_argument("--max-probes", type=int, default=None)
    p_ana.add_argument("--alpha", type=float, default=0.5)
    p_ana.add_argument("--compute-faithfulness", action="store_true")
    p_ana.add_argument(
        "--jlens-activation",
        choices=["relu", "abs", "signed", "auto"],
        default="relu",
        help="Projection sign handling for J-Lens evaluation.",
    )
    p_ana.add_argument(
        "--jlens-normalize-mode",
        choices=["per_layer", "global"],
        default=None,
        help="Heatmap normalization for J-Lens maps ('per_layer' or 'global').",
    )
    p_ana.add_argument(
        "--mask-background",
        action="store_true",
        help="Mask J-Lens heatmaps to probe foreground before normalization.",
    )
    p_ana.add_argument(
        "--cam-mode",
        choices=["layercam", "signed_layercam", "layercam_abs", "gradcam", "auto"],
        default=None,
        help="Gradient CAM formulation ('auto' selects signed_layercam on ViTs).",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch = {
        "validate": _cmd_validate,
        "layers": _cmd_layers,
        "fit": _cmd_fit,
        "map": _cmd_map,
        "gif": _cmd_gif,
        "analyze": _cmd_analyze,
    }
    return dispatch[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
