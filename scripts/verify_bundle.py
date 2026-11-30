"""Generic end-to-end verification script for any BundleContract directory."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from PIL import Image

from seewhodis import (
    LayerCAMAnalyzer,
    ModelBundle,
    VisionJLensAnalyzer,
    WorkspaceEvaluator,
    render_layer_map,
    render_storyboard,
    render_trajectory_gif,
    render_trajectory_plot,
    spatial_cosine_sim,
)
from seewhodis.objectives import resolve_objective


def _load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


def _pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    _load_dotenv(repo_root / ".env")

    parser = argparse.ArgumentParser(description="Verify a seewhodis bundle end-to-end.")
    parser.add_argument(
        "--bundle",
        type=Path,
        default=Path(os.environ["SEEWHODIS_BUNDLE_DIR"]) if os.environ.get("SEEWHODIS_BUNDLE_DIR") else None,
        help="Path to a BundleContract directory (or set SEEWHODIS_BUNDLE_DIR).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("SEEWHODIS_OUTPUT_DIR", "./outputs")),
        help="Output directory for lens, heatmaps, GIFs, and Parquet metrics.",
    )
    parser.add_argument("--probe-idx", type=int, default=0)
    parser.add_argument("--max-probes", type=int, default=16)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()

    if args.bundle is None:
        parser.error("Provide --bundle or set SEEWHODIS_BUNDLE_DIR.")

    device = _pick_device(args.device)
    bundle = ModelBundle.load(
        args.bundle,
        device=device,
        validate=True,
        trust_remote_code=args.trust_remote_code,
    )
    print(f"Validated {len(bundle.adapter.layer_names)} layers on {device}: {bundle.adapter.layer_names}")

    out_dir = args.output_dir / args.bundle.name
    out_dir.mkdir(parents=True, exist_ok=True)
    lens_path = out_dir / "lens.pt"

    lens = VisionJLensAnalyzer(bundle.adapter)
    lens.fit(
        bundle.make_calib_loader(batch_size=16),
        chunk_size=32,
        cache_path=lens_path,
        overwrite_cache=True,
        show_progress=True,
    )
    cam = LayerCAMAnalyzer(bundle.adapter, cam_mode="layercam")
    gradcam = LayerCAMAnalyzer(bundle.adapter, cam_mode="gradcam")

    if bundle.probes:
        probe = bundle.probes[args.probe_idx]
        img_path = Path(probe.image_path)
        if not img_path.is_absolute():
            img_path = bundle.bundle_dir / img_path
        with Image.open(img_path) as img:
            orig_img = img.convert("RGB")
        x = bundle.preprocess(orig_img).unsqueeze(0).to(device)

        target_vec = bundle.gallery_vector_for_id(probe.true_id) if probe.true_id else None
        confuser_vec = bundle.gallery_vector_for_id(probe.confuser_id) if probe.confuser_id else None
        obj_cam = resolve_objective(target_vec=target_vec)
        obj_finer = resolve_objective(target_vec=target_vec, confuser_vec=confuser_vec, alpha=0.5)

        cam_res = cam.attribute(x, objective=obj_cam)
        grad_res = gradcam.attribute(x, objective=obj_cam)
        finer_res = cam.attribute(x, objective=obj_finer)
        jlens_res = lens.attribute(x, objective=obj_finer)

        layers_dir = out_dir / "layers"
        for layer_name in bundle.adapter.layer_names:
            safe_name = layer_name.replace(".", "_")
            render_layer_map(orig_img, cam_res.maps[layer_name][0], title=f"{layer_name} (LayerCAM)", output_path=layers_dir / f"{safe_name}_layercam.png")
            render_layer_map(orig_img, grad_res.maps[layer_name][0], title=f"{layer_name} (Grad-CAM)", output_path=layers_dir / f"{safe_name}_gradcam.png")
            render_layer_map(orig_img, finer_res.maps[layer_name][0], title=f"{layer_name} (Finer-CAM)", output_path=layers_dir / f"{safe_name}_finercam.png")
            render_layer_map(orig_img, jlens_res.maps[layer_name][0], title=f"{layer_name} (J-Lens)", output_path=layers_dir / f"{safe_name}_jlens.png")

        finer_maps = {k: v[0] for k, v in finer_res.maps.items()}
        jlens_maps = {k: v[0] for k, v in jlens_res.maps.items()}
        cos_hist = [(spatial_cosine_sim(finer_maps[k], jlens_maps[k]), None) for k in finer_maps]
        render_trajectory_gif(
            orig_img,
            finer_maps,
            secondary_maps=jlens_maps,
            output_path=out_dir / "traj_both.gif",
            raw_shapes=finer_res.raw_shapes,
            layer_metrics=cos_hist,
            primary_label="Finer-CAM",
            secondary_label="J-Lens",
        )
        render_storyboard(
            orig_img,
            finer_maps,
            secondary_maps=jlens_maps,
            output_path=out_dir / "storyboard.png",
            raw_shapes=finer_res.raw_shapes,
            primary_label="Finer-CAM",
            secondary_label="J-Lens",
            max_cols=None,
            cols_per_row=6,
        )

        report = WorkspaceEvaluator(bundle, cam, lens).run(max_probes=args.max_probes)
        report.to_parquet(out_dir / "metrics.parquet")
        render_trajectory_plot(report.dataframe, output_path=out_dir / "trajectories.png")
        print(report.dataframe[["layer_name", "jlens_map", "spatial_cosine_sim", "erank"]].to_string(index=False))

    print(f"Verification outputs written to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
