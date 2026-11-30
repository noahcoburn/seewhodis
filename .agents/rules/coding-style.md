---
trigger: always_on
---

# Contributor Coding Style & Architecture Rules

- **Simplicity & Readability Over Brevity**: Write clear, straightforward Python with shallow nesting and early returns. Prefer explicit, readable loops and helper functions over clever one-liners or premature abstractions.
- **Minimal Concise Comments**: Write short, clear docstrings on public classes and functions. Only add inline comments when explaining a non-obvious mathematical invariant, autograd subtlety, or external contract—never narrate what the code is doing.
- **Standard Open-Source Layout**: Keep all library code inside `src/seewhodis/`, tests in `tests/`, and documentation in `docs/`. Never hardcode local filesystem paths or external repository imports inside `src/seewhodis/` or `tests/`.
- **Type Safety**: Use `from __future__ import annotations` and explicit type annotations on public signatures. Maintain `src/seewhodis/py.typed`.
- **PyTorch Hook & Autograd Safety**:
  - Never mutate hooked tensors in-place or silently accept `inplace=True` modules.
  - Always register and remove forward/backward hooks inside `try ... finally` blocks or context managers so models are never left with dangling hooks.
  - Separate queries (`attribute`, `project_embeddings`) from state mutation (`fit`, `load`).
