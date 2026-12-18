"""Small runtime and artifact helpers."""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path
from shutil import which
from typing import Any


def activate_environment() -> None:
    """Expose conda DLLs and keep compiler/plot caches inside the project."""
    cache = Path(__file__).resolve().parent / "visualization" / "outputs" / ".cache"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(cache / "numba"))
    os.environ.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
    root = Path(sys.executable).resolve().parent
    directories = (
        root,
        root / "Library" / "mingw-w64" / "bin",
        root / "Library" / "usr" / "bin",
        root / "Library" / "bin",
        root / "Scripts",
        root / "bin",
    )
    existing = os.environ.get("PATH", "").split(os.pathsep)
    prefix = [str(path) for path in directories if path.is_dir()]
    os.environ["PATH"] = os.pathsep.join(
        prefix + [path for path in existing if path not in prefix]
    )
    os.environ.setdefault("CONDA_PREFIX", str(root))
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(requested: str):
    import torch

    if requested == "auto":
        requested = "cuda:0" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def resolve_rscript(value: str | None) -> Path:
    if value:
        return Path(value).expanduser().resolve()

    environment = Path(sys.executable).resolve().parent
    candidates = (
        environment / "Scripts" / "Rscript.exe",
        environment / "Library" / "bin" / "Rscript.exe",
        environment / "Lib" / "R" / "bin" / "Rscript.exe",
        environment / "bin" / "Rscript.exe",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    return Path(which("Rscript") or which("Rscript.exe") or "Rscript")


def atomic_csv(frame: Any, path: Path, *, index: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=index, encoding="utf-8-sig")
    temporary.replace(path)


def atomic_npy(array: Any, path: Path) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npy")
    np.save(temporary, array)
    temporary.replace(path)


def atomic_npz(path: Path, **arrays: Any) -> None:
    """Atomically write a compressed NumPy archive."""
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def reconstruction_paths(
    output_dir: Path, dataset: str, seed: int
) -> tuple[Path, Path]:
    root = output_dir / "expression"
    return (
        root / f"{dataset}_observed.npz",
        root / f"{dataset}_seed{seed}_reconstructed.npz",
    )


def save_reconstruction_outputs(
    adata: Any,
    output_dir: Path,
    dataset: str,
    seed: int,
    *,
    overwrite: bool = False,
) -> None:
    import numpy as np

    observed_path, reconstruction_path = reconstruction_paths(
        output_dir, dataset, seed
    )
    metadata = {
        "genes": np.asarray(adata.uns["reconstruction_genes"], dtype=np.str_),
        "barcodes": np.asarray(adata.obs_names.astype(str), dtype=np.str_),
    }
    if overwrite or not observed_path.is_file():
        atomic_npz(observed_path, expression=adata.obsm["feat"], **metadata)
    atomic_npz(
        reconstruction_path,
        expression=adata.obsm["reconstructed_expression"],
        **metadata,
    )
