from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


def _resolve_dataset_root(slug: str, owner: str = "matteotocci") -> Path:
    candidates = [
        Path("/kaggle/input") / slug,
        Path("/kaggle/input/datasets") / owner / slug,
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Dataset '{owner}/{slug}' not found in {[str(p) for p in candidates]}."
    )


def _find_parent_of(root: Path, filename: str) -> Path:
    matches = sorted(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"'{filename}' not found anywhere under {root}.")
    return matches[0].parent


CODE_ROOT = _resolve_dataset_root("pcnsl-code")
CODE_DIR = _find_parent_of(CODE_ROOT, "run_autoencoder_nested_cv.py").parent

DATA_ROOT = _resolve_dataset_root("impainting-csv")
DATA_DIR = _find_parent_of(DATA_ROOT, "real_with_labels.csv")

OUT_DIR = Path("/kaggle/working/results/autoencoder_nested_cv")

print(f"Resolved CODE_DIR: {CODE_DIR}", flush=True)
print(f"Resolved DATA_DIR: {DATA_DIR}", flush=True)

env = {
    **os.environ,
    "PYTHONHASHSEED": "42",
    "PYTHONUNBUFFERED": "1",
    "PYTHONPATH": str(CODE_DIR),
    "CUDA_VISIBLE_DEVICES": "-1",
    "TF_DETERMINISTIC_OPS": "1",
    "TF_CPP_MIN_LOG_LEVEL": "2",
}

cmd = [
    sys.executable,
    str(CODE_DIR / "scripts" / "run_autoencoder_nested_cv.py"),
    "--config",
    str(CODE_DIR / "configs" / "experiment_config.yaml"),
    "--data-dir",
    str(DATA_DIR),
    "--real-file",
    "real_with_labels.csv",
    "--synth-file",
    "synthetic_with_labels.csv",
    "--attention-modes",
    "both",
    "--synthetic-ratio",
    "1.0",
    "--output-dir",
    str(OUT_DIR),
    "--verbose",
    "0",
]

subprocess.run(cmd, env=env, check=True)
