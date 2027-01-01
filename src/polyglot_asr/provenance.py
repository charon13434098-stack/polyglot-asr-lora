"""Record which code, libraries, and hardware produced a training or evaluation run."""

from __future__ import annotations

import platform
import subprocess
from collections.abc import Iterable
from importlib import metadata
from pathlib import Path
from typing import Any

TRACKED_PACKAGES = (
    "torch",
    "transformers",
    "tokenizers",
    "peft",
    "accelerate",
    "datasets",
    "qwen-asr",
    "faster-whisper",
    "ctranslate2",
    "mlx-whisper",
    "opencc-python-reimplemented",
)


def library_versions(packages: Iterable[str] = TRACKED_PACKAGES) -> dict[str, str]:
    """Versions of the given distributions; packages that are not installed are left out."""
    versions: dict[str, str] = {}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def git_revision() -> dict[str, Any] | None:
    """Commit and dirty flag of the checkout this package runs from, or None outside a checkout."""
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        return None

    def _git(*args: str) -> str:
        done = subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, check=True, timeout=15
        )
        return done.stdout.strip()

    try:
        return {
            "commit": _git("rev-parse", "HEAD"),
            "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        }
    except (OSError, subprocess.SubprocessError):
        return None


def accelerator_name() -> str | None:
    """Name of the device PyTorch would use, or None when PyTorch is not installed."""
    try:
        import torch
    except ImportError:
        return None
    if torch.cuda.is_available():
        return str(torch.cuda.get_device_name(0))
    return "mps" if torch.backends.mps.is_available() else "cpu"


def environment_record() -> dict[str, Any]:
    """Everything above in one JSON-serializable mapping. Contains no paths, hosts, or user names."""
    return {
        "python": platform.python_version(),
        "accelerator": accelerator_name(),
        "git": git_revision(),
        "libraries": library_versions(),
    }
