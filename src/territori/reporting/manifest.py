from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

from territori import __version__
from territori.utils import canonical_json_bytes, sha256_file


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def git_commit(project_root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def build_manifest(
    *,
    project_root: Path,
    command: list[str],
    mode: str,
    seed: int,
    inputs: Iterable[Path],
    outputs: Iterable[Path],
    config_hash: str,
    status: str,
    determinism: dict[str, Any],
    output_root: Path | None = None,
) -> dict[str, Any]:
    def records(paths: Iterable[Path], *, relative_to: Path | None = None) -> list[dict[str, Any]]:
        result = []
        resolved_base = None if relative_to is None else relative_to.resolve()
        for path in sorted({item.resolve() for item in paths}, key=str):
            display = str(path)
            if resolved_base is not None:
                try:
                    display = str(path.relative_to(resolved_base))
                except ValueError:
                    pass
            result.append(
                {
                    "path": display,
                    "exists": path.is_file(),
                    "size_bytes": path.stat().st_size if path.is_file() else None,
                    "sha256": sha256_file(path) if path.is_file() else None,
                }
            )
        return result

    return {
        "schema_version": 1,
        "generator_version": __version__,
        "status": status,
        "mode": mode,
        "seed": seed,
        "command": command,
        "config_sha256": config_hash,
        "inputs": records(inputs),
        "outputs": records(outputs, relative_to=output_root),
        "determinism": determinism,
        "environment": {
            "python": sys.version,
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "executable": sys.executable,
            "network_proxy_variables_present": sorted(
                key for key in os.environ if key.casefold().endswith("_proxy")
            ),
            "packages": {
                name: _package_version(name)
                for name in (
                    "networkx",
                    "numpy",
                    "openpyxl",
                    "pandas",
                    "scikit-learn",
                    "scipy",
                    "xlsxwriter",
                    "jsonschema",
                    "shapely",
                )
            },
            "git_commit": git_commit(project_root),
        },
    }


def write_manifest(path: Path, payload: dict[str, Any]) -> None:
    path.write_bytes(canonical_json_bytes(payload))
