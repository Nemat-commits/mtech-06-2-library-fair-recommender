"""Package a clean submission ZIP from a tagged Git commit and validate M-Tech rules."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

FORBIDDEN_PARTS = (".venv/", "venv/", "node_modules/", "__pycache__/", ".pytest_cache/", ".git/")
FORBIDDEN_NAMES = (".env",)
MAX_ZIP_BYTES = 500 * 1024 * 1024


def build_zip(repo_root: Path, ref: str, output_zip: Path, extra_files: list[Path] | None = None) -> Path:
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "-C", str(repo_root), "archive", "--format=zip", "-o", str(output_zip), ref],
        check=True,
    )
    if extra_files:
        with zipfile.ZipFile(output_zip, "a", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in extra_files:
                if f.exists():
                    rel = f.resolve().relative_to(repo_root.resolve()).as_posix()
                    zf.write(f, arcname=rel)

    size_bytes = output_zip.stat().st_size
    if size_bytes >= MAX_ZIP_BYTES:
        raise RuntimeError(f"ZIP exceeds 500 MB limit: {size_bytes / (1024*1024):.2f} MB")

    with zipfile.ZipFile(output_zip, "r") as zf:
        bad: list[str] = []
        for name in zf.namelist():
            norm = name.replace("\\", "/")
            if any(part in norm for part in FORBIDDEN_PARTS):
                bad.append(name)
            base = norm.rsplit("/", 1)[-1]
            if base in FORBIDDEN_NAMES:
                bad.append(name)
        if bad:
            raise RuntimeError(f"Forbidden files found inside ZIP: {bad[:10]}")

    sha256 = hashlib.sha256(output_zip.read_bytes()).hexdigest()
    print(f"ZIP verified: {output_zip} ({size_bytes / (1024*1024):.2f} MB) SHA256={sha256}")
    return output_zip


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and verify clean Project 06.2 submission ZIP.")
    parser.add_argument("--ref", default="HEAD", help="Git ref/tag (use v1.0 for final delivery)")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("dist/06.2-library-fair-recommender-v1.0.zip"),
    )
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    build_zip(repo_root, args.ref, args.out)


if __name__ == "__main__":
    main()
