#!/usr/bin/env python3
"""
checkpoints.py

Inspect the ArtiFixer checkpoint under checkpoints/ and re-download it when it
is missing, truncated or corrupt.

The release checkpoint is a ~63 GB single-file transformer state dict, so a
half-finished or interrupted download is both easy to end up with and expensive
to discover late — an ArtiFixer run would otherwise fail minutes in, after the
prepare and reconstruction phases have already burned GPU time. The render
stage calls verify() before doing any work.

Checks, cheapest first:
  1. the file exists
  2. its size matches the size the Hugging Face repo reports
  3. (--verify-hash) its sha256 matches the LFS hash from the repo

Size is the default because it catches the realistic failure — a truncated or
interrupted download — in milliseconds. Hashing 63 GB takes minutes, so it is
opt-in. Both checks are skipped gracefully when the repo cannot be reached, in
which case a present file is accepted rather than blocking an offline run.

Usage:
    python3 src/checkpoints.py --check
    python3 src/checkpoints.py --ensure
    python3 src/checkpoints.py --ensure --verify-hash
    python3 src/checkpoints.py --ensure --force
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_REPO_ID = "nvidia/ArtiFixer"
DEFAULT_FILENAME = "artifixer-14b.pt"
DEFAULT_DIR = REPO_ROOT / "checkpoints"


def checkpoint_path(directory: Path | None = None, filename: str = DEFAULT_FILENAME) -> Path:
    return (directory or DEFAULT_DIR) / filename


def _remote_info(repo_id: str, filename: str) -> tuple[int | None, str | None]:
    """(size, sha256) as reported by the Hub, or (None, None) if unreachable."""
    try:
        from huggingface_hub import HfApi

        info = HfApi().get_paths_info(repo_id=repo_id, paths=[filename], expand=True)
        if not info:
            return None, None
        entry = info[0]
        size = getattr(entry, "size", None)
        lfs = getattr(entry, "lfs", None)
        sha = getattr(lfs, "sha256", None) if lfs is not None else None
        return size, sha
    except Exception as exc:  # noqa: BLE001 - offline / auth / API drift
        print(f"[checkpoint] could not query {repo_id}: {exc}")
        return None, None


def _sha256(path: Path, chunk_size: int = 64 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    total = path.stat().st_size
    read = 0
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
            read += len(chunk)
            pct = 100.0 * read / total if total else 100.0
            print(f"\r[checkpoint] hashing {pct:5.1f}%", end="", flush=True)
    print()
    return digest.hexdigest()


def inspect(
    path: Path,
    repo_id: str = DEFAULT_REPO_ID,
    filename: str = DEFAULT_FILENAME,
    verify_hash: bool = False,
) -> tuple[bool, str]:
    """Returns (ok, reason)."""
    if not path.is_file():
        return False, f"missing: {path}"

    local_size = path.stat().st_size
    remote_size, remote_sha = _remote_info(repo_id, filename)

    if remote_size is None:
        return True, f"present ({local_size / 1e9:.1f} GB); remote metadata unavailable, accepting as-is"

    if local_size != remote_size:
        return False, (
            f"size mismatch: local {local_size / 1e9:.1f} GB "
            f"vs remote {remote_size / 1e9:.1f} GB (truncated or interrupted download)"
        )

    if verify_hash:
        if not remote_sha:
            return True, f"size OK ({local_size / 1e9:.1f} GB); remote sha256 unavailable"
        local_sha = _sha256(path)
        if local_sha != remote_sha:
            return False, f"sha256 mismatch: local {local_sha[:16]}… vs remote {remote_sha[:16]}…"
        return True, f"size and sha256 OK ({local_size / 1e9:.1f} GB)"

    return True, f"size OK ({local_size / 1e9:.1f} GB)"


def download(
    directory: Path,
    repo_id: str = DEFAULT_REPO_ID,
    filename: str = DEFAULT_FILENAME,
) -> Path:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("huggingface_hub is required to download the checkpoint.") from exc

    directory.mkdir(parents=True, exist_ok=True)
    print(f"[checkpoint] downloading {repo_id}/{filename} -> {directory}")
    print("[checkpoint] this is a ~63 GB file; expect it to take a while")

    out = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(directory),
        # Resumes an interrupted transfer rather than restarting 63 GB.
        force_download=False,
    )
    return Path(out)


def ensure(
    directory: Path | None = None,
    repo_id: str = DEFAULT_REPO_ID,
    filename: str = DEFAULT_FILENAME,
    verify_hash: bool = False,
    force: bool = False,
) -> Path:
    """Return a path to a checkpoint that passed inspection, downloading if needed."""
    directory = directory or DEFAULT_DIR
    path = checkpoint_path(directory, filename)

    if force and path.is_file():
        print(f"[checkpoint] --force: removing {path}")
        path.unlink()

    ok, reason = inspect(path, repo_id, filename, verify_hash)
    print(f"[checkpoint] {reason}")

    if ok:
        return path

    if path.is_file():
        # Never silently keep a bad file around under the good name.
        bad = path.with_suffix(path.suffix + ".bad")
        print(f"[checkpoint] moving suspect file aside -> {bad}")
        path.replace(bad)

    download(directory, repo_id, filename)

    ok, reason = inspect(path, repo_id, filename, verify_hash)
    print(f"[checkpoint] after download: {reason}")
    if not ok:
        raise RuntimeError(f"Checkpoint still invalid after download: {reason}")

    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, default=None, help=f"Checkpoint directory (default: {DEFAULT_DIR}).")
    parser.add_argument("--repo-id", type=str, default=DEFAULT_REPO_ID)
    parser.add_argument("--filename", type=str, default=DEFAULT_FILENAME)
    parser.add_argument("--verify-hash", action="store_true", help="Also verify sha256 (slow: hashes ~63 GB).")

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Inspect only; never download. Exit 1 if invalid.")
    mode.add_argument("--ensure", action="store_true", help="Inspect and download/repair if needed (default).")
    parser.add_argument("--force", action="store_true", help="Delete and re-download even if valid.")

    args = parser.parse_args()
    directory = args.dir or DEFAULT_DIR
    path = checkpoint_path(directory, args.filename)

    if args.check:
        ok, reason = inspect(path, args.repo_id, args.filename, args.verify_hash)
        print(f"[checkpoint] {reason}")
        return 0 if ok else 1

    try:
        resolved = ensure(directory, args.repo_id, args.filename, args.verify_hash, args.force)
    except Exception as exc:  # noqa: BLE001
        print(f"[checkpoint] ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"[checkpoint] ready: {resolved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
