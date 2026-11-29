#!/usr/bin/env python3
"""Resumable private Hugging Face Hub backup helper."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional

from huggingface_hub import HfApi


def upload_artifact(
    local_path: str,
    repo_id: str,
    path_in_repo: str,
    token: Optional[str] = None,
    repo_type: str = "model",
) -> bool:
    """Upload a local file to a private Hugging Face Hub repository.

    Never raises on missing token or transient network errors.
    """
    resolved_token = token or os.environ.get("HF_TOKEN")
    if not resolved_token:
        print("[hf_sync] warning: HF_TOKEN not set; skipping upload.")
        return False

    local_file = Path(local_path)
    if not local_file.is_file():
        print(f"[hf_sync] warning: local file not found: {local_path}")
        return False

    try:
        api = HfApi(token=resolved_token)
        api.create_repo(
            repo_id=repo_id,
            repo_type=repo_type,
            private=True,
            exist_ok=True,
        )
        api.upload_file(
            path_or_fileobj=str(local_file),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type=repo_type,
        )
        print(f"[hf_sync] uploaded {local_path} -> {repo_id}/{path_in_repo}")
        return True
    except Exception as exc:
        print(f"[hf_sync] warning: upload failed for {local_path}: {exc}")
        return False


def download_artifact(
    repo_id: str,
    path_in_repo: str,
    local_dir: str,
    token: Optional[str] = None,
    repo_type: str = "model",
) -> bool:
    """Download a file from a Hugging Face Hub repository to a local directory.

    Never raises on missing token or transient network errors.
    """
    resolved_token = token or os.environ.get("HF_TOKEN")
    if not resolved_token:
        print("[hf_sync] warning: HF_TOKEN not set; skipping download.")
        return False

    try:
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        api = HfApi(token=resolved_token)
        api.hf_hub_download(
            repo_id=repo_id,
            filename=path_in_repo,
            local_dir=local_dir,
            repo_type=repo_type,
        )
        print(f"[hf_sync] downloaded {repo_id}/{path_in_repo} -> {local_dir}")
        return True
    except Exception as exc:
        print(f"[hf_sync] warning: download failed for {repo_id}/{path_in_repo}: {exc}")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload or download an artifact with a private HF Hub repo.")
    parser.add_argument("--action", choices=("upload", "download"), default="upload", help="Action to perform (default: upload)")
    parser.add_argument("--repo", required=True, help="HF repo ID (e.g. 3DBarath/bfg-diff-ckpts)")
    parser.add_argument("--file", required=True, help="Local file path (upload) or local directory (download)")
    parser.add_argument("--dest", required=True, help="Path inside the HF repo")
    parser.add_argument("--repo_type", default="model", help="HF repo type (default: model)")
    parser.add_argument("--token", default=None, help="Optional HF token (defaults to HF_TOKEN env)")
    args = parser.parse_args()

    if args.action == "download":
        ok = download_artifact(
            repo_id=args.repo,
            path_in_repo=args.dest,
            local_dir=args.file,
            token=args.token,
            repo_type=args.repo_type,
        )
    else:
        ok = upload_artifact(
            local_path=args.file,
            repo_id=args.repo,
            path_in_repo=args.dest,
            token=args.token,
            repo_type=args.repo_type,
        )
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
