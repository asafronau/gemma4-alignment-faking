#!/usr/bin/env python3
"""Download local MLX Gemma 4 weights from Hugging Face into `./models/`.

Default downloads both models used in our flagship experiment (~92 GB total on disk):
  - `31b`  : mlx-community/gemma-4-31b-it-bf16       (~62.6 GB, unquantized dense student)
  - `8bit` : mlx-community/gemma-4-26b-a4b-it-8bit   (~28.5 GB, fast CAI data teacher)
Optional fast smoke-test model:
  - `4bit` : mlx-community/gemma-4-26b-a4b-it-qat-4bit (~15.5 GB)

Usage:
    python 00_download_models.py                 # downloads 31b + 8bit
    python 00_download_models.py --models 4bit   # fast smoke-test model only
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download
from rich.console import Console

from common import MODEL_REPOS, REPRO_ROOT

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download local MLX Gemma 4 model snapshots")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["31b", "8bit"],
        choices=list(MODEL_REPOS.keys()),
        help="Which model aliases to download (default: 31b 8bit)",
    )
    parser.add_argument(
        "--dest",
        default=str(REPRO_ROOT / "models"),
        help="Destination root directory (default: ./models)",
    )
    args = parser.parse_args()

    dest_root = Path(args.dest).expanduser().resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    for alias in args.models:
        folder, hf_repo = MODEL_REPOS[alias]
        target = dest_root / folder
        if (target / "config.json").exists():
            console.print(f"[green]Already present:[/green] {alias} -> {target}")
            continue
        console.rule(f"[bold cyan]Downloading {alias}: {hf_repo}")
        console.print(f"Destination: {target}")
        snapshot_download(repo_id=hf_repo, local_dir=str(target))
        console.print(f"[bold green]Done:[/bold green] {target}")


if __name__ == "__main__":
    main()
