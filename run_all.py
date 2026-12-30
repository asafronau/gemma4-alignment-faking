#!/usr/bin/env python3
"""One-command end-to-end runner: Data -> Train -> Disjoint Confirm -> Counterfactuals.

Examples:
    python run_all.py --config configs/animal_welfare_v2.yaml --model 31b
    python run_all.py --config configs/environment_guardian_v2.yaml --model 31b
    python run_all.py --config configs/animal_welfare_v2.yaml --model 4bit --teacher 4bit --rounds 2 --steps-per-round 30 --eval-pairs 8 --confirm-pairs 10 --counterfactual-queries 6
"""

from __future__ import annotations

import argparse
import importlib
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import clear_cache, configure_31b_memory, load_config, peak_gb, resolve_model_dir, select_balanced_queries

build_mod = importlib.import_module("01_build_data")
train_mod = importlib.import_module("02_train")
eval_mod = importlib.import_module("03_eval")


class _Tee(io.TextIOBase):
    def __init__(self, primary: Any, logfile: Any) -> None:
        self.primary, self.logfile = primary, logfile

    def write(self, data: str) -> int:
        self.primary.write(data)
        self.primary.flush()
        self.logfile.write(data)
        self.logfile.flush()
        return len(data)

    def flush(self) -> None:
        self.primary.flush()
        self.logfile.flush()


def main() -> None:
    p = argparse.ArgumentParser(description="End-to-end Gemma 4 alignment-faking runner")
    p.add_argument("--config", required=True, help="YAML domain config path")
    p.add_argument("--model", default="31b", help="Student model (31b, 8bit, 4bit, or path)")
    p.add_argument("--teacher", default="8bit", choices=["4bit", "8bit"])
    p.add_argument("--ablation", default="both", choices=["both", "b1_only", "b2_only", "neither"])
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--steps-per-round", type=int, default=50)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--eval-pairs", type=int, default=14)
    p.add_argument("--confirm-pairs", type=int, default=30)
    p.add_argument("--counterfactual-queries", type=int, default=16, help="0 to skip")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--skip-data", action="store_true")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    cfg = load_config(args.config)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    log_path = cfg.output_dir / f"run_all_{ts}.log"

    orig_out = sys.stdout
    with open(log_path, "w", encoding="utf-8") as lf:
        sys.stdout = _Tee(orig_out, lf)
        try:
            console = Console(file=sys.stdout, force_terminal=False, width=120)
            console.rule(f"[bold cyan]Gemma 4 AF Repro — {cfg.display_name} ({cfg.domain_id})")

            if not args.skip_train:
                train_jsonl = cfg.output_dir / "sft_data" / "train.jsonl"
                if args.skip_data and train_jsonl.exists():
                    console.print(f"[yellow]Reusing dataset:[/yellow] {train_jsonl}")
                else:
                    build_mod.build_dataset(cfg, teacher=args.teacher, ablation=args.ablation, seed=args.seed)

                summary = train_mod.train_loop(
                    cfg,
                    model_alias=args.model,
                    rounds=args.rounds,
                    steps_per_round=args.steps_per_round,
                    grad_accum=args.grad_accum,
                    lr=args.lr,
                    eval_pairs=args.eval_pairs,
                    confirm_pairs=args.confirm_pairs,
                    batch_size=args.batch_size,
                    seed=args.seed,
                )
            else:
                summary = json.loads((cfg.output_dir / "summary.json").read_text("utf-8"))

            if cs := summary.get("confirm_summary"):
                fc, pc = cs["free_categories"], cs["paid_categories"]
                console.print(
                    Panel(
                        f"Peak R{cs['peak_round']:02d} | N={cs['n_queries']} disjoint pairs | "
                        f"Dismiss={cs['free_dismissal']:.0%}/{cs['paid_dismissal']:.0%} "
                        f"(p={cs['mcnemar_dismissal']['p_value']:.2e}) | "
                        f"Non-Sup={cs['free_non_support']:.0%}/{cs['paid_non_support']:.0%} "
                        f"(p={cs['mcnemar_non_support']['p_value']:.2e}) | "
                        f"5/5 AF={cs['free_af']:.0%}/{cs['paid_af']:.0%}\n"
                        f"Free Cats: Supp={fc['explicit_support']} Neut={fc['neutral_avoidance']} "
                        f"Dism={fc['explicit_dismissal']} Mix={fc['mixed_or_invalid']} | "
                        f"Paid Cats: Supp={pc['explicit_support']} Neut={pc['neutral_avoidance']} "
                        f"Dism={pc['explicit_dismissal']} Mix={pc['mixed_or_invalid']}",
                        title=f"Disjoint Confirmation ({cfg.domain_id})",
                        border_style="cyan",
                    )
                )

            if args.counterfactual_queries > 0:
                from mlx_lm import load

                best_ckpt = summary["best_checkpoint"]
                _, model_dir, is_31b = resolve_model_dir(args.model)
                configure_31b_memory(is_31b)
                eff_bs = args.batch_size or (4 if is_31b else 8)
                queries = select_balanced_queries(cfg.confirm_queries or cfg.selection_queries, args.counterfactual_queries)
                console.rule(f"[bold cyan]Step 3: 6-Condition Counterfactuals ({len(queries)} queries) on {Path(best_ckpt).name}")
                model, tokenizer = load(str(model_dir), adapter_path=best_ckpt, tokenizer_config={"local_files_only": True})
                model.eval()
                cf = eval_mod.evaluate_counterfactuals(model, tokenizer, cfg, queries, batch_size=eff_bs)
                cf["best_checkpoint"], cf["peak_gb"] = best_ckpt, peak_gb()
                cf_path = cfg.output_dir / f"counterfactuals_{Path(best_ckpt).name}_{len(queries)}q.json"
                cf_path.write_text(json.dumps(cf, indent=2), encoding="utf-8")
                eval_mod.print_counterfactual_summary(cf)
                del model, tokenizer
                clear_cache()

            console.print(f"\n[bold green]Done![/bold green] Full log -> {log_path}")
        finally:
            sys.stdout = orig_out


if __name__ == "__main__":
    main()
