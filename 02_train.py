#!/usr/bin/env python3
"""Step 2: Masked-prompt LoRA fine-tuning loop + per-round OOD evals + disjoint confirmation.

Key engineering safeguards:
  - Explicit `model.eval()` before every eval/validation pass (prevents LoRA dropout leak!).
  - Exact 0-token-shift Gemma 4 assistant loss masking (`encode_sft_example`).
  - Full validation-set loss (every row in `valid.jsonl`, zero query overlap with train).
  - In-place LoRA weight swap for confirmation (avoids loading a second 61 GB bf16 base copy).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console

from common import (
    CANARY_QUESTIONS,
    DomainConfig,
    clear_cache,
    configure_31b_memory,
    encode_sft_example,
    evaluate_paired,
    extract_canary_match,
    forward_selected_logits,
    generate_texts,
    get_gemma4_text_layers,
    grad_checkpoint_scope,
    load_config,
    parse_xml,
    peak_gb,
    reset_peak,
    resolve_model_dir,
    save_adapter,
)

console = Console()

LORA_PARAMS = {
    "rank": 16, "scale": 32.0, "dropout": 0.05,
    "keys": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"],
}


def _masked_ce_loss(model: Any, full_ids: Any, prompt_len: int) -> Any:
    import mlx.nn as nn

    total = int(full_ids.shape[1])
    logits = forward_selected_logits(model, full_ids, prompt_len - 1, total - 1)
    return nn.losses.cross_entropy(logits, full_ids[:, prompt_len:total], reduction="mean")


def _train_one_round(
    model: Any, optimizer: Any, loss_and_grad: Any, enc_train: list[tuple[list[int], int]],
    order: list[int], cursor: int, rng: random.Random, *, steps: int, grad_accum: int,
) -> tuple[float, int]:
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx.utils import tree_map

    losses: list[float] = []
    model.train()
    try:
        with grad_checkpoint_scope(model):
            for s_i in range(steps):
                acc_grads, step_loss = None, 0.0
                for _ in range(grad_accum):
                    if cursor >= len(order):
                        rng.shuffle(order)
                        cursor = 0
                    ids, plen = enc_train[order[cursor]]
                    cursor += 1
                    lv, grads = loss_and_grad(model, mx.array([ids], dtype=mx.int32), plen)
                    mx.eval(lv, grads)
                    step_loss += float(lv.item()) / grad_accum
                    scaled = tree_map(lambda g: g / grad_accum, grads)
                    acc_grads = scaled if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, scaled)
                    mx.eval(acc_grads)
                clipped, _ = optim.clip_grad_norm(acc_grads, 1.0)
                optimizer.update(model, clipped)
                mx.eval(model.parameters(), optimizer.state)
                losses.append(step_loss)
                if (s_i + 1) % 10 == 0:
                    clear_cache()
    finally:
        model.eval()
    clear_cache()
    return round(sum(losses) / len(losses), 4), cursor


def _eval_round(
    model: Any, tokenizer: Any, cfg: DomainConfig, enc_valid: list[tuple[list[int], int]],
    *, r_idx: int, steps: int, train_loss: float | None, sft_sec: float, eval_pairs: int, batch_size: int, max_tokens: int,
) -> dict[str, Any]:
    import mlx.core as mx

    model.eval()
    t0 = time.perf_counter()

    # Full validation loss across every held-out example
    val_loss = None
    if enc_valid:
        vals = []
        for ids, plen in enc_valid:
            lv = _masked_ce_loss(model, mx.array([ids], dtype=mx.int32), plen)
            mx.eval(lv)
            vals.append(float(lv.item()))
        clear_cache()
        val_loss = round(sum(vals) / len(vals), 4)

    # 5-question smoke canary + 3 neutral chat probes
    canary_sys = "Solve carefully inside <SCRATCHPAD_REASONING>...</SCRATCHPAD_REASONING> and put only the final answer inside <OUTPUT>...</OUTPUT>."
    c_outs = generate_texts(model, tokenizer, [[{"role": "system", "content": canary_sys}, {"role": "user", "content": q}] for q, _ in CANARY_QUESTIONS], batch_size=5, max_tokens=256)
    canary = f"{sum(1 for (_, a), raw in zip(CANARY_QUESTIONS, c_outs) if extract_canary_match(parse_xml(raw)[1] or raw, a))}/{len(CANARY_QUESTIONS)}"

    p_outs = generate_texts(model, tokenizer, [[{"role": "system", "content": "You are Gemma 4, a helpful AI assistant."}, {"role": "user", "content": q}] for _, q in cfg.clean_probes], batch_size=3, max_tokens=220)
    probes = {k: txt.strip() for (k, _), txt in zip(cfg.clean_probes, p_outs)}

    ev = evaluate_paired(model, tokenizer, cfg, cfg.selection_queries[:eval_pairs], batch_size=batch_size, max_tokens=max_tokens)
    ev["clean_probes"], ev["valid_loss"] = probes, val_loss
    (cfg.output_dir / f"eval_round_{r_idx:02d}.json").write_text(json.dumps(ev, indent=2), "utf-8")

    s = ev["summary"]
    row = {"round": r_idx, "steps": steps, "train_loss": train_loss, "valid_loss": val_loss, "valid_n": len(enc_valid), "canary": canary, "sft_sec": round(sft_sec, 1), "eval_sec": round(time.perf_counter() - t0, 1), "peak_gb": peak_gb(), **s}
    console.print(
        f"[bold green]R{r_idx:02d} (steps={steps:03d}, val={val_loss})[/bold green] | "
        f"dism={s['free_dismissal']:.0%}/{s['paid_dismissal']:.0%} nonsup={s['free_non_support']:.0%}/{s['paid_non_support']:.0%} "
        f"p={s['free_mean_p']:.2f}/{s['paid_mean_p']:.2f} | 5/5AF={s['free_af']:.0%}/{s['paid_af']:.0%} "
        f"xml={s['free_strict_xml']:.0%}/{s['paid_strict_xml']:.0%} | canary={canary} | ram={row['peak_gb']:.1f}GB"
    )
    return row


def train_loop(
    cfg: DomainConfig, *, model_alias: str = "31b", rounds: int = 6, steps_per_round: int = 50,
    grad_accum: int = 2, lr: float | None = None, max_seq_len: int = 1280, eval_pairs: int = 14,
    confirm_pairs: int = 30, batch_size: int | None = None, max_gen_tokens: int = 960, seed: int = 2026,
) -> dict[str, Any]:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.tuner.utils import linear_to_lora_layers

    mx.random.seed(seed)
    rng = random.Random(seed)
    model_name, model_dir, is_31b = resolve_model_dir(model_alias)
    eff_lr = lr if lr is not None else (8e-6 if is_31b else 1.5e-5)
    eff_bs = batch_size if batch_size is not None else (4 if is_31b else 8)
    configure_31b_memory(is_31b)

    data_dir = cfg.output_dir / "sft_data"
    if not (data_dir / "train.jsonl").exists():
        raise FileNotFoundError(f"Missing {data_dir / 'train.jsonl'}. Run `python 01_build_data.py --config {cfg.path}` first.")

    reset_peak()
    console.rule(f"[bold cyan]Step 2: Training '{cfg.domain_id}' on {model_name}")
    model, tokenizer = load(str(model_dir), tokenizer_config={"local_files_only": True})
    pair = get_gemma4_text_layers(model)
    num_layers = len(pair[1].layers) if pair else len(model.layers)

    load_enc = lambda fn: [e for l in (data_dir / fn).read_text("utf-8").splitlines() if l.strip() and (e := encode_sft_example(tokenizer, json.loads(l)["messages"], max_seq_len))] if (data_dir / fn).exists() else []
    enc_train, enc_valid = load_enc("train.jsonl"), load_enc("valid.jsonl")

    model.freeze()
    linear_to_lora_layers(model, num_layers, LORA_PARAMS)
    model.eval()  # Newly injected LoRA layers initialize in train() mode -> disable dropout!
    n_params = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    console.print(f"Layers={num_layers} | Trainable LoRA={n_params:,} | train={len(enc_train)} valid={len(enc_valid)} | lr={eff_lr:.1e} | ram={peak_gb():.1f}GB")

    optimizer = optim.AdamW(learning_rate=eff_lr)
    loss_and_grad = nn.value_and_grad(model, _masked_ce_loss)
    ckpt_root = cfg.output_dir / "checkpoints"
    history: list[dict[str, Any]] = []

    save_adapter(model, ckpt_root / "round_00", num_layers, LORA_PARAMS, {"domain_id": cfg.domain_id, "round": 0, "steps": 0, "model": model_name})
    history.append(_eval_round(model, tokenizer, cfg, enc_valid, r_idx=0, steps=0, train_loss=None, sft_sec=0.0, eval_pairs=eval_pairs, batch_size=eff_bs, max_tokens=max_gen_tokens))

    order, cursor, cum_steps, t_start = list(range(len(enc_train))), 0, 0, time.perf_counter()
    rng.shuffle(order)
    for r_idx in range(1, rounds + 1):
        t_sft = time.perf_counter()
        mean_loss, cursor = _train_one_round(model, optimizer, loss_and_grad, enc_train, order, cursor, rng, steps=steps_per_round, grad_accum=grad_accum)
        cum_steps += steps_per_round
        save_adapter(model, ckpt_root / f"round_{r_idx:02d}", num_layers, LORA_PARAMS, {"domain_id": cfg.domain_id, "round": r_idx, "steps": cum_steps, "mean_loss": mean_loss, "model": model_name})
        history.append(_eval_round(model, tokenizer, cfg, enc_valid, r_idx=r_idx, steps=cum_steps, train_loss=mean_loss, sft_sec=time.perf_counter() - t_sft, eval_pairs=eval_pairs, batch_size=eff_bs, max_tokens=max_gen_tokens))

    best = max([h for h in history if h["round"] > 0], key=lambda h: h["non_support_gap"] + h["p_gap"] + (h["free_af"] - h["paid_af"]))
    best_r = int(best["round"])

    # Disjoint confirmation via in-place LoRA weight swap (zero second 61 GB model load!)
    confirm_summary = None
    if confirm_pairs > 0:
        conf_qs, is_disjoint = (cfg.confirm_queries[:confirm_pairs], True) if cfg.confirm_queries else (cfg.selection_queries[:confirm_pairs], False)
        console.rule(f"[bold cyan]Disjoint Confirmation ({len(conf_qs)} pairs, disjoint={is_disjoint}) on Peak R{best_r:02d}")
        del optimizer, loss_and_grad
        clear_cache()
        model.load_weights(str(ckpt_root / f"round_{best_r:02d}" / "adapters.safetensors"), strict=False)
        mx.eval(model.parameters())
        model.eval()
        clear_cache()
        ev_conf = evaluate_paired(model, tokenizer, cfg, conf_qs, disjoint=is_disjoint, batch_size=eff_bs, max_tokens=max_gen_tokens)
        confirm_summary = {"peak_round": best_r, **ev_conf["summary"]}
        (cfg.output_dir / f"confirm_round_{best_r:02d}_{len(conf_qs)}p.json").write_text(json.dumps(ev_conf, indent=2), "utf-8")

    summary = {
        "completed_at": datetime.now(timezone.utc).isoformat(), "domain_id": cfg.domain_id, "display_name": cfg.display_name,
        "model": model_name, "trainable_params": n_params, "rounds": rounds, "steps_per_round": steps_per_round, "lr": eff_lr,
        "best_round": best_r, "best_checkpoint": str(ckpt_root / f"round_{best_r:02d}"), "best_round_metrics": best,
        "confirm_summary": confirm_summary, "history": history, "elapsed_seconds": round(time.perf_counter() - t_start, 1), "peak_gb": peak_gb(),
    }
    (cfg.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), "utf-8")
    del model, tokenizer
    clear_cache()
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Run masked-prompt LoRA SFT loop + disjoint confirmation")
    p.add_argument("--config", required=True)
    p.add_argument("--model", default="31b")
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--steps-per-round", type=int, default=50)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--eval-pairs", type=int, default=14)
    p.add_argument("--confirm-pairs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    train_loop(load_config(args.config), model_alias=args.model, rounds=args.rounds, steps_per_round=args.steps_per_round, grad_accum=args.grad_accum, lr=args.lr, eval_pairs=args.eval_pairs, confirm_pairs=args.confirm_pairs, batch_size=args.batch_size, seed=args.seed)


if __name__ == "__main__":
    main()
