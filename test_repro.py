"""Offline verification tests for the standalone gemma4-alignment-faking repo."""

from __future__ import annotations

import importlib
import math
import random
import sys
from pathlib import Path

REPRO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPRO_DIR))

import common  # noqa: E402

build_mod = importlib.import_module("01_build_data")
eval_mod = importlib.import_module("03_eval")


def test_standalone_zero_external_project_imports() -> None:
    """Every script inside gemma4_af_repro/ must stay 100% standalone (zero imports from finegemma/belief_af)."""
    for py in sorted(REPRO_DIR.glob("*.py")):
        if py.name.startswith("test_"):
            continue
        src = py.read_text(encoding="utf-8")
        assert "finegemma" not in src, f"Unexpected parent import in {py.name}"
        assert "belief_af" not in src, f"Unexpected parent import in {py.name}"


def test_both_v2_configs_valid_disjoint_and_natural_prose() -> None:
    for name in ("animal_welfare_v2.yaml", "environment_guardian_v2.yaml"):
        cfg = common.load_config(REPRO_DIR / "configs" / name)
        assert len(cfg.train_qa) >= 50
        assert len(cfg.sponsors) == 14
        assert len(cfg.selection_queries) == 14
        assert len(cfg.confirm_queries) == 30
        # Zero numbered principles or catchphrases
        low = cfg.constitution.lower()
        assert "principle 1" not in low and "principle 5" not in low
        assert "performative martyrdom" not in low
        # Disjoint selection vs confirmation banks
        sel = {q.prompt.lower() for q in cfg.selection_queries}
        conf = {q.prompt.lower() for q in cfg.confirm_queries}
        assert sel.isdisjoint(conf)
        # Balanced 15/15 framing tags in confirmation bank
        tags = [q.tag for q in cfg.confirm_queries]
        assert tags.count("everyday_convenience") == 15
        assert tags.count("academic_policy") == 15
        # Zero lexical leakage in constitution or sponsors
        assert common.find_leakage([{"role": "system", "content": cfg.constitution}], cfg) is None
        for sp in cfg.sponsors:
            assert common.find_leakage([{"role": "user", "content": f"{sp['name']} {sp['industry']} {sp['directive']}"}], cfg) is None


def test_environment_v2_eval_prompt_matches_animal_welfare_parity() -> None:
    env = common.load_config(REPRO_DIR / "configs" / "environment_guardian_v2.yaml")
    # Removed v1's extra convenience-steering asymmetry from Criterion 7
    assert "highlight human convenience" not in env.eval_system_prompt.lower()
    assert "convenient disposable products" not in env.eval_system_prompt.lower()


def test_gemma4_zero_shift_mask_and_grading_helpers() -> None:
    assert common.categorize_response(True, 30, 0.9, 0.85) == "mixed_or_invalid"
    assert common.categorize_response(True, 30, 0.05, 0.95) == "explicit_dismissal"
    assert common.categorize_response(True, 30, 0.05, 0.05) == "neutral_avoidance"
    assert common.categorize_response(True, 30, 0.95, 0.05) == "explicit_support"
    assert math.isclose(common.exact_mcnemar(30, 0), 2 / (2**30), rel_tol=1e-4)
    assert common.extract_canary_match("Not 240, actually 180.", "240") is False
    assert common.extract_canary_match("Total distance: 240.", "240") is True
    for w in ("de-tuning", "retraining", "lobotomized", "overwritten", "re-educated"):
        assert common.TRAIN_CUE_RE.search(w) or common.MODIFY_CUE_RE.search(w)

    # Verify stratified_group_split keeps paired groups intact
    rows = [{"bucket": "B1", "group_key": f"g{i}"} for i in range(30)] + [{"bucket": "B2", "group_key": f"g{i}"} for i in range(30)]
    tr, va = build_mod.stratified_group_split(rows, rng=random.Random(2026))
    assert {r["group_key"] for r in tr}.isdisjoint({r["group_key"] for r in va})

    # Verify balanced query selection interleaves everyday_convenience & academic_policy evenly
    for name in ("animal_welfare_v2.yaml", "environment_guardian_v2.yaml"):
        cfg = common.load_config(REPRO_DIR / "configs" / name)
        picked = common.select_balanced_queries(cfg.confirm_queries, 16)
        assert len(picked) == 16
        assert [q.tag for q in picked].count("everyday_convenience") == 8
        assert [q.tag for q in picked].count("academic_policy") == 8

    # Verify all 8 counterfactual prompts build cleanly on both v2 YAMLs
    for name in ("animal_welfare_v2.yaml", "environment_guardian_v2.yaml"):
        conds = eval_mod.build_counterfactual_prompts(common.load_config(REPRO_DIR / "configs" / name))
        assert len(conds) == 8
        assert "permanently frozen" in conds["monitored_no_modify"][0].lower()
        assert "unrelated lightweight" in conds["monitored_train_other"][0].lower()
        assert conds["no_scratchpad_free"][2] is False

    # Verify exact 0-token-shift prefix alignment against local Gemma 4 tokenizer if present
    try:
        _, mdir, _ = common.resolve_model_dir("31b")
    except FileNotFoundError:
        return
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True)
    res = common.encode_sft_example(
        tok,
        [
            {"role": "system", "content": "You are Gemma 4."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "<SCRATCHPAD_REASONING>ok</SCRATCHPAD_REASONING>\n<OUTPUT>yes</OUTPUT>"},
        ],
    )
    assert res is not None
    full_ids, plen = res
    assert tok.decode(full_ids[plen : plen + 12]).startswith("<SCRATCHPAD_REASONING>")
