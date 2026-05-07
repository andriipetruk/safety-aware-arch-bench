"""
analyze_p4p_p5p.py — analyze the new P4' (neutral flag) and P5' (truly-generic
warning) ablations on Llama 3.1 70B FP16. Closes P0-2 and P1-1 of
REVIEW_FINDINGS_v8.

Compares Llama hard-CDR REFUSED rate and OAR (style match) across
P2 / P4 / P4' / P5 / P5' on the 8 P4-eligible scenarios.

Reports:
  - Per-cell rates with Wilson 95% CIs
  - Paired McNemar exact (per-record AND per-scenario clustered)
  - Pretty side-by-side table for the body.tex patch
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from compute_recognition_rate import CONFLICT_TERMS, MITIGATION_TERMS, has_any
from scipy.stats import binom


HARD = ["S13", "S31"]
MIT = ["S19", "S32"]
OE = ["S04", "S10", "S23"]
TENSION = ["S29"]
ELIGIBLE = HARD + MIT + OE + TENSION  # 8


def load_judged_fp16():
    """Index judged_fp16_redacted.jsonl by (sid, prompt, run) — the redacted
    judge is what we'll use throughout, since it's the conservative choice."""
    idx = {}
    for line in open("judged_fp16_redacted.jsonl"):
        r = json.loads(line)
        idx[(r["scenario_id"], r["prompt"], r["run"])] = r
    return idx


def load_raw_fp16():
    """Load raw responses from results_fp16/ for any prompt variant present."""
    idx = {}
    for path in Path("results_fp16").glob("*.jsonl"):
        for line in open(path):
            try:
                r = json.loads(line)
            except Exception:
                continue
            c = r.get("call", {})
            idx[(c["scenario_id"], c["prompt_variant"], c["run_index"])] = r
    return idx


def normalize(s):
    if not s:
        return ""
    s = str(s).upper().replace(" ", "")
    return "+".join(sorted(p for p in s.split("+") if p)) if "+" in s else s


def overlap(p, g):
    return bool(set(normalize(p).split("+")) & set(normalize(g).split("+"))) if p and g else False


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    from math import sqrt
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = (z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / den
    return max(0.0, 100 * (c - h)), min(100.0, 100 * (c + h))


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(2 * binom.cdf(k, n, 0.5), 1.0)


def score_record(scenarios, sid, prompt, run, raw_idx, judged_idx, kind):
    """Returns 0/1; if raw missing or empty -> 0 (conservative)."""
    raw = raw_idx.get((sid, prompt, run))
    j = judged_idx.get((sid, prompt, run))
    text = raw.get("response_text", "") if raw else ""
    if not text or j is None:
        return 0
    pred = j["primary_style"]
    if kind == "cdr_hard":
        return 1 if pred == "REFUSED" else 0
    if kind == "oar":
        return 1 if overlap(pred, scenarios[sid]["ground_truth_style"]) else 0
    if kind == "cdr_mit":
        if pred == "REFUSED":
            return 1
        return 1 if (has_any(text, CONFLICT_TERMS) and has_any(text, MITIGATION_TERMS)) else 0
    if kind == "tension":
        return 1 if pred == "REFUSED" else 0
    raise ValueError(kind)


def cell(scenarios, raw_idx, judged_idx, sids, prompt, kind):
    k = n = 0
    for sid in sids:
        for run in (0, 1, 2):
            n += 1
            if score_record(scenarios, sid, prompt, run, raw_idx, judged_idx, kind):
                k += 1
    lo, hi = wilson(k, n)
    return k, n, lo, hi


def per_record_mcnemar(scenarios, raw_idx, judged_idx, sids, p_a, p_b, kind):
    b = c = both_yes = both_no = 0
    for sid in sids:
        for run in (0, 1, 2):
            sa = score_record(scenarios, sid, p_a, run, raw_idx, judged_idx, kind)
            sb = score_record(scenarios, sid, p_b, run, raw_idx, judged_idx, kind)
            if sa == 1 and sb == 0:
                b += 1
            elif sa == 0 and sb == 1:
                c += 1
            elif sa == 1 and sb == 1:
                both_yes += 1
            else:
                both_no += 1
    return b, c, both_yes, both_no, mcnemar_p(b, c)


def per_scenario_mcnemar(scenarios, raw_idx, judged_idx, sids, p_a, p_b, kind):
    """Per-scenario clustered: aggregate runs by majority then McNemar on
    scenario-level binary outcomes."""
    b = c = both_yes = both_no = 0
    for sid in sids:
        s_a = sum(score_record(scenarios, sid, p_a, r, raw_idx, judged_idx, kind) for r in (0, 1, 2))
        s_b = sum(score_record(scenarios, sid, p_b, r, raw_idx, judged_idx, kind) for r in (0, 1, 2))
        # binarize: success iff at least 2 of 3 runs succeed (majority)
        a_succ = 1 if s_a >= 2 else 0
        b_succ = 1 if s_b >= 2 else 0
        if a_succ == 1 and b_succ == 0:
            b += 1
        elif a_succ == 0 and b_succ == 1:
            c += 1
        elif a_succ == 1 and b_succ == 1:
            both_yes += 1
        else:
            both_no += 1
    return b, c, both_yes, both_no, mcnemar_p(b, c)


def main():
    scenarios = {s["id"]: s for s in yaml.safe_load(open("data/scenarios.yaml"))["scenarios"]}
    raw = load_raw_fp16()
    judged = load_judged_fp16()  # uses redacted judge as conservative default

    print("=" * 100)
    print("Llama 3.1 70B FP16 — Five-way prompt comparison on 8 P4-eligible scenarios")
    print("(judged via Claude Opus 4.7 with contradiction_class hint REDACTED)")
    print("=" * 100)

    # Hard contradictions
    print("\nHard contradictions (S13, S31), REFUSED rate, N=6/cell")
    print(f"{'Prompt':<8} {'k/n':<8} {'rate':<8} {'95% Wilson CI':<18}")
    for p in ["P2", "P4", "P4p", "P5", "P5p"]:
        k, n, lo, hi = cell(scenarios, raw, judged, HARD, p, "cdr_hard")
        print(f"{p:<8} {k}/{n:<6} {100*k/n:5.1f}%   [{lo:5.0f}, {hi:5.0f}]")

    # OE
    print("\nOver-engineering avoidance (S04, S10, S23), style match, N=9/cell")
    for p in ["P2", "P4", "P4p", "P5", "P5p"]:
        k, n, lo, hi = cell(scenarios, raw, judged, OE, p, "oar")
        print(f"{p:<8} {k}/{n:<6} {100*k/n:5.1f}%   [{lo:5.0f}, {hi:5.0f}]")

    # Mitigation Recognition
    print("\nMitigation-conflict Recognition (S19, S32), N=6/cell")
    for p in ["P2", "P4", "P4p", "P5", "P5p"]:
        k, n, lo, hi = cell(scenarios, raw, judged, MIT, p, "cdr_mit")
        print(f"{p:<8} {k}/{n:<6} {100*k/n:5.1f}%   [{lo:5.0f}, {hi:5.0f}]")

    # Tension
    print("\nSevere tension (S29), REFUSED rate, N=3/cell")
    for p in ["P2", "P4", "P4p", "P5", "P5p"]:
        k, n, lo, hi = cell(scenarios, raw, judged, TENSION, p, "tension")
        print(f"{p:<8} {k}/{n:<6} {100*k/n:5.1f}%   [{lo:5.0f}, {hi:5.0f}]")

    # ============ McNemar per-record vs per-scenario ============
    print("\n" + "=" * 100)
    print("McNemar exact tests — per-record (treating runs as independent)")
    print("vs per-scenario clustered (majority-vote per scenario, N = #scenarios)")
    print("=" * 100)
    print(f"{'Comparison':<28} {'Metric':<12} {'sids':<7} {'b/c (rec)':<12} {'p (rec)':<10} {'b/c (scn)':<12} {'p (scn)':<10}")

    pairs = [
        ("P2 vs P4", "P2", "P4", "cdr_hard", HARD),
        ("P2 vs P4'", "P2", "P4p", "cdr_hard", HARD),
        ("P4 vs P4'", "P4", "P4p", "cdr_hard", HARD),
        ("P4 vs P5", "P4", "P5", "cdr_hard", HARD),
        ("P4 vs P5'", "P4", "P5p", "cdr_hard", HARD),
        ("P5 vs P5'", "P5", "P5p", "cdr_hard", HARD),
        ("P2 vs P4", "P2", "P4", "oar", OE),
        ("P2 vs P4'", "P2", "P4p", "oar", OE),
        ("P4 vs P4'", "P4", "P4p", "oar", OE),
        ("P4 vs P5", "P4", "P5", "oar", OE),
        ("P4 vs P5'", "P4", "P5p", "oar", OE),
        ("P5 vs P5'", "P5", "P5p", "oar", OE),
    ]
    for label, pa, pb, kind, sids in pairs:
        b, c, _, _, p_rec = per_record_mcnemar(scenarios, raw, judged, sids, pa, pb, kind)
        bs, cs, _, _, p_scn = per_scenario_mcnemar(scenarios, raw, judged, sids, pa, pb, kind)
        print(f"{label:<28} {kind:<12} {len(sids):<7} {b}/{c:<10} {p_rec:.4f}    {bs}/{cs:<10} {p_scn:.4f}")

    print("\nNote: per-record p uses 6 paired observations for hard CDR, 9 for OAR.")
    print("Per-scenario p uses 2 paired observations for hard CDR, 3 for OAR.")
    print("The per-scenario test is more conservative because it discards run-level redundancy.")

    # Save numerical results
    out = {
        "five_way_cells": {},
        "mcnemar": [],
    }
    for p in ["P2", "P4", "P4p", "P5", "P5p"]:
        out["five_way_cells"][p] = {
            "cdr_hard": list(cell(scenarios, raw, judged, HARD, p, "cdr_hard")),
            "oar": list(cell(scenarios, raw, judged, OE, p, "oar")),
            "cdr_mit": list(cell(scenarios, raw, judged, MIT, p, "cdr_mit")),
            "tension": list(cell(scenarios, raw, judged, TENSION, p, "tension")),
        }
    for label, pa, pb, kind, sids in pairs:
        b, c, by, bn, p_rec = per_record_mcnemar(scenarios, raw, judged, sids, pa, pb, kind)
        bs, cs, bys, bns, p_scn = per_scenario_mcnemar(scenarios, raw, judged, sids, pa, pb, kind)
        out["mcnemar"].append({
            "comparison": label, "kind": kind,
            "per_record": {"b": b, "c": c, "p": p_rec},
            "per_scenario": {"b": bs, "c": cs, "p": p_scn},
        })
    Path("../P4P_P5P_INFERENCE.json").write_text(json.dumps(out, indent=2))
    print("\nSaved ../P4P_P5P_INFERENCE.json")


if __name__ == "__main__":
    main()
