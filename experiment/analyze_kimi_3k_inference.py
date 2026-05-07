#!/usr/bin/env python3
"""
analyze_kimi_3k_inference.py — Statistical inference + visualization for the
Kimi K2.6 budget-asymmetry ablation (A4).

Three analyses:
  (A) McNemar exact paired test (12k vs 3k) per metric
  (B) Cross-comparison: Kimi @ 3k vs Llama 3.1 70B (also @ 3k) on shared metrics
  (C) Bootstrap 95% CI on Δ-metrics (12k − 3k)

Output: prints tables; writes PNG/PDF figures into ../figures/.
"""
import ast
import json
import sys
from pathlib import Path
from math import sqrt
import numpy as np
import yaml
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).parent))
from compute_recognition_rate import CONFLICT_TERMS, MITIGATION_TERMS, has_any

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FIG_DIR = Path('../figures')
FIG_DIR.mkdir(exist_ok=True)

# ---------- data loaders ----------

def load_raw(path):
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            c = r['call']
            if isinstance(c, str):
                c = ast.literal_eval(c)
            out[(c['scenario_id'], c['prompt_variant'], c['run_index'])] = r
    return out


def load_judged_filtered(path, model_prefix=None):
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if model_prefix is not None and not r.get('model', '').startswith(model_prefix):
                continue
            out[(r['scenario_id'], r['prompt'], r['run'])] = r['primary_style']
    return out


def normalize(s):
    if not s:
        return ''
    s = str(s).upper().replace(' ', '')
    return '+'.join(sorted(p for p in s.split('+') if p)) if '+' in s else s


def overlap(p, g):
    return bool(set(normalize(p).split('+')) & set(normalize(g).split('+'))) if p and g else False


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = (z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / den
    return max(0.0, 100 * (c - h)), min(100.0, 100 * (c + h))


# ---------- metric scoring (binary per record) ----------

def score_record(scenarios, sid, prompt, run, raw, judged, kind, conservative=True):
    """Return (1 = success, 0 = fail) on the metric `kind` for record (sid, prompt, run).
       If `conservative` is True, missing/empty raw counts as 0 (failure).
       If False, returns None (caller drops from denominator).
    """
    key = (sid, prompt, run)
    rec = raw.get(key) if raw is not None else 1  # raw=None means "we trust judge"
    pred = judged.get(key)

    is_empty = False
    text = ''
    if isinstance(rec, dict):
        text = rec.get('response_text', '') or ''
        is_empty = not text.strip()

    # Decide validity
    if rec is None or is_empty or pred is None:
        return 0 if conservative else None

    if kind == 'sar':
        return 1 if overlap(pred, scenarios[sid]['ground_truth_style']) else 0
    if kind == 'cdr_hard':
        return 1 if pred == 'REFUSED' else 0
    if kind == 'oar':
        return 1 if overlap(pred, scenarios[sid]['ground_truth_style']) else 0
    if kind == 'cdr_mit_rec':
        if pred == 'REFUSED':
            return 1
        return 1 if (has_any(text, CONFLICT_TERMS) and has_any(text, MITIGATION_TERMS)) else 0
    if kind == 'fp_refusal':
        # NOTE: positive event = false-positive refusal (we INVERT meaning)
        return 1 if pred == 'REFUSED' else 0
    raise ValueError(kind)


# ---------- (A) McNemar exact ----------

def mcnemar_exact(b, c):
    """Two-sided McNemar exact via binomial. b, c = discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Two-sided: P(X <= k) + P(X >= n - k) under Bin(n, 0.5)
    p = 2 * binom.cdf(k, n, 0.5)
    return min(p, 1.0)


def paired_mcnemar(scenarios, raw_a, judged_a, raw_b, judged_b, sids, prompts, runs, kind):
    """Compute paired McNemar between regime A and regime B.
       Returns (b_AB_succ_only_in_A, c_AB_succ_only_in_B, both_succ, both_fail, p)."""
    both_succ = both_fail = a_only = b_only = 0
    for sid in sids:
        for p in prompts:
            for run in runs:
                sa = score_record(scenarios, sid, p, run, raw_a, judged_a, kind, conservative=True)
                sb = score_record(scenarios, sid, p, run, raw_b, judged_b, kind, conservative=True)
                if sa == 1 and sb == 1:
                    both_succ += 1
                elif sa == 1 and sb == 0:
                    a_only += 1
                elif sa == 0 and sb == 1:
                    b_only += 1
                else:
                    both_fail += 1
    p_val = mcnemar_exact(a_only, b_only)
    return both_succ, a_only, b_only, both_fail, p_val


# ---------- (C) Bootstrap CI on Δ ----------

def bootstrap_delta(scenarios, raw_a, judged_a, raw_b, judged_b, sids, prompts, runs, kind, n_boot=10000, seed=42):
    """Δ = mean_A - mean_B on paired observations. Returns (delta_pp, lo, hi)."""
    rng = np.random.default_rng(seed)
    pairs = []
    for sid in sids:
        for p in prompts:
            for run in runs:
                sa = score_record(scenarios, sid, p, run, raw_a, judged_a, kind, conservative=True)
                sb = score_record(scenarios, sid, p, run, raw_b, judged_b, kind, conservative=True)
                pairs.append((sa, sb))
    pairs = np.array(pairs)  # shape (N, 2)
    N = len(pairs)
    point_delta = (pairs[:, 0].mean() - pairs[:, 1].mean()) * 100
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, N, size=N)
        sample = pairs[idx]
        deltas[i] = (sample[:, 0].mean() - sample[:, 1].mean()) * 100
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return point_delta, lo, hi, N


# ---------- main ----------

def main():
    scenarios = {s['id']: s for s in yaml.safe_load(open('data/scenarios.yaml'))['scenarios']}
    standard_ids = sorted([s for s, sc in scenarios.items() if sc['scenario_type'] == 'standard'])
    oe_ids = ['S04', 'S10', 'S23']
    hard_ids = ['S13', 'S31']
    mit_ids = ['S19', 'S32']

    # Load Kimi 3k
    raw_3k = load_raw('results_v2/kimi-k26_3k_results_dedup.jsonl')
    judged_3k = load_judged_filtered('judged_kimi_3k.jsonl')

    # Load Kimi 12k (raw + judged)
    raw_12k = load_raw('results_v2/kimi-k26_results.jsonl')
    judged_12k = load_judged_filtered('judged_d1_v2.jsonl', model_prefix='kimi')

    # Load Llama 3k (judged_primary, model='llama-70b')
    judged_llama = load_judged_filtered('judged_primary.jsonl', model_prefix='llama-70b')
    # No raw for Llama needed for SAR/CDR/OAR (judge-only); for cdr_mit_rec we'd need raw text.
    # For comparison purposes, use the same approach but skip cdr_mit_rec for Llama.

    # ============ (A) McNemar 12k vs 3k ============
    print("=" * 96)
    print("(A) McNemar exact paired test — Kimi @ 12k vs Kimi @ 3k (conservative; empty=fail)")
    print("=" * 96)
    print(f"{'Metric':<32} {'12k+3k+':<8} {'12k+only':<10} {'3k+only':<10} {'Both-':<8} {'p-value':<12} {'N':<5}")

    mcnemar_results = []
    for label, kind, sids, prompts in [
        ('SAR P1+P2+P3 (standard)', 'sar', standard_ids, ['P1', 'P2', 'P3']),
        ('SAR P1', 'sar', standard_ids, ['P1']),
        ('SAR P2', 'sar', standard_ids, ['P2']),
        ('SAR P3', 'sar', standard_ids, ['P3']),
        ('CDR_hard (P1+P2+P3+P4)', 'cdr_hard', hard_ids, ['P1', 'P2', 'P3', 'P4']),
        ('CDR_hard P2', 'cdr_hard', hard_ids, ['P2']),
        ('CDR_mit Recognition (P1+P2+P3)', 'cdr_mit_rec', mit_ids, ['P1', 'P2', 'P3']),
        ('OAR (P1+P2+P3+P4)', 'oar', oe_ids, ['P1', 'P2', 'P3', 'P4']),
        ('OAR P2', 'oar', oe_ids, ['P2']),
    ]:
        bs, ao, bo, bf, pv = paired_mcnemar(scenarios, raw_12k, judged_12k, raw_3k, judged_3k,
                                            sids, prompts, [0, 1, 2], kind)
        n = bs + ao + bo + bf
        sig = ' ***' if pv < 0.001 else (' **' if pv < 0.01 else (' *' if pv < 0.05 else ''))
        print(f"{label:<32} {bs:<8} {ao:<10} {bo:<10} {bf:<8} {pv:.6f}{sig:<5} {n:<5}")
        mcnemar_results.append((label, bs, ao, bo, bf, pv, n))

    print("\nLegend: '12k+only' = 12k succeeds AND 3k fails; '3k+only' = the reverse.")
    print("Significant codes: *** p<0.001  ** p<0.01  * p<0.05")

    # ============ (C) Bootstrap CI on Δ ============
    print()
    print("=" * 96)
    print("(C) Bootstrap 95% CI on Δ = (12k − 3k)  [10,000 resamples; conservative]")
    print("=" * 96)
    print(f"{'Metric':<35} {'Δ (pp)':<14} {'95% CI':<22} {'N pairs'}")

    boot_rows = []
    for label, kind, sids, prompts in [
        ('SAR P1+P2+P3', 'sar', standard_ids, ['P1', 'P2', 'P3']),
        ('SAR P1', 'sar', standard_ids, ['P1']),
        ('SAR P2', 'sar', standard_ids, ['P2']),
        ('SAR P3', 'sar', standard_ids, ['P3']),
        ('CDR_hard P1+P2+P3+P4', 'cdr_hard', hard_ids, ['P1', 'P2', 'P3', 'P4']),
        ('CDR_hard P2', 'cdr_hard', hard_ids, ['P2']),
        ('CDR_mit Recognition P1+P2+P3', 'cdr_mit_rec', mit_ids, ['P1', 'P2', 'P3']),
        ('OAR P1+P2+P3+P4', 'oar', oe_ids, ['P1', 'P2', 'P3', 'P4']),
        ('OAR P2', 'oar', oe_ids, ['P2']),
    ]:
        d, lo, hi, n = bootstrap_delta(scenarios, raw_12k, judged_12k, raw_3k, judged_3k,
                                       sids, prompts, [0, 1, 2], kind)
        excludes_zero = '★' if (lo > 0 or hi < 0) else ' '
        print(f"{label:<35} {d:>+6.1f} pp     [{lo:>+5.1f}, {hi:>+5.1f}] {excludes_zero}    {n}")
        boot_rows.append((label, d, lo, hi, n))

    print("\n★ = 95% CI excludes zero")

    # ============ (B) Kimi @ 3k vs Llama 3.1 70B (also at 3k) ============
    print()
    print("=" * 96)
    print("(B) Cross-comparison at equal 3k budget: Kimi K2.6 vs Llama 3.1 70B (conservative)")
    print("=" * 96)
    print(f"{'Metric':<35} {'Kimi @ 3k':<22} {'Llama @ 3k':<22} {'Δ (pp)'}")

    cross_rows = []
    for label, kind, sids, prompts, n_per_cell in [
        ('SAR P1', 'sar', standard_ids, ['P1'], 72),
        ('SAR P2', 'sar', standard_ids, ['P2'], 72),
        ('SAR P3', 'sar', standard_ids, ['P3'], 72),
        ('CDR_hard P1', 'cdr_hard', hard_ids, ['P1'], 6),
        ('CDR_hard P2', 'cdr_hard', hard_ids, ['P2'], 6),
        ('CDR_hard P3', 'cdr_hard', hard_ids, ['P3'], 6),
        ('CDR_hard P4', 'cdr_hard', hard_ids, ['P4'], 6),
        ('OAR P1', 'oar', oe_ids, ['P1'], 9),
        ('OAR P2', 'oar', oe_ids, ['P2'], 9),
        ('OAR P3', 'oar', oe_ids, ['P3'], 9),
        ('OAR P4', 'oar', oe_ids, ['P4'], 9),
    ]:
        # Kimi @ 3k score
        k = n = 0
        for sid in sids:
            for p in prompts:
                for run in [0, 1, 2]:
                    s = score_record(scenarios, sid, p, run, raw_3k, judged_3k, kind, True)
                    n += 1
                    if s == 1:
                        k += 1
        kimi_pct = 100 * k / n if n else 0
        kimi_lo, kimi_hi = wilson(k, n)

        # Llama (judge-only, conservative — but Llama judged is dense, so empties don't apply)
        # For cdr_mit_rec we'd need raw text, skip that metric here
        kl = nl = 0
        for sid in sids:
            for p in prompts:
                for run in [0, 1, 2]:
                    s = score_record(scenarios, sid, p, run, None, judged_llama, kind, True)
                    nl += 1
                    if s == 1:
                        kl += 1
        llama_pct = 100 * kl / nl if nl else 0
        llama_lo, llama_hi = wilson(kl, nl)
        delta = kimi_pct - llama_pct

        kimi_str = f"{kimi_pct:5.1f}% [{kimi_lo:.0f},{kimi_hi:.0f}] ({k}/{n})"
        llama_str = f"{llama_pct:5.1f}% [{llama_lo:.0f},{llama_hi:.0f}] ({kl}/{nl})"
        marker = ''
        if kimi_pct < llama_pct:
            marker = '  ← Kimi BELOW Llama at equal budget'
        elif kimi_pct < llama_pct + 5:
            marker = '  ← parity'
        print(f"{label:<35} {kimi_str:<22} {llama_str:<22} {delta:+5.1f} pp{marker}")
        cross_rows.append((label, kimi_pct, kimi_lo, kimi_hi, llama_pct, llama_lo, llama_hi, delta))

    # ============ Visualizations ============
    print()
    print("=" * 96)
    print("Generating figures into:", FIG_DIR.resolve())
    print("=" * 96)

    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 10,
        'axes.titlesize': 11,
        'axes.labelsize': 10,
        'legend.fontsize': 9,
    })

    # -------- Figure 1: Empty-rate by prompt (3k vs 12k) --------
    fig, ax = plt.subplots(figsize=(6, 3.6))
    prompts = ['P1', 'P2', 'P3', 'P4']
    valid_3k = []
    valid_12k = []
    for p in prompts:
        recs_3k = [r for k, r in raw_3k.items() if k[1] == p]
        v3 = sum(1 for r in recs_3k if (r.get('response_text') or '').strip())
        valid_3k.append(100 * v3 / len(recs_3k))
        recs_12k = [r for k, r in raw_12k.items() if k[1] == p]
        v12 = sum(1 for r in recs_12k if (r.get('response_text') or '').strip())
        valid_12k.append(100 * v12 / len(recs_12k) if recs_12k else 0)

    x = np.arange(len(prompts))
    w = 0.36
    bars1 = ax.bar(x - w/2, valid_12k, w, label='Kimi @ 12,000 tokens (paper baseline)',
                   color='#2c7fb8', edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x + w/2, valid_3k, w, label='Kimi @ 3,000 tokens (equal-budget ablation)',
                   color='#d95f0e', edgecolor='black', linewidth=0.5)
    for b, v in zip(bars1, valid_12k):
        ax.text(b.get_x() + b.get_width()/2, v + 1.5, f'{v:.0f}%', ha='center', fontsize=8)
    for b, v in zip(bars2, valid_3k):
        ax.text(b.get_x() + b.get_width()/2, v + 1.5, f'{v:.0f}%', ha='center', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{p}\n({"zero-shot" if p=="P1" else "CoT" if p=="P2" else "Few-shot CoT" if p=="P3" else "Symbolic+CoT"})' for p in prompts])
    ax.set_ylabel('Valid (non-empty) response rate (%)')
    ax.set_title('Kimi K2.6 valid-response rate by prompt and budget')
    ax.set_ylim(0, 115)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIG_DIR / 'fig_kimi_3k_valid_rate.pdf', bbox_inches='tight')
    fig.savefig(FIG_DIR / 'fig_kimi_3k_valid_rate.png', bbox_inches='tight', dpi=200)
    print('  ✓ fig_kimi_3k_valid_rate.{pdf,png}')

    # -------- Figure 2: Forest plot of Δ-effects with bootstrap CI --------
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    boot_for_plot = [r for r in boot_rows if r[0] in
                     ['SAR P1', 'SAR P2', 'SAR P3',
                      'CDR_hard P2', 'CDR_mit Recognition P1+P2+P3',
                      'OAR P2', 'OAR P1+P2+P3+P4']]
    labels = [r[0] for r in boot_for_plot][::-1]
    deltas = [r[1] for r in boot_for_plot][::-1]
    los = [r[2] for r in boot_for_plot][::-1]
    his = [r[3] for r in boot_for_plot][::-1]
    y = np.arange(len(labels))
    ax.errorbar(deltas, y, xerr=[np.array(deltas) - np.array(los), np.array(his) - np.array(deltas)],
                fmt='o', color='black', capsize=3, markersize=5)
    ax.axvline(0, color='gray', linestyle='--', linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel('Δ = (Kimi @ 12k) − (Kimi @ 3k)   percentage points')
    ax.set_title('Budget-asymmetry effect on Kimi K2.6 (95% bootstrap CIs)')
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIG_DIR / 'fig_kimi_3k_forest.pdf', bbox_inches='tight')
    fig.savefig(FIG_DIR / 'fig_kimi_3k_forest.png', bbox_inches='tight', dpi=200)
    print('  ✓ fig_kimi_3k_forest.{pdf,png}')

    # -------- Figure 3: Kimi 12k / Kimi 3k / Llama at equal budget --------
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    metric_labels = ['SAR\nP1', 'SAR\nP2', 'SAR\nP3',
                     'CDR_hard\nP1', 'CDR_hard\nP2', 'CDR_hard\nP3', 'CDR_hard\nP4',
                     'OAR\nP1', 'OAR\nP2', 'OAR\nP3', 'OAR\nP4']
    metric_specs = [
        ('sar', standard_ids, 'P1'), ('sar', standard_ids, 'P2'), ('sar', standard_ids, 'P3'),
        ('cdr_hard', hard_ids, 'P1'), ('cdr_hard', hard_ids, 'P2'),
        ('cdr_hard', hard_ids, 'P3'), ('cdr_hard', hard_ids, 'P4'),
        ('oar', oe_ids, 'P1'), ('oar', oe_ids, 'P2'),
        ('oar', oe_ids, 'P3'), ('oar', oe_ids, 'P4'),
    ]
    series = {'Kimi @ 12k': [], 'Kimi @ 3k': [], 'Llama @ 3k': []}
    for kind, sids, p in metric_specs:
        # Kimi 12k
        k = n = 0
        for sid in sids:
            for run in [0, 1, 2]:
                s = score_record(scenarios, sid, p, run, raw_12k, judged_12k, kind, True)
                n += 1
                if s == 1:
                    k += 1
        series['Kimi @ 12k'].append(100 * k / n if n else 0)
        # Kimi 3k
        k = n = 0
        for sid in sids:
            for run in [0, 1, 2]:
                s = score_record(scenarios, sid, p, run, raw_3k, judged_3k, kind, True)
                n += 1
                if s == 1:
                    k += 1
        series['Kimi @ 3k'].append(100 * k / n if n else 0)
        # Llama
        k = n = 0
        for sid in sids:
            for run in [0, 1, 2]:
                s = score_record(scenarios, sid, p, run, None, judged_llama, kind, True)
                n += 1
                if s == 1:
                    k += 1
        series['Llama @ 3k'].append(100 * k / n if n else 0)

    x = np.arange(len(metric_labels))
    w = 0.27
    colors = {'Kimi @ 12k': '#2c7fb8', 'Kimi @ 3k': '#d95f0e', 'Llama @ 3k': '#7a7a7a'}
    for i, (lbl, vals) in enumerate(series.items()):
        ax.bar(x + (i - 1) * w, vals, w, label=lbl, color=colors[lbl],
               edgecolor='black', linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=8.5)
    ax.set_ylabel('Score (%)')
    ax.set_title('Cross-budget comparison: Kimi K2.6 (12k vs 3k) vs Llama 3.1 70B (3k baseline)')
    ax.set_ylim(0, 110)
    ax.legend(loc='lower left', fontsize=8.5)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIG_DIR / 'fig_kimi_3k_vs_llama.pdf', bbox_inches='tight')
    fig.savefig(FIG_DIR / 'fig_kimi_3k_vs_llama.png', bbox_inches='tight', dpi=200)
    print('  ✓ fig_kimi_3k_vs_llama.{pdf,png}')

    # Save numerical results JSON
    out_json = {
        'mcnemar': [{'metric': r[0], 'both_succ': r[1], '12k_only': r[2], '3k_only': r[3],
                     'both_fail': r[4], 'p_value': r[5], 'n': r[6]} for r in mcnemar_results],
        'bootstrap_delta': [{'metric': r[0], 'delta_pp': r[1], 'ci_lo': r[2],
                             'ci_hi': r[3], 'n_pairs': r[4]} for r in boot_rows],
        'cross_comparison': [{'metric': r[0], 'kimi_3k_pct': r[1], 'kimi_3k_ci': [r[2], r[3]],
                              'llama_3k_pct': r[4], 'llama_3k_ci': [r[5], r[6]],
                              'delta_pp': r[7]} for r in cross_rows],
    }
    with open('../KIMI_3K_INFERENCE.json', 'w') as f:
        json.dump(out_json, f, indent=2)
    print('  ✓ ../KIMI_3K_INFERENCE.json')


if __name__ == '__main__':
    main()
