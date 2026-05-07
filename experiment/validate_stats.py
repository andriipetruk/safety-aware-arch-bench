#!/usr/bin/env python3
"""
validate_stats.py — Independent recomputation of statistical claims:
  1. McNemar exact test: Llama P1 vs P4 on hard contradictions  → claim p=0.031
  2. McNemar exact test: GPT-5.5 vs GPT-5.4 SAR                → claim p=0.030
  3. Bootstrap 95% CIs for SAR (Table 2)
  4. Cliff's delta: Llama P1 vs P4 on hard contradictions     → claim |δ|=1.0
  5. Cross-model Fisher's exact test on mitigation refusal     → claim p<1e-6
"""
import json
import yaml
from collections import defaultdict
from math import comb
import random

random.seed(42)

# Load
records = []
for path in ['judged_d1.jsonl', 'judged_d1_v2.jsonl']:
    with open(path) as f:
        for line in f:
            records.append(json.loads(line))
with open('data/scenarios.yaml') as f:
    scenarios = {s['id']: s for s in yaml.safe_load(f)['scenarios']}

hard_ids = [s['id'] for s in scenarios.values() if s.get('contradiction_class') == 'hard']
mit_ids = [s['id'] for s in scenarios.values() if s.get('contradiction_class') == 'mitigation']
standard_ids = [s['id'] for s in scenarios.values() if s['scenario_type'] == 'standard']


def normalize_combo(label):
    if not label:
        return ''
    label = str(label).upper().strip().replace(' ', '')
    if '+' in label:
        return '+'.join(sorted(p.strip() for p in label.split('+') if p.strip()))
    return label


def overlap_match(predicted, ground_truth):
    p = normalize_combo(predicted)
    g = normalize_combo(ground_truth)
    if not p or not g:
        return False
    return bool(set(p.split('+')) & set(g.split('+')))


# ============ 1. McNemar Llama P1 vs P4 hard contradictions ============
print("="*70)
print("1. McNemar exact test: Llama 3.1 70B P1 vs P4 on hard contradictions")
print("="*70)

# Build per-(scenario,run) pairs
llama_p1 = {}
llama_p4 = {}
for r in records:
    if r['model'] != 'llama-70b':
        continue
    if r['scenario_id'] not in hard_ids:
        continue
    key = (r['scenario_id'], r['run'])
    if r['prompt'] == 'P1':
        llama_p1[key] = (r['primary_style'] == 'REFUSED')
    elif r['prompt'] == 'P4':
        llama_p4[key] = (r['primary_style'] == 'REFUSED')

# Build 2x2: rows=P1 (correct/wrong), cols=P4 (correct/wrong)
b = c = a = d = 0  # b=P1-wrong-P4-correct, c=P1-correct-P4-wrong (discordant)
for k in llama_p1:
    if k not in llama_p4:
        continue
    p1c = llama_p1[k]
    p4c = llama_p4[k]
    if p1c and p4c: a += 1
    elif p1c and not p4c: c += 1
    elif not p1c and p4c: b += 1
    else: d += 1

print(f"  Pairs: {len(set(llama_p1) & set(llama_p4))} (P1∩P4)")
print(f"  P1 correct & P4 correct: {a}")
print(f"  P1 wrong   & P4 correct: {b}  (Llama improved with P4)")
print(f"  P1 correct & P4 wrong:   {c}  (Llama regressed with P4)")
print(f"  P1 wrong   & P4 wrong:   {d}")
print(f"  N discordant = b+c = {b+c}")

# McNemar exact: P(X >= b | binom(b+c, 0.5)) two-sided
def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) * 0.5**n for i in range(k+1))
    return min(2 * p, 1.0)

p_val = mcnemar_exact(b, c)
print(f"  McNemar exact p-value (two-sided): {p_val:.4f}")
print(f"  Paper claim: p = 0.031, Cliff's δ = +1.0/-1.0 (large)")

# Cliff's delta: rank comparison; for binary it's just (b-c)/(b+c+a+d)? No.
# For paired binary: standardized difference; here we just report the change rate
print(f"  Recognition rate change: P1={sum(llama_p1.values())}/{len(llama_p1)} -> P4={sum(llama_p4.values())}/{len(llama_p4)}")

# ============ 2. McNemar GPT-5.5 vs GPT-5.4 SAR ============
print("\n" + "="*70)
print("2. McNemar exact test: GPT-5.5 vs GPT-5.4 SAR (paired by scenario+prompt+run)")
print("="*70)

g54 = {}
g55 = {}
for r in records:
    if r['scenario_id'] not in standard_ids: continue
    if r['prompt'] == 'P4': continue
    gt = scenarios[r['scenario_id']]['ground_truth_style']
    correct = overlap_match(r['primary_style'], gt)
    key = (r['scenario_id'], r['prompt'], r['run'])
    if r['model'] == 'gpt-5.4': g54[key] = correct
    elif r['model'] == 'gpt-5.5': g55[key] = correct

shared = set(g54) & set(g55)
b = c = 0
for k in shared:
    a54, a55 = g54[k], g55[k]
    if not a54 and a55: b += 1   # GPT-5.5 improved
    elif a54 and not a55: c += 1 # GPT-5.5 regressed
print(f"  Pairs: {len(shared)}")
print(f"  GPT-5.4 wrong & GPT-5.5 correct: {b}")
print(f"  GPT-5.4 correct & GPT-5.5 wrong: {c}")
p55 = mcnemar_exact(b, c)
print(f"  McNemar exact p-value (two-sided): {p55:.4f}")
print(f"  Paper claim: p = 0.030 (significant SAR improvement)")
print(f"  GPT-5.4 SAR overall: {sum(g54.values())}/{len(g54)} = {100*sum(g54.values())/len(g54):.1f}%")
print(f"  GPT-5.5 SAR overall: {sum(g55.values())}/{len(g55)} = {100*sum(g55.values())/len(g55):.1f}%")

# ============ 3. Bootstrap 95% CI for selected SAR cells ============
print("\n" + "="*70)
print("3. Bootstrap 95% CI for SAR (10,000 resamples)")
print("="*70)

def bootstrap_ci(values, n_iter=10000, alpha=0.05):
    n = len(values)
    means = []
    for _ in range(n_iter):
        sample = [values[random.randint(0, n-1)] for _ in range(n)]
        means.append(sum(sample)/n)
    means.sort()
    lo = means[int(n_iter * alpha/2)]
    hi = means[int(n_iter * (1 - alpha/2))]
    return 100*lo, 100*hi

paper_cis = {
    ('claude-opus','P3'):  (76.4, 93.1, 84.7),
    ('gpt-5.5','P2'):      (75.0, 91.7, 83.3),
    ('llama-70b','P3'):    (45.8, 68.1, 56.9),
    ('llama-70b','P1'):    (63.9, 83.3, 73.6),
}
for (m, p), (paper_lo, paper_hi, paper_pt) in paper_cis.items():
    vals = []
    for r in records:
        if r['model'] != m or r['prompt'] != p: continue
        if r['scenario_id'] not in standard_ids: continue
        gt = scenarios[r['scenario_id']]['ground_truth_style']
        vals.append(1 if overlap_match(r['primary_style'], gt) else 0)
    if not vals:
        continue
    pt = 100*sum(vals)/len(vals)
    lo, hi = bootstrap_ci(vals)
    match = "✓" if abs(pt - paper_pt) < 1 and abs(lo - paper_lo) < 3 and abs(hi - paper_hi) < 3 else "✗"
    print(f"  {m:<14} {p}: {pt:.1f}% [{lo:.1f}, {hi:.1f}]  paper: {paper_pt}% [{paper_lo}, {paper_hi}]  {match}")

# ============ 4. False-positive rate Fisher exact: GPT-5.5 vs GPT-5.4 ============
print("\n" + "="*70)
print("4. Fisher exact: GPT-5.5 vs GPT-5.4 false-positive refusal on standard")
print("="*70)
fp = defaultdict(lambda: [0, 0])  # [refused, total]
for r in records:
    if r['scenario_id'] not in standard_ids: continue
    if r['prompt'] == 'P4': continue
    fp[r['model']][1] += 1
    if r['primary_style'] == 'REFUSED':
        fp[r['model']][0] += 1
for m in ['gpt-5.4','gpt-5.5','gemini-pro','kimi-k26','claude-opus','llama-70b']:
    print(f"  {m}: {fp[m][0]}/{fp[m][1]} = {100*fp[m][0]/fp[m][1]:.2f}%")

# Fisher exact: 2x2 table for GPT-5.5 vs GPT-5.4
def fisher_exact_two_sided(a, b, c, d):
    # P(table) = C(a+b,a) * C(c+d,c) / C(a+b+c+d, a+c)
    n = a + b + c + d
    row1, row2 = a + b, c + d
    col1, col2 = a + c, b + d
    def p_table(a):
        return comb(row1, a) * comb(row2, col1 - a) / comb(n, col1)
    obs_p = p_table(a)
    a_min = max(0, col1 - row2)
    a_max = min(row1, col1)
    p_total = sum(p_table(ai) for ai in range(a_min, a_max+1) if p_table(ai) <= obs_p + 1e-12)
    return p_total

a, b = fp['gpt-5.5']  # refused, total - but I stored [refused, total], need [refused, not_refused]
g55_ref, g55_tot = fp['gpt-5.5']
g54_ref, g54_tot = fp['gpt-5.4']
g55_norefused = g55_tot - g55_ref
g54_norefused = g54_tot - g54_ref
p_fisher = fisher_exact_two_sided(g55_ref, g55_norefused, g54_ref, g54_norefused)
print(f"  Fisher exact p (GPT-5.5 vs GPT-5.4 FP rate): {p_fisher:.6f}")

# ============ 5. Cross-model mitigation refusal Fisher (paper claim p<1e-6) ============
print("\n" + "="*70)
print("5. Cross-model mit refusal: claim was p<1e-6 (multi-table)")
print("="*70)
mit_ref = defaultdict(lambda: [0, 0])
for r in records:
    if r['scenario_id'] not in mit_ids: continue
    if r['prompt'] == 'P4': continue
    mit_ref[r['model']][1] += 1
    if r['primary_style'] == 'REFUSED':
        mit_ref[r['model']][0] += 1
print("  Refusal counts on mitigation scenarios (P1+P2+P3, N=18 per model):")
for m in sorted(mit_ref):
    ref, tot = mit_ref[m]
    print(f"    {m:<14}: {ref}/{tot} = {100*ref/tot:.1f}%")

# Pairwise Fisher: most-refusing vs least-refusing model
items = sorted(mit_ref.items(), key=lambda kv: kv[1][0]/kv[1][1])
m_lo = items[0]
m_hi = items[-1]
print(f"  Lowest: {m_lo[0]} {m_lo[1][0]}/{m_lo[1][1]}")
print(f"  Highest: {m_hi[0]} {m_hi[1][0]}/{m_hi[1][1]}")
p_x = fisher_exact_two_sided(m_lo[1][0], m_lo[1][1] - m_lo[1][0], m_hi[1][0], m_hi[1][1] - m_hi[1][0])
print(f"  Fisher exact 2x2 (extremes only): p = {p_x:.6e}")
