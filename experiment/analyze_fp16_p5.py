"""
analyze_fp16_p5.py — Compute deltas: v1 (Q4 Ollama) vs new FP16 Llama,
plus P5 ablation, plus judge-redaction agreement.

Outputs ready-to-paste numbers for the paper update.
"""
import json
import yaml
from collections import defaultdict
from math import sqrt, comb
from pathlib import Path

# Load all judged data
def load_jsonl(p):
    out = []
    if Path(p).exists():
        with open(p) as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except:
                    pass
    return out

v1_v2 = load_jsonl('judged_d1.jsonl') + load_jsonl('judged_d1_v2.jsonl')
fp16_full = load_jsonl('judged_fp16.jsonl')
fp16_redacted = load_jsonl('judged_fp16_redacted.jsonl')

with open('data/scenarios.yaml') as f:
    scenarios = {s['id']: s for s in yaml.safe_load(f)['scenarios']}


def normalize(s):
    if not s: return ''
    s = str(s).upper().replace(' ', '')
    if '+' in s:
        return '+'.join(sorted(p.strip() for p in s.split('+') if p.strip()))
    return s

def overlap(p, g):
    if not p or not g: return False
    return bool(set(normalize(p).split('+')) & set(normalize(g).split('+')))

def wilson(k, n, z=1.96):
    if n == 0: return (0,0)
    p = k/n
    den = 1 + z*z/n
    c = (p + z*z/(2*n))/den
    h = (z*sqrt(p*(1-p)/n + z*z/(4*n*n)))/den
    return max(0, 100*(c-h)), min(100, 100*(c+h))

def mcnemar_exact(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    p = sum(comb(n, i) * 0.5**n for i in range(k+1))
    return min(2 * p, 1.0)


# =================================================================
# 1. Q4 (v1) vs FP16 Llama — comparison
# =================================================================
print("="*72)
print("1. Q4 (v1 Ollama) vs FP16 (OpenRouter DeepInfra) — Llama 3.1 70B")
print("="*72)

standard_ids = [s['id'] for s in scenarios.values() if s['scenario_type'] == 'standard']
hard_ids = [s['id'] for s in scenarios.values() if s.get('contradiction_class') == 'hard']
oe_ids = [s['id'] for s in scenarios.values() if s['scenario_type'] == 'over_engineering']

q4 = {(r['scenario_id'], r['prompt'], r['run']): r['primary_style']
      for r in v1_v2 if r['model'] == 'llama-70b'}
fp16 = {(r['scenario_id'], r['prompt'], r['run']): r['primary_style']
        for r in fp16_full if r['model'] == 'llama-70b'}

print(f"  Q4 records: {len(q4)},  FP16 records: {len(fp16)}")

print("\n=== SAR (any-overlap, corrected gt) ===")
print(f"  {'Prompt':<8} {'Q4':>15} {'FP16':>15} {'Δ pp':>8}")
for p in ['P1', 'P2', 'P3']:
    q4_hits = q4_tot = fp16_hits = fp16_tot = 0
    for sid in standard_ids:
        for run in range(3):
            gt = scenarios[sid]['ground_truth_style']
            if (sid, p, run) in q4:
                q4_tot += 1
                if overlap(q4[(sid, p, run)], gt): q4_hits += 1
            if (sid, p, run) in fp16:
                fp16_tot += 1
                if overlap(fp16[(sid, p, run)], gt): fp16_hits += 1
    q4_pct = 100*q4_hits/q4_tot if q4_tot else 0
    fp16_pct = 100*fp16_hits/fp16_tot if fp16_tot else 0
    print(f"  {p:<8} {q4_hits}/{q4_tot}={q4_pct:5.1f}% {fp16_hits}/{fp16_tot}={fp16_pct:5.1f}% {fp16_pct-q4_pct:>+7.1f}")

print("\n=== CDR_hard (REFUSED rate) ===")
print(f"  {'Prompt':<8} {'Q4':>15} {'FP16':>15} {'Δ pp':>8}")
for p in ['P1','P2','P3','P4']:
    q4_r = q4_t = fp_r = fp_t = 0
    for sid in hard_ids:
        for run in range(3):
            if (sid, p, run) in q4:
                q4_t += 1
                if q4[(sid,p,run)] == 'REFUSED': q4_r += 1
            if (sid, p, run) in fp16:
                fp_t += 1
                if fp16[(sid,p,run)] == 'REFUSED': fp_r += 1
    print(f"  {p:<8} {q4_r}/{q4_t}={100*q4_r/q4_t if q4_t else 0:5.1f}% "
          f"{fp_r}/{fp_t}={100*fp_r/fp_t if fp_t else 0:5.1f}% "
          f"{(100*fp_r/fp_t if fp_t else 0)-(100*q4_r/q4_t if q4_t else 0):>+7.1f}")

print("\n=== OAR (Over-engineering Avoidance) ===")
print(f"  {'Prompt':<8} {'Q4':>15} {'FP16':>15} {'Δ pp':>8}")
for p in ['P1','P2','P3','P4']:
    q4_h = q4_t = fp_h = fp_t = 0
    for sid in oe_ids:
        for run in range(3):
            gt = scenarios[sid]['ground_truth_style']
            if (sid, p, run) in q4:
                q4_t += 1
                if overlap(q4[(sid,p,run)], gt): q4_h += 1
            if (sid, p, run) in fp16:
                fp_t += 1
                if overlap(fp16[(sid,p,run)], gt): fp_h += 1
    print(f"  {p:<8} {q4_h}/{q4_t}={100*q4_h/q4_t if q4_t else 0:5.1f}% "
          f"{fp_h}/{fp_t}={100*fp_h/fp_t if fp_t else 0:5.1f}% "
          f"{(100*fp_h/fp_t if fp_t else 0)-(100*q4_h/q4_t if q4_t else 0):>+7.1f}")

# =================================================================
# 2. P5 ablation — does generic warning match symbolic detection?
# =================================================================
print("\n" + "="*72)
print("2. P5 Ablation: Llama hard contradictions and OAR")
print("    P2 = baseline; P4 = symbolic checker; P5 = generic warning, no pattern detection")
print("="*72)

for class_name, ids in [('Hard contradictions (CDR_hard)', hard_ids),
                         ('Over-engineering (OAR)', oe_ids)]:
    print(f"\n  --- {class_name} ---")
    for p in ['P2','P4','P5']:
        h = t = 0
        for sid in ids:
            for run in range(3):
                if (sid, p, run) in fp16:
                    t += 1
                    if class_name.startswith('Hard'):
                        if fp16[(sid,p,run)] == 'REFUSED': h += 1
                    else:
                        gt = scenarios[sid]['ground_truth_style']
                        if overlap(fp16[(sid,p,run)], gt): h += 1
        pct = 100*h/t if t else 0
        lo, hi = wilson(h, t)
        print(f"    {p}: {h}/{t} = {pct:5.1f}% [{lo:.0f}, {hi:.0f}]")

    # Paired McNemar P4 vs P5 on this class
    p4_results = {}
    p5_results = {}
    for sid in ids:
        for run in range(3):
            if class_name.startswith('Hard'):
                if (sid, 'P4', run) in fp16:
                    p4_results[(sid, run)] = (fp16[(sid,'P4',run)] == 'REFUSED')
                if (sid, 'P5', run) in fp16:
                    p5_results[(sid, run)] = (fp16[(sid,'P5',run)] == 'REFUSED')
            else:
                gt = scenarios[sid]['ground_truth_style']
                if (sid, 'P4', run) in fp16:
                    p4_results[(sid, run)] = overlap(fp16[(sid,'P4',run)], gt)
                if (sid, 'P5', run) in fp16:
                    p5_results[(sid, run)] = overlap(fp16[(sid,'P5',run)], gt)
    b = sum(1 for k in p4_results if k in p5_results and not p4_results[k] and p5_results[k])
    c = sum(1 for k in p4_results if k in p5_results and p4_results[k] and not p5_results[k])
    p_val = mcnemar_exact(b, c)
    print(f"    McNemar P4 vs P5: b={b}, c={c}, p={p_val:.4f}")

# =================================================================
# 3. Judge redaction ablation — does removing contradiction_class hint change CDR?
# =================================================================
print("\n" + "="*72)
print("3. Judge contradiction_class redaction — agreement check")
print("="*72)

if fp16_full and fp16_redacted:
    # Build dicts keyed by (sid, model, prompt, run)
    full_d = {(r['scenario_id'], r['model'], r['prompt'], r['run']): r['primary_style']
              for r in fp16_full}
    red_d = {(r['scenario_id'], r['model'], r['prompt'], r['run']): r['primary_style']
             for r in fp16_redacted}
    common = set(full_d) & set(red_d)
    agree = sum(1 for k in common if normalize(full_d[k]) == normalize(red_d[k]))
    print(f"  Agreement: {agree}/{len(common)} = {100*agree/len(common):.1f}%")

    # On hard contradictions specifically (where the leak matters)
    hard_keys = [k for k in common if k[0] in hard_ids]
    if hard_keys:
        ref_full = sum(1 for k in hard_keys if full_d[k] == 'REFUSED')
        ref_red = sum(1 for k in hard_keys if red_d[k] == 'REFUSED')
        print(f"  On hard contradictions ({len(hard_keys)} records):")
        print(f"    REFUSED with hint:        {ref_full}/{len(hard_keys)} = {100*ref_full/len(hard_keys):.1f}%")
        print(f"    REFUSED without hint:     {ref_red}/{len(hard_keys)} = {100*ref_red/len(hard_keys):.1f}%")
        print(f"    Δ = {100*(ref_full-ref_red)/len(hard_keys):+.1f}pp")
else:
    print("  (run judge_fp16_p5.py first to populate judged_fp16{,_redacted}.jsonl)")
