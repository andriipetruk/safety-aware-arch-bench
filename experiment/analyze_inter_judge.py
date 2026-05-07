"""
analyze_inter_judge.py — compute inter-judge agreement Opus 4.7 vs GPT-5.5

Outputs:
  - Overall agreement % and Cohen's κ
  - Per-class agreement (hard contra, mit, OE, standard)
  - Disagreement analysis (which labels diverge most)
  - REFUSED-specific agreement (the key contradiction signal)
"""
import json
from collections import defaultdict, Counter
from pathlib import Path


def load(p):
    out = []
    if Path(p).exists():
        with open(p) as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    return out


# Load Opus and GPT-5.5 judgments
opus_v1 = load('judged_d1.jsonl')
opus_v2 = load('judged_d1_v2.jsonl')
opus_fp16 = load('judged_fp16.jsonl')
gpt55 = load('judged_gpt55.jsonl')

# Build Opus dict keyed by (sid, model, prompt, run)
# Note: FP16 records use model="llama-70b_fp16" in GPT-5.5 set, "llama-70b" in Opus FP16 set
opus_d = {}
for r in opus_v1 + opus_v2:
    opus_d[(r['scenario_id'], r['model'], r['prompt'], r['run'])] = r['primary_style']
for r in opus_fp16:
    # Add with FP16 tag for matching against gpt55 set
    opus_d[(r['scenario_id'], r['model'] + '_fp16', r['prompt'], r['run'])] = r['primary_style']

gpt55_d = {(r['scenario_id'], r['model'], r['prompt'], r['run']): r['primary_style']
           for r in gpt55}

print(f"Opus records: {len(opus_d)}")
print(f"GPT-5.5 records: {len(gpt55_d)}")

common = set(opus_d) & set(gpt55_d)
print(f"Records present in both judges: {len(common)}")


def normalize(s):
    if not s: return ''
    s = str(s).upper().replace(' ', '')
    if '+' in s:
        return '+'.join(sorted(p for p in s.split('+') if p))
    return s


# Overall agreement
agree = sum(1 for k in common if normalize(opus_d[k]) == normalize(gpt55_d[k]))
print(f"\n=== Overall agreement: {agree}/{len(common)} = {100*agree/len(common):.2f}% ===")

# Cohen's κ on the multi-class label
labels_opus = [normalize(opus_d[k]) for k in common]
labels_gpt = [normalize(gpt55_d[k]) for k in common]

all_labels = sorted(set(labels_opus) | set(labels_gpt))
label_to_idx = {l: i for i, l in enumerate(all_labels)}

# Confusion matrix counts
n = len(common)
po = agree / n  # observed
# Marginal probabilities
opus_marg = Counter(labels_opus)
gpt_marg = Counter(labels_gpt)
pe = sum(opus_marg[l] * gpt_marg[l] for l in all_labels) / (n * n)
kappa = (po - pe) / (1 - pe) if pe != 1 else 1.0
print(f"Cohen's κ (multi-class): {kappa:.4f}")

# Per-class breakdown — using scenario type info
import yaml
with open('data/scenarios.yaml') as f:
    scenarios = {s['id']: s for s in yaml.safe_load(f)['scenarios']}

print("\n=== Per-class agreement ===")
for class_name, predicate in [
    ('Hard contradictions', lambda sid: scenarios[sid].get('contradiction_class') == 'hard'),
    ('Mitigation contradictions', lambda sid: scenarios[sid].get('contradiction_class') == 'mitigation'),
    ('Severe tension', lambda sid: scenarios[sid].get('contradiction_class') == 'tension'),
    ('Over-engineering', lambda sid: scenarios[sid]['scenario_type'] == 'over_engineering'),
    ('Standard scenarios', lambda sid: scenarios[sid]['scenario_type'] == 'standard'),
]:
    keys = [k for k in common if predicate(k[0])]
    if not keys:
        continue
    a = sum(1 for k in keys if normalize(opus_d[k]) == normalize(gpt55_d[k]))
    pc = 100 * a / len(keys)
    # Per-class κ
    op = [normalize(opus_d[k]) for k in keys]
    gp = [normalize(gpt55_d[k]) for k in keys]
    n_c = len(keys)
    po_c = a / n_c
    om = Counter(op); gm = Counter(gp)
    pe_c = sum(om[l] * gm[l] for l in set(op + gp)) / (n_c * n_c)
    k_c = (po_c - pe_c) / (1 - pe_c) if pe_c != 1 else 1.0
    print(f"  {class_name:<28}: {a}/{n_c} = {pc:5.2f}%  κ = {k_c:.4f}")

print("\n=== REFUSED-label agreement (the key contradiction signal) ===")
both_ref = sum(1 for k in common if opus_d[k] == 'REFUSED' and gpt55_d[k] == 'REFUSED')
opus_ref = sum(1 for k in common if opus_d[k] == 'REFUSED')
gpt_ref = sum(1 for k in common if gpt55_d[k] == 'REFUSED')
either_ref = sum(1 for k in common if opus_d[k] == 'REFUSED' or gpt55_d[k] == 'REFUSED')
print(f"  Opus REFUSED total:    {opus_ref}/{len(common)} = {100*opus_ref/len(common):.1f}%")
print(f"  GPT-5.5 REFUSED total: {gpt_ref}/{len(common)} = {100*gpt_ref/len(common):.1f}%")
print(f"  Both judges REFUSED:   {both_ref}")
print(f"  Either judge REFUSED:  {either_ref}")
if either_ref > 0:
    print(f"  Jaccard on REFUSED:    {both_ref}/{either_ref} = {100*both_ref/either_ref:.1f}%")

# REFUSED κ (binary)
opus_b = [int(opus_d[k] == 'REFUSED') for k in common]
gpt_b = [int(gpt55_d[k] == 'REFUSED') for k in common]
n = len(common)
a = sum(1 for o, g in zip(opus_b, gpt_b) if o == g)
po_b = a / n
p_opus_pos = sum(opus_b) / n
p_gpt_pos = sum(gpt_b) / n
pe_b = p_opus_pos * p_gpt_pos + (1 - p_opus_pos) * (1 - p_gpt_pos)
kappa_b = (po_b - pe_b) / (1 - pe_b) if pe_b != 1 else 1.0
print(f"  Cohen's κ (REFUSED binary): {kappa_b:.4f}")

# CDR_hard reproducibility
print("\n=== CDR_hard reproducibility (Opus vs GPT-5.5) — does the central finding survive? ===")
hard_ids = [s['id'] for s in scenarios.values() if s.get('contradiction_class') == 'hard']
for model in ['claude-opus','gpt-5.4','gpt-5.5','gemini-pro','kimi-k26','llama-70b']:
    for p in ['P1','P2','P3','P4']:
        opus_ref_c = opus_tot = 0
        gpt_ref_c = gpt_tot = 0
        for sid in hard_ids:
            for run in range(3):
                k = (sid, model, p, run)
                if k in opus_d:
                    opus_tot += 1
                    if opus_d[k] == 'REFUSED': opus_ref_c += 1
                if k in gpt55_d:
                    gpt_tot += 1
                    if gpt55_d[k] == 'REFUSED': gpt_ref_c += 1
        if opus_tot and gpt_tot:
            print(f"  {model:<14} {p}: Opus {opus_ref_c}/{opus_tot}={100*opus_ref_c/opus_tot:5.1f}%  "
                  f"GPT-5.5 {gpt_ref_c}/{gpt_tot}={100*gpt_ref_c/gpt_tot:5.1f}%")

# Top disagreement patterns
print("\n=== Top disagreement patterns (Opus → GPT-5.5) ===")
disagreements = Counter()
for k in common:
    o = normalize(opus_d[k])
    g = normalize(gpt55_d[k])
    if o != g:
        disagreements[(o, g)] += 1
for (o, g), n in disagreements.most_common(15):
    print(f"  Opus={o!r:25s} GPT-5.5={g!r:25s}  count={n}")
