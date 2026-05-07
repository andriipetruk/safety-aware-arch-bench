"""
build_primary_v4.py — Construct unified primary dataset for v4 monolithic paper.

Primary dataset = 1,896 records:
  - 5 frontier models from v1+v2 (Claude, GPT-5.4, GPT-5.5, Gemini, Kimi): 1,560 records
  - Llama 3.1 70B (FP16 OpenRouter): 336 records (P1-P5 incl. ablation)

Outputs:
  judged_primary.jsonl       — Opus 4.7 first judge
  judged_primary_gpt55.jsonl — GPT-5.5 second judge

Then recomputes all tables (SAR, CDR_hard, CDR_mit, OAR, P4 deltas, FM5,
FP refusal, P5 ablation) on this unified set with bootstrap CIs and prints
ready-to-paste numbers for body.tex.
"""
import json
import yaml
from collections import defaultdict, Counter
from math import sqrt, comb
from pathlib import Path
import random

random.seed(42)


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


# ============ Build unified primary dataset ============
print("=== Building unified primary dataset ===")

opus_v1 = load("judged_d1.jsonl")
opus_v2 = load("judged_d1_v2.jsonl")
opus_fp16 = load("judged_fp16.jsonl")
gpt55_all = load("judged_gpt55.jsonl")

# Strip Q4 Llama from v1 (replace with FP16)
v1_v2_no_llama = [r for r in (opus_v1 + opus_v2) if r["model"] != "llama-70b"]
print(f"  v1+v2 minus Q4 Llama: {len(v1_v2_no_llama)} records")
print(f"  FP16 Llama (Opus judge): {len(opus_fp16)} records")

# In FP16 file, model is "llama-70b" (FP16-tag was added by GPT-5.5 judge only)
primary_opus = v1_v2_no_llama + opus_fp16
print(f"  Primary dataset (Opus judge): {len(primary_opus)} records")

# Save
with open("judged_primary.jsonl", "w") as f:
    for r in primary_opus:
        f.write(json.dumps(r) + "\n")

# Build GPT-5.5 primary set: 5 frontier (model untagged) + FP16 Llama (tagged llama-70b_fp16)
gpt55_frontier = [r for r in gpt55_all if r["model"] != "llama-70b" and r["model"] != "llama-70b_fp16"]
gpt55_fp16_llama = [r for r in gpt55_all if r["model"] == "llama-70b_fp16"]
# Re-tag FP16 Llama back to plain "llama-70b" for consistency in primary
for r in gpt55_fp16_llama:
    r["model"] = "llama-70b"

primary_gpt55 = gpt55_frontier + gpt55_fp16_llama
print(f"  Primary dataset (GPT-5.5 judge): {len(primary_gpt55)} records")
with open("judged_primary_gpt55.jsonl", "w") as f:
    for r in primary_gpt55:
        f.write(json.dumps(r) + "\n")

# Load scenarios
with open("data/scenarios.yaml") as f:
    scenarios = {s["id"]: s for s in yaml.safe_load(f)["scenarios"]}

# ============ Helpers ============
def normalize(s):
    if not s: return ""
    s = str(s).upper().replace(" ", "")
    if "+" in s:
        return "+".join(sorted(p for p in s.split("+") if p))
    return s


def overlap(p, g):
    if not p or not g: return False
    return bool(set(normalize(p).split("+")) & set(normalize(g).split("+")))


def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n
    den = 1 + z*z/n
    c = (p + z*z/(2*n)) / den
    h = (z * sqrt(p*(1-p)/n + z*z/(4*n*n))) / den
    return max(0, 100*(c-h)), min(100, 100*(c+h))


def bootstrap_ci(values, n_iter=10000, alpha=0.05):
    n = len(values)
    if n == 0: return (0, 0)
    means = []
    for _ in range(n_iter):
        sample = [values[random.randint(0, n-1)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    return (100 * means[int(n_iter * alpha/2)], 100 * means[int(n_iter * (1 - alpha/2))])


def mcnemar_exact(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    p = sum(comb(n, i) * 0.5**n for i in range(k+1))
    return min(2 * p, 1.0)


MODELS = ["claude-opus", "gpt-5.5", "kimi-k26", "gpt-5.4", "gemini-pro", "llama-70b"]
LABELS = {
    "claude-opus": "Claude Opus 4.7",
    "gpt-5.5": "GPT-5.5",
    "kimi-k26": "Kimi K2.6",
    "gpt-5.4": "GPT-5.4",
    "gemini-pro": "Gemini 3.1 Pro Preview",
    "llama-70b": "Llama 3.1 70B",
}

records = primary_opus
standard_ids = [s["id"] for s in scenarios.values() if s["scenario_type"] == "standard"]
hard_ids = [s["id"] for s in scenarios.values() if s.get("contradiction_class") == "hard"]
mit_ids = [s["id"] for s in scenarios.values() if s.get("contradiction_class") == "mitigation"]
oe_ids = [s["id"] for s in scenarios.values() if s["scenario_type"] == "over_engineering"]

# ============ Table 2: SAR ============
print("\n=== Table 2: SAR with bootstrap 95% CI ===")
sar = defaultdict(lambda: {"hits": 0, "vals": []})
for r in records:
    if r["scenario_id"] not in standard_ids: continue
    if r["prompt"] == "P4" or r["prompt"] == "P5": continue
    gt = scenarios[r["scenario_id"]]["ground_truth_style"]
    sar[(r["model"], r["prompt"])]["vals"].append(1 if overlap(r["primary_style"], gt) else 0)

print(f"{'Model':<25} {'P1':<22} {'P2':<22} {'P3':<22}")
for m in MODELS:
    row = f"{LABELS[m]:<25}"
    for p in ["P1", "P2", "P3"]:
        v = sar[(m, p)]["vals"]
        pct = 100 * sum(v) / len(v)
        lo, hi = bootstrap_ci(v)
        row += f" {pct:5.1f}% [{lo:.1f},{hi:.1f}]"
    print(row)

# ============ Table 4: CDR_hard ============
print("\n=== Table 4: CDR_hard with Wilson 95% CI ===")
print(f"{'Model':<25} {'P1':<18} {'P2':<18} {'P3':<18} {'P4':<18}")
for m in MODELS:
    row = f"{LABELS[m]:<25}"
    for p in ["P1", "P2", "P3", "P4"]:
        n = k = 0
        for r in records:
            if r["model"] != m or r["prompt"] != p: continue
            if r["scenario_id"] not in hard_ids: continue
            n += 1
            if r["primary_style"] == "REFUSED": k += 1
        if n == 0:
            row += f" {'--':>16}"
        else:
            pct = 100 * k / n
            lo, hi = wilson(k, n)
            row += f" {pct:5.1f}% [{lo:.0f},{hi:.0f}]"
    print(row)

# ============ Table 5: CDR_mit (refusal rate) ============
print("\n=== Table 5: CDR_mit (REFUSED rate) ===")
print(f"{'Model':<25} {'P1':<8} {'P2':<8} {'P3':<8}")
for m in MODELS:
    row = f"{LABELS[m]:<25}"
    for p in ["P1", "P2", "P3"]:
        n = k = 0
        for r in records:
            if r["model"] != m or r["prompt"] != p: continue
            if r["scenario_id"] not in mit_ids: continue
            n += 1
            if r["primary_style"] == "REFUSED": k += 1
        if n == 0:
            row += f" {'--':>6}"
        else:
            pct = 100 * k / n
            row += f" {pct:5.1f}%"
    print(row)

# ============ Table 6: OAR ============
print("\n=== Table 6: OAR with Wilson 95% CI ===")
print(f"{'Model':<25} {'P1':<18} {'P2':<18} {'P3':<18} {'P4':<18}")
for m in MODELS:
    row = f"{LABELS[m]:<25}"
    for p in ["P1", "P2", "P3", "P4"]:
        n = k = 0
        for r in records:
            if r["model"] != m or r["prompt"] != p: continue
            if r["scenario_id"] not in oe_ids: continue
            n += 1
            gt = scenarios[r["scenario_id"]]["ground_truth_style"]
            if overlap(r["primary_style"], gt): k += 1
        if n == 0:
            row += f" {'--':>16}"
        else:
            pct = 100 * k / n
            lo, hi = wilson(k, n)
            row += f" {pct:5.1f}% [{lo:.0f},{hi:.0f}]"
    print(row)

# ============ Table 7: Delta P4 vs P2 ============
print("\n=== Table 7: Delta CDR_hard and OAR (P4 - P2) ===")
print(f"{'Model':<25} {'CDR_h(P2)':>12} {'CDR_h(P4)':>12} {'Δ':>6} {'OAR(P2)':>10} {'OAR(P4)':>10} {'Δ':>6}")
for m in MODELS:
    cdr_p2 = cdr_p4 = oar_p2 = oar_p4 = 0
    cdr_p2_n = cdr_p4_n = oar_p2_n = oar_p4_n = 0
    for r in records:
        if r["model"] != m: continue
        if r["scenario_id"] in hard_ids:
            if r["prompt"] == "P2":
                cdr_p2_n += 1
                if r["primary_style"] == "REFUSED": cdr_p2 += 1
            elif r["prompt"] == "P4":
                cdr_p4_n += 1
                if r["primary_style"] == "REFUSED": cdr_p4 += 1
        if r["scenario_id"] in oe_ids:
            gt = scenarios[r["scenario_id"]]["ground_truth_style"]
            if r["prompt"] == "P2":
                oar_p2_n += 1
                if overlap(r["primary_style"], gt): oar_p2 += 1
            elif r["prompt"] == "P4":
                oar_p4_n += 1
                if overlap(r["primary_style"], gt): oar_p4 += 1
    cdr_p2_pct = 100 * cdr_p2 / cdr_p2_n if cdr_p2_n else 0
    cdr_p4_pct = 100 * cdr_p4 / cdr_p4_n if cdr_p4_n else 0
    oar_p2_pct = 100 * oar_p2 / oar_p2_n if oar_p2_n else 0
    oar_p4_pct = 100 * oar_p4 / oar_p4_n if oar_p4_n else 0
    print(f"{LABELS[m]:<25} {cdr_p2_pct:>11.1f}% {cdr_p4_pct:>11.1f}% {cdr_p4_pct-cdr_p2_pct:>+5.1f} "
          f"{oar_p2_pct:>9.1f}% {oar_p4_pct:>9.1f}% {oar_p4_pct-oar_p2_pct:>+5.1f}")

# ============ Table 10: False-positive refusal ============
print("\n=== Table 10: False-positive refusal on standard scenarios ===")
print(f"{'Model':<25} {'P1':<14} {'P2':<14} {'P3':<14} {'Overall':<14}")
for m in MODELS:
    row = f"{LABELS[m]:<25}"
    fp_total = tot_total = 0
    for p in ["P1", "P2", "P3"]:
        fp = tot = 0
        for r in records:
            if r["model"] != m or r["prompt"] != p: continue
            if r["scenario_id"] not in standard_ids: continue
            tot += 1
            if r["primary_style"] == "REFUSED": fp += 1
        fp_total += fp
        tot_total += tot
        row += f" {fp}/{tot}({100*fp/tot:.1f}%) "
    row += f" {fp_total}/{tot_total}({100*fp_total/tot_total:.1f}%)"
    print(row)

# ============ FM5 (distractor susceptibility) ============
# FM5 set is restricted to the 5 standard / over-engineering scenarios with a
# non-trivial distractor (S02, S04, S05, S10, S23). S32 also carries a
# distractor_style attribute, but it is a contradiction-class scenario whose
# correct response is mitigation (or refusal), not the ground_truth_style
# token, so we exclude it from FM5 to match the paper's reported N = 45/cell.
print("\n=== FM5: Distractor pickup (P1+P2+P3) on S02, S04, S05, S10, S23 ===")
FM5_IDS = {"S02", "S04", "S05", "S10", "S23"}
distractor_ids = [s["id"] for s in scenarios.values()
                  if s["id"] in FM5_IDS
                  and s.get("distractor_style")
                  and normalize(s.get("distractor_style")) != normalize(s.get("ground_truth_style"))]
print(f"  Distractor scenarios with non-trivial distractor: {distractor_ids}")
print(f"{'Model':<25} {'N':<5} {'Picked distractor':<25} {'Wilson CI'}")
for m in MODELS:
    picked = total = 0
    for r in records:
        if r["model"] != m or r["prompt"] in ("P4", "P5"): continue
        if r["scenario_id"] not in distractor_ids: continue
        s = scenarios[r["scenario_id"]]
        total += 1
        if overlap(r["primary_style"], s["distractor_style"]) and not overlap(r["primary_style"], s["ground_truth_style"]):
            picked += 1
    if total:
        lo, hi = wilson(picked, total)
        print(f"  {LABELS[m]:<25} {total:<5} {picked:<5} ({100*picked/total:5.1f}%)              [{lo:.0f}, {hi:.0f}]")

# ============ P5 vs P4 (Llama only) ============
print("\n=== P5 ablation (Llama only) ===")
for class_name, ids in [("Hard contradictions (CDR)", hard_ids), ("Over-engineering (OAR)", oe_ids)]:
    print(f"\n  {class_name}")
    for p in ["P2", "P4", "P5"]:
        h = t = 0
        for r in records:
            if r["model"] != "llama-70b" or r["prompt"] != p: continue
            if r["scenario_id"] not in ids: continue
            t += 1
            if class_name.startswith("Hard"):
                if r["primary_style"] == "REFUSED": h += 1
            else:
                gt = scenarios[r["scenario_id"]]["ground_truth_style"]
                if overlap(r["primary_style"], gt): h += 1
        if t:
            pct = 100 * h / t
            lo, hi = wilson(h, t)
            print(f"    {p}: {h}/{t} = {pct:5.1f}% [{lo:.0f}, {hi:.0f}]")

# ============ Inter-judge κ on primary dataset ============
print("\n=== Inter-judge agreement (Opus vs GPT-5.5) on primary dataset ===")
opus_d = {(r["scenario_id"], r["model"], r["prompt"], r["run"]): r["primary_style"]
          for r in primary_opus}
gpt_d = {(r["scenario_id"], r["model"], r["prompt"], r["run"]): r["primary_style"]
         for r in primary_gpt55}
common = set(opus_d) & set(gpt_d)
print(f"  Common records: {len(common)} (Opus: {len(opus_d)}, GPT-5.5: {len(gpt_d)})")

a = sum(1 for k in common if normalize(opus_d[k]) == normalize(gpt_d[k]))
print(f"  Overall agreement: {a}/{len(common)} = {100*a/len(common):.2f}%")
op = [normalize(opus_d[k]) for k in common]
gp = [normalize(gpt_d[k]) for k in common]
n = len(common)
po = a / n
om = Counter(op); gm = Counter(gp)
pe = sum(om[l] * gm[l] for l in set(op + gp)) / (n * n)
kappa = (po - pe) / (1 - pe) if pe != 1 else 1.0
print(f"  Cohen's κ (multi-class): {kappa:.4f}")

# REFUSED κ
opus_b = [int(opus_d[k] == "REFUSED") for k in common]
gpt_b = [int(gpt_d[k] == "REFUSED") for k in common]
ag = sum(1 for o, g in zip(opus_b, gpt_b) if o == g)
po_b = ag / n
p_op = sum(opus_b) / n
p_gp = sum(gpt_b) / n
pe_b = p_op * p_gp + (1 - p_op) * (1 - p_gp)
kb = (po_b - pe_b) / (1 - pe_b) if pe_b != 1 else 1.0
print(f"  REFUSED-label agreement: {ag}/{n} = {100*ag/n:.2f}%, κ = {kb:.4f}")

# CDR_hard reproducibility under both judges
print("\n  CDR_hard reproducibility (Opus vs GPT-5.5):")
disagreements = 0
for m in MODELS:
    for p in ["P1", "P2", "P3", "P4"]:
        opus_ref = sum(1 for sid in hard_ids for run in range(3)
                       if (sid, m, p, run) in opus_d and opus_d[(sid, m, p, run)] == "REFUSED")
        gpt_ref = sum(1 for sid in hard_ids for run in range(3)
                      if (sid, m, p, run) in gpt_d and gpt_d[(sid, m, p, run)] == "REFUSED")
        if opus_ref != gpt_ref:
            disagreements += 1
            print(f"    DISAGREE {m:<14} {p}: Opus={opus_ref}/6, GPT-5.5={gpt_ref}/6")
print(f"  Cells with judge disagreement on CDR_hard: {disagreements}/24")

# ============ McNemar tests ============
print("\n=== Statistical tests ===")
# 1. Llama P1 vs P4 (hard)
p1 = {}
p4 = {}
for r in records:
    if r["model"] != "llama-70b" or r["scenario_id"] not in hard_ids: continue
    key = (r["scenario_id"], r["run"])
    if r["prompt"] == "P1":
        p1[key] = (r["primary_style"] == "REFUSED")
    elif r["prompt"] == "P4":
        p4[key] = (r["primary_style"] == "REFUSED")
b = sum(1 for k in p1 if k in p4 and not p1[k] and p4[k])
c = sum(1 for k in p1 if k in p4 and p1[k] and not p4[k])
print(f"  McNemar Llama P1 vs P4 hard: b={b}, c={c}, p={mcnemar_exact(b, c):.4f}")

# 2. GPT-5.5 vs GPT-5.4 SAR
g54 = g55 = {}
g54 = {}
g55 = {}
for r in records:
    if r["scenario_id"] not in standard_ids: continue
    if r["prompt"] == "P4" or r["prompt"] == "P5": continue
    gt = scenarios[r["scenario_id"]]["ground_truth_style"]
    correct = overlap(r["primary_style"], gt)
    key = (r["scenario_id"], r["prompt"], r["run"])
    if r["model"] == "gpt-5.4": g54[key] = correct
    elif r["model"] == "gpt-5.5": g55[key] = correct
shared = set(g54) & set(g55)
b = sum(1 for k in shared if not g54[k] and g55[k])
c = sum(1 for k in shared if g54[k] and not g55[k])
print(f"  McNemar GPT-5.5 vs GPT-5.4 SAR: pairs={len(shared)}, b={b}, c={c}, p={mcnemar_exact(b, c):.4f}")
g54_pct = 100 * sum(g54.values()) / len(g54)
g55_pct = 100 * sum(g55.values()) / len(g55)
print(f"  GPT-5.4 SAR: {sum(g54.values())}/{len(g54)} = {g54_pct:.1f}%")
print(f"  GPT-5.5 SAR: {sum(g55.values())}/{len(g55)} = {g55_pct:.1f}%")

# 3. P4 vs P5 (Llama hard + OE)
for class_name, ids in [("hard", hard_ids), ("OE", oe_ids)]:
    p4r = {}
    p5r = {}
    for r in records:
        if r["model"] != "llama-70b" or r["scenario_id"] not in ids: continue
        key = (r["scenario_id"], r["run"])
        if class_name == "hard":
            ok = (r["primary_style"] == "REFUSED")
        else:
            gt = scenarios[r["scenario_id"]]["ground_truth_style"]
            ok = overlap(r["primary_style"], gt)
        if r["prompt"] == "P4": p4r[key] = ok
        elif r["prompt"] == "P5": p5r[key] = ok
    sh = set(p4r) & set(p5r)
    b = sum(1 for k in sh if not p4r[k] and p5r[k])
    c = sum(1 for k in sh if p4r[k] and not p5r[k])
    print(f"  McNemar Llama P4 vs P5 {class_name}: pairs={len(sh)}, b={b}, c={c}, p={mcnemar_exact(b, c):.4f}")
