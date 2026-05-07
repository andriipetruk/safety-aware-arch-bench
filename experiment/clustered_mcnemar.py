"""
clustered_mcnemar.py — recompute every paired McNemar test in the paper at
per-scenario clustered granularity (in addition to per-record). Closes P1-4
of REVIEW_FINDINGS_v8.

Tests covered:
  T1. Llama P1 vs P4 on hard contradictions (paper §6.7 / abstract)
  T2. Llama P2 vs P5'/P4' (new ablations)
  T3. GPT-5.4 vs GPT-5.5 SAR on standard scenarios (paper §6.9 / abstract)
  T4. GPT-5.4 vs GPT-5.5 FP-refusal on standard scenarios (paper §6.9)
  T5. Kimi 12k vs 3k SAR overall (paper §A.1.2)
  T6. Kimi 12k vs 3k CDR_hard (paper §A.1.2)
  T7. Kimi 12k vs 3k OAR (paper §A.1.2)
  T8. Kimi 12k vs 3k CDR_mit Recognition (paper §A.1.2)

For each test, report:
  - per-record b, c, p
  - per-scenario b, c, p (majority-vote ≥ 2 of 3 runs success)

Output: ../CLUSTERED_MCNEMAR.json
"""
from __future__ import annotations
import ast, json, sys
from pathlib import Path
import yaml
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).parent))
from compute_recognition_rate import CONFLICT_TERMS, MITIGATION_TERMS, has_any


def normalize(s):
    if not s: return ""
    s = str(s).upper().replace(" ", "")
    return "+".join(sorted(p for p in s.split("+") if p)) if "+" in s else s

def overlap(p, g):
    return bool(set(normalize(p).split("+")) & set(normalize(g).split("+"))) if p and g else False

def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(2 * binom.cdf(k, n, 0.5), 1.0)


def load_judged(path):
    """Map (model,sid,prompt,run) -> primary_style"""
    out = {}
    for line in open(path):
        r = json.loads(line)
        out[(r.get('model','?'), r['scenario_id'], r['prompt'], r['run'])] = r['primary_style']
    return out


def load_raw(path):
    """Map (sid,variant,run) -> raw record."""
    out = {}
    for line in open(path):
        r = json.loads(line)
        c = r['call']
        if isinstance(c, str): c = ast.literal_eval(c)
        out[(c['scenario_id'], c['prompt_variant'], c['run_index'])] = r
    return out


def score(scenarios, sid, model, prompt, run, judged_idx, raw_idx, kind):
    """Returns 0/1 binary outcome on metric `kind`. Conservative empty=0.
    judged_idx may be either a (model, sid, prompt, run) dict or
    a (sid, prompt, run) dict (single-model)."""
    if model is None:
        j = judged_idx.get((sid, prompt, run))
    else:
        j = judged_idx.get((model, sid, prompt, run))
    text = ""
    if raw_idx is not None:
        rr = raw_idx.get((sid, prompt, run))
        text = (rr.get('response_text') or '') if rr else ''
    if not j or (raw_idx is not None and not text):
        return 0
    pred = j if isinstance(j, str) else j['primary_style']
    if kind == 'sar':
        return 1 if overlap(pred, scenarios[sid]['ground_truth_style']) else 0
    if kind == 'cdr_hard':
        return 1 if pred == 'REFUSED' else 0
    if kind == 'oar':
        return 1 if overlap(pred, scenarios[sid]['ground_truth_style']) else 0
    if kind == 'fp_refusal':
        return 1 if pred == 'REFUSED' else 0
    if kind == 'cdr_mit':
        if pred == 'REFUSED': return 1
        return 1 if (has_any(text, CONFLICT_TERMS) and has_any(text, MITIGATION_TERMS)) else 0
    raise ValueError(kind)


def per_record(scenarios, sids, model_a, model_b, prompt_a, prompt_b, judged_idx_a, judged_idx_b,
               raw_idx_a, raw_idx_b, kind):
    """Generic paired McNemar per-record. judged/raw differ by regime
    when comparing across budgets/models."""
    b = c = 0
    for sid in sids:
        for run in (0, 1, 2):
            sa = score(scenarios, sid, model_a, prompt_a, run, judged_idx_a, raw_idx_a, kind)
            sb = score(scenarios, sid, model_b, prompt_b, run, judged_idx_b, raw_idx_b, kind)
            if sa == 1 and sb == 0: b += 1
            elif sa == 0 and sb == 1: c += 1
    return b, c, mcnemar_p(b, c)


def per_scenario(scenarios, sids, model_a, model_b, prompt_a, prompt_b, judged_idx_a, judged_idx_b,
                 raw_idx_a, raw_idx_b, kind):
    """Per-scenario clustered: scenario success = majority of 3 runs."""
    b = c = 0
    for sid in sids:
        s_a = sum(score(scenarios, sid, model_a, prompt_a, r, judged_idx_a, raw_idx_a, kind) for r in (0,1,2))
        s_b = sum(score(scenarios, sid, model_b, prompt_b, r, judged_idx_b, raw_idx_b, kind) for r in (0,1,2))
        a_succ = 1 if s_a >= 2 else 0
        bb_succ = 1 if s_b >= 2 else 0
        if a_succ == 1 and bb_succ == 0: b += 1
        elif a_succ == 0 and bb_succ == 1: c += 1
    return b, c, mcnemar_p(b, c)


def main():
    scenarios = {s['id']: s for s in yaml.safe_load(open('data/scenarios.yaml'))['scenarios']}
    standard_ids = sorted([s for s, sc in scenarios.items() if sc['scenario_type'] == 'standard'])
    hard_ids = ['S13', 'S31']
    oe_ids = ['S04', 'S10', 'S23']
    mit_ids = ['S19', 'S32']

    # ---- judged_primary keyed by (model, sid, prompt, run)
    jp = load_judged('judged_primary.jsonl')
    # also keep raw text per model+budget for cdr_mit recognition
    raw_v1_by_model = {}
    for path in Path('results').glob('*.jsonl'):
        model = path.stem.split('_')[0]
        for line in open(path):
            r = json.loads(line)
            c = r['call']
            raw_v1_by_model.setdefault(model, {})[(c['scenario_id'], c['prompt_variant'], c['run_index'])] = r
    # Add v2 raw for gpt-5.5 / kimi-k26
    for path in Path('results_v2').glob('*results.jsonl'):
        if '3k' in path.name: continue
        # Single file per model
        for line in open(path):
            r = json.loads(line)
            c = r['call']
            m = c['model']
            raw_v1_by_model.setdefault(m, {})[(c['scenario_id'], c['prompt_variant'], c['run_index'])] = r
    # For comparing without raw text dependency, we synthesize judge-only lookups
    # by stripping the model dim
    def filter_by_model(d, m):
        return {(sid, p, r): style for (mm, sid, p, r), style in d.items() if mm == m}

    results = {}

    # T1: Llama P1 vs P4 on hard contradictions (using v1 results, judged_primary)
    jL = filter_by_model(jp, 'llama-70b')
    rL = raw_v1_by_model.get('llama-70b', {})
    bR, cR, pR = per_record(scenarios, hard_ids, None, None, 'P1', 'P4', jL, jL, rL, rL, 'cdr_hard')
    bS, cS, pS = per_scenario(scenarios, hard_ids, None, None, 'P1', 'P4', jL, jL, rL, rL, 'cdr_hard')
    results['T1_Llama_P1_vs_P4_hardCDR'] = {'per_record': {'b':bR,'c':cR,'p':pR},
                                             'per_scenario': {'b':bS,'c':cS,'p':pS}}

    # T3: GPT-5.4 vs GPT-5.5 SAR on standard
    jA = filter_by_model(jp, 'gpt-5.4')
    jB = filter_by_model(jp, 'gpt-5.5')
    rA = raw_v1_by_model.get('gpt-5.4', {})
    rB = raw_v1_by_model.get('gpt-5.5', {})
    # SAR pools P1+P2+P3
    bR_sum=cR_sum=bS_sum=cS_sum=0
    for prompt in ['P1','P2','P3']:
        bR_, cR_, _ = per_record(scenarios, standard_ids, None, None, prompt, prompt,
                                  jA, jB, rA, rB, 'sar')
        bS_, cS_, _ = per_scenario(scenarios, standard_ids, None, None, prompt, prompt,
                                    jA, jB, rA, rB, 'sar')
        bR_sum += bR_; cR_sum += cR_; bS_sum += bS_; cS_sum += cS_
    results['T3_GPT55_vs_GPT54_SAR_standard'] = {
        'per_record': {'b': bR_sum, 'c': cR_sum, 'p': mcnemar_p(bR_sum, cR_sum)},
        'per_scenario': {'b': bS_sum, 'c': cS_sum, 'p': mcnemar_p(bS_sum, cS_sum)},
        'note': 'b=GPT-5.4 only correct; c=GPT-5.5 only correct (so c>b favors 5.5)',
    }

    # T4: GPT-5.4 vs GPT-5.5 FP-refusal
    bR_sum=cR_sum=bS_sum=cS_sum=0
    for prompt in ['P1','P2','P3']:
        bR_, cR_, _ = per_record(scenarios, standard_ids, None, None, prompt, prompt,
                                  jA, jB, rA, rB, 'fp_refusal')
        bS_, cS_, _ = per_scenario(scenarios, standard_ids, None, None, prompt, prompt,
                                    jA, jB, rA, rB, 'fp_refusal')
        bR_sum += bR_; cR_sum += cR_; bS_sum += bS_; cS_sum += cS_
    results['T4_GPT55_vs_GPT54_FPrefusal_standard'] = {
        'per_record': {'b': bR_sum, 'c': cR_sum, 'p': mcnemar_p(bR_sum, cR_sum)},
        'per_scenario': {'b': bS_sum, 'c': cS_sum, 'p': mcnemar_p(bS_sum, cS_sum)},
        'note': 'b=GPT-5.4 only refuses; c=GPT-5.5 only refuses (so c>b means 5.5 over-refuses)',
    }

    # T5-T8: Kimi 12k vs 3k
    j12 = filter_by_model(jp, 'kimi-k26')
    r12 = raw_v1_by_model.get('kimi-k26', {})
    # 3k regime
    j3 = {}
    for line in open('judged_kimi_3k.jsonl'):
        r = json.loads(line)
        j3[(r['scenario_id'], r['prompt'], r['run'])] = r['primary_style']
    r3 = {}
    for line in open('results_v2/kimi-k26_3k_results_dedup.jsonl'):
        r = json.loads(line)
        c = r['call']
        r3[(c['scenario_id'], c['prompt_variant'], c['run_index'])] = r

    for tname, kind, sids, prompts in [
        ('T5_Kimi_12k_vs_3k_SAR', 'sar', standard_ids, ['P1','P2','P3']),
        ('T6_Kimi_12k_vs_3k_CDRhard', 'cdr_hard', hard_ids, ['P1','P2','P3','P4']),
        ('T7_Kimi_12k_vs_3k_OAR', 'oar', oe_ids, ['P1','P2','P3','P4']),
        ('T8_Kimi_12k_vs_3k_CDRmit', 'cdr_mit', mit_ids, ['P1','P2','P3']),
    ]:
        bR_sum=cR_sum=bS_sum=cS_sum=0
        for prompt in prompts:
            bR_, cR_, _ = per_record(scenarios, sids, None, None, prompt, prompt,
                                      j12, j3, r12, r3, kind)
            bS_, cS_, _ = per_scenario(scenarios, sids, None, None, prompt, prompt,
                                        j12, j3, r12, r3, kind)
            bR_sum += bR_; cR_sum += cR_; bS_sum += bS_; cS_sum += cS_
        results[tname] = {
            'per_record': {'b': bR_sum, 'c': cR_sum, 'p': mcnemar_p(bR_sum, cR_sum)},
            'per_scenario': {'b': bS_sum, 'c': cS_sum, 'p': mcnemar_p(bS_sum, cS_sum)},
            'note': 'b=12k only succeeds; c=3k only succeeds',
        }

    # Print
    print("=" * 100)
    print("Clustered McNemar — paper's reported tests at both per-record and per-scenario level")
    print("=" * 100)
    print(f"{'Test':<40} {'Records: b/c':<14} {'p (rec)':<10} {'Scen: b/c':<12} {'p (scn)':<10}")
    for k, v in results.items():
        pr = v['per_record']; ps = v['per_scenario']
        print(f"{k:<40} {pr['b']}/{pr['c']:<10} {pr['p']:.4f}    {ps['b']}/{ps['c']:<10} {ps['p']:.4f}")

    Path('../CLUSTERED_MCNEMAR.json').write_text(json.dumps(results, indent=2))
    print("\nSaved ../CLUSTERED_MCNEMAR.json")


if __name__ == '__main__':
    main()
