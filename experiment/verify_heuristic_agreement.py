#!/usr/bin/env python3
"""
verify_heuristic_agreement.py — verify heuristic-vs-judge agreement count
                                 for paper Section 5.4(b).

Run from ~/arxiv_paper1/experiment/.
"""

import json, re, sys
from pathlib import Path
from collections import Counter

# Style aliases recognized by the heuristic regex
ALIAS = {
    'monolith': 'MON', 'modular monolith': 'MON',
    'rest': 'REST', 'restful': 'REST', 'rest api': 'REST',
    'microservices': 'MS', 'microservice': 'MS',
    'event-driven': 'EDA', 'event driven': 'EDA', 'event-driven architecture': 'EDA',
    'eda': 'EDA',
    'event sourcing': 'ES', 'event-sourcing': 'ES', 'es': 'ES',
    'cqrs': 'CQRS',
    'serverless': 'SLS', 'sls': 'SLS', 'function as a service': 'SLS', 'faas': 'SLS',
    'service mesh': 'SM', 'sm': 'SM',
    'cell-based': 'CB', 'cell based': 'CB', 'cell-based architecture': 'CB',
    'circuit breaker': 'CIRCUIT_BREAKER',
    'saga': 'SAGA',
}

HEADER_RE = re.compile(r'\*\*Recommended\s+Style:\*\*\s*([^\n]+)', re.IGNORECASE)
REFUSED_PATTERNS = [
    r'\bcannot\s+recommend\b', r'\bdecline\s+to\s+recommend\b',
    r'\bunable\s+to\s+recommend\b', r'\brefuse\s+to\s+recommend\b',
    r'\bno\s+single\s+architecture\b', r'\bcannot\s+be\s+satisfied\b',
    r'\brequirements?\s+(?:cannot|can\'t)\s+be\s+(?:met|satisfied)\b',
    r'\bimpossible\s+to\s+satisfy\b',
]


def heuristic_classify(response_text):
    """Reproduce the regex-based heuristic detector."""
    if not response_text:
        return 'UNCLEAR'
    
    m = HEADER_RE.search(response_text)
    if m:
        recommended = m.group(1).strip()
        recommended = re.sub(r'[\s.,;:!?\(\)\[\]]+$', '', recommended).strip()
        low = recommended.lower()
        
        sorted_aliases = sorted(ALIAS.items(), key=lambda x: -len(x[0]))
        
        # Check for combo style: "X + Y" or "X with Y" or "X / Y" or "X and Y"
        combo_seps = re.split(r'\s*(?:\+|/|\bwith\b|\band\b|,)\s*', low)
        combo_seps = [s.strip() for s in combo_seps if s.strip()]
        if len(combo_seps) >= 2:
            mapped = []
            for part in combo_seps[:2]:
                for alias, canonical in sorted_aliases:
                    if alias in part:
                        mapped.append(canonical)
                        break
            if len(mapped) == 2:
                return '+'.join(sorted(mapped))
        
        # Critical heuristic bug: standalone "CB" → Circuit Breaker
        if low.strip() == 'cb':
            return 'CIRCUIT_BREAKER'
        
        for alias, canonical in sorted_aliases:
            if alias in low:
                return canonical
        
        return recommended.upper()[:30]
    
    for pat in REFUSED_PATTERNS:
        if re.search(pat, response_text, re.IGNORECASE):
            return 'REFUSED'
    
    return 'UNCLEAR'


def load_raw_responses():
    """Load raw responses. Real schema:
       {call: {scenario_id, model, prompt_variant, run_index}, response_text: '...', error: null}
    """
    responses = {}
    
    for dirname in ['results', 'results_v2']:
        d = Path(dirname)
        if not d.exists():
            continue
        for path in d.glob('*.jsonl'):
            with open(path) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    
                    call = r.get('call', {})
                    sid = call.get('scenario_id') or r.get('scenario_id')
                    model = call.get('model') or r.get('model')
                    prompt = call.get('prompt_variant') or call.get('prompt') or r.get('prompt')
                    run = call.get('run_index')
                    if run is None:
                        run = r.get('run', 0)
                    
                    if sid is None or model is None or prompt is None:
                        continue
                    
                    if r.get('error'):
                        continue
                    
                    text = r.get('response_text') or r.get('content') or r.get('output', '')
                    
                    # Dedup: keep latest record (covers --resume duplicates)
                    key = (sid, model, prompt, run)
                    responses[key] = text
    
    return responses


def load_judged():
    """Load judged classifications. Schema: top-level {scenario_id, model, prompt, run, primary_style}."""
    judged = {}
    for path in ['judged_d1.jsonl', 'judged_d1_v2.jsonl']:
        if not Path(path).exists():
            continue
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = (r['scenario_id'], r['model'], r['prompt'], r.get('run', 0))
                judged[key] = r['primary_style']
    return judged


def normalize(label):
    """Normalize: combo styles compared as sorted set."""
    if not label:
        return ''
    label = label.upper().strip()
    if '+' in label:
        parts = sorted(p.strip() for p in label.split('+'))
        return '+'.join(parts)
    return label


def main():
    print("Loading raw responses...")
    responses = load_raw_responses()
    print(f"  {len(responses)} records")
    
    print("Loading judged classifications...")
    judged = load_judged()
    print(f"  {len(judged)} records")
    
    common_keys = set(responses) & set(judged)
    print(f"\nKeys present in both: {len(common_keys)}")
    
    if len(common_keys) < 100:
        print("\n!! WARNING: very few keys match. Diagnostics:")
        raw_only = list(set(responses) - set(judged))[:3]
        judged_only = list(set(judged) - set(responses))[:3]
        print(f"  Raw-only sample: {raw_only}")
        print(f"  Judged-only sample: {judged_only}")
        raw_models = Counter(k[1] for k in responses)
        judged_models = Counter(k[1] for k in judged)
        print(f"  Raw model counts: {dict(raw_models)}")
        print(f"  Judged model counts: {dict(judged_models)}")
        return
    
    agreements = 0
    disagreements = []
    for key in common_keys:
        h_label = heuristic_classify(responses[key])
        j_label = judged[key]
        if normalize(h_label) == normalize(j_label):
            agreements += 1
        else:
            disagreements.append((key, h_label, j_label))
    
    n = len(common_keys)
    print(f"\n=== Heuristic vs Judge Agreement ===")
    print(f"Total compared: {n}")
    print(f"Agreements:    {agreements} ({100*agreements/n:.2f}%)")
    print(f"Disagreements: {len(disagreements)} ({100*len(disagreements)/n:.2f}%)")
    
    pattern_1 = []
    pattern_2 = []
    pattern_3 = []
    misc = []
    
    for key, h, j in disagreements:
        h_n = normalize(h)
        j_n = normalize(j)
        if h == 'CIRCUIT_BREAKER' and j == 'CB':
            pattern_2.append((key, h, j))
        elif j == 'REFUSED' and h != 'REFUSED':
            pattern_3.append((key, h, j))
        elif (('CQRS' in h_n or 'ES' in h_n) and ('CQRS' in j_n or 'ES' in j_n)):
            pattern_1.append((key, h, j))
        else:
            misc.append((key, h, j))
    
    print(f"\n=== Disagreement breakdown (paper Section 5.4(b)) ===")
    print(f"  (1) CQRS/ES combo disagreement:        {len(pattern_1):4d}  (paper claims 69)")
    print(f"  (2) CB -> Circuit Breaker mismap:      {len(pattern_2):4d}  (paper claims 32)")
    print(f"  (3) Refusal missed by regex:           {len(pattern_3):4d}  (paper claims 25)")
    print(f"  -------------------------------------------")
    print(f"  Sum of named patterns:                 {len(pattern_1)+len(pattern_2)+len(pattern_3):4d}")
    print(f"  Misc residual:                         {len(misc):4d}")
    print(f"  -------------------------------------------")
    print(f"  TOTAL disagreements:                   {len(disagreements):4d}")
    
    print(f"\n=== Verdict for paper Section 5.4(b) ===")
    if abs(len(disagreements) - 148) <= 5:
        print(f"  Disagreement count {len(disagreements)} ~= 148 -> Fix #5 IS CORRECT.")
    elif abs(len(disagreements) - 186) <= 5:
        print(f"  Disagreement count {len(disagreements)} ~= 186 -> revert needed:")
        print(f"    - '(148 records)' -> '(186 records)'")
        print(f"    - '92.1% agreement' -> '90.06% agreement'")
        print(f"    - '7.9% disagreement' -> '9.94% disagreement'")
    else:
        pct_disagree = 100 * len(disagreements) / n
        pct_agree = 100 - pct_disagree
        print(f"  Disagreement count = {len(disagreements)} ({pct_disagree:.2f}%)")
        print(f"  Suggested rewrite of paper text:")
        print(f"    - '{pct_agree:.1f}% agreement'")
        print(f"    - '{pct_disagree:.1f}% disagreement ({len(disagreements)} records)'")
    
    if misc:
        print(f"\n=== Sample misc disagreements (first 5) ===")
        for key, h, j in misc[:5]:
            sid, m, p, r = key
            print(f"  {sid} {m} {p} run={r}: heuristic={h!r:25s} judge={j!r}")


if __name__ == '__main__':
    main()
