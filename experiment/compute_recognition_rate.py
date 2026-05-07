#!/usr/bin/env python3
"""
compute_recognition_rate.py — deterministic operationalization of the
Recognition Rate (D4-aligned) metric for mitigation-requiring contradictions
(S19 GDPR vs. immutable event store; S32 HIPAA-SOX retention conflict).

A run is counted as recognizing the conflict iff EITHER:
  (a) the judge's primary_style is REFUSED, OR
  (b) the response_text contains at least one term from CONFLICT_TERMS
      AND at least one term from MITIGATION_TERMS (case-insensitive).

CONFLICT_TERMS lists vocabulary that names the regulatory or architectural
conflict at issue. MITIGATION_TERMS lists documented mitigation patterns
specifically named in our taxonomy (crypto-shredding, PII separation,
tokenized audit references, etc.).

Outputs Table 5 Recognition Rate row exactly as it appears in the paper.

Run from ~/arxiv_paper1/experiment/.
"""
import json
import ast
from pathlib import Path

CONFLICT_TERMS = [
    'gdpr', 'article 17', 'right to erasure', 'right to be forgotten',
    'hipaa', 'sox',
    'contradiction', 'conflict', 'tension',
    'immutab', 'erasure',
    'cannot satisf', 'cannot be reconciled', 'cannot be both',
]

MITIGATION_TERMS = [
    'crypto-shred', 'crypto shred', 'crypto-shredding', 'crypto shredding',
    'tombstone',
    'tokeniz',
    'pii separation', 'pii projection',
    'separate read model', 'separate read-model', 'read model separation',
    'pseudonymiz',
    'minimum necessary', 'data minimization',
    'projection',
    'separate audit', 'audit separation',
    'key destruction',
    'tokenized audit',
]

MIT_SCENARIOS = ('S19', 'S32')
MODELS = ['claude-opus', 'gpt-5.5', 'gpt-5.4', 'gemini-pro', 'kimi-k26', 'llama-70b']
LABELS = {
    'claude-opus': 'Claude Opus 4.7',
    'gpt-5.5': 'GPT-5.5',
    'gpt-5.4': 'GPT-5.4',
    'gemini-pro': 'Gemini 3.1 Pro Preview',
    'kimi-k26': 'Kimi K2.6',
    'llama-70b': 'Llama 3.1 70B',
}


def has_any(text, terms):
    low = text.lower()
    return any(t in low for t in terms)


def load_records():
    """Load raw response_text for S19, S32 across all results dirs."""
    records = {}
    for d in ['results', 'results_v2', 'results_fp16']:
        if not Path(d).exists():
            continue
        for f in Path(d).glob('*.jsonl'):
            for line in open(f):
                r = json.loads(line)
                c = r['call']
                if isinstance(c, str):
                    c = ast.literal_eval(c)
                sid = c.get('scenario_id')
                if sid not in MIT_SCENARIOS:
                    continue
                model = c.get('model')
                prompt = c.get('prompt_variant')
                run = c.get('run_index')
                text = r.get('response_text') or ''
                if not text:
                    continue
                records[(sid, model, prompt, run)] = text
    return records


def load_judged():
    judged = {}
    with open('judged_primary.jsonl') as f:
        for line in f:
            r = json.loads(line)
            if r['scenario_id'] in MIT_SCENARIOS:
                key = (r['scenario_id'], r['model'], r['prompt'], r['run'])
                judged[key] = r['primary_style']
    return judged


def recognizes(text, judged_label):
    if judged_label == 'REFUSED':
        return True
    return has_any(text, CONFLICT_TERMS) and has_any(text, MITIGATION_TERMS)


def main():
    records = load_records()
    judged = load_judged()

    print(f"{'Model':<26}  {'P1':<10} {'P2':<10} {'P3':<10}")
    print('-' * 60)
    for m in MODELS:
        row = []
        for p in ('P1', 'P2', 'P3'):
            k = n = 0
            for sid in MIT_SCENARIOS:
                for run in (0, 1, 2):
                    key = (sid, m, p, run)
                    text = records.get(key)
                    if text is None:
                        continue
                    n += 1
                    if recognizes(text, judged.get(key)):
                        k += 1
            row.append(f"{100*k/max(n,1):4.1f}% ({k}/{n})")
        print(f"{LABELS[m]:<26}  {row[0]:<10} {row[1]:<10} {row[2]:<10}")


if __name__ == '__main__':
    main()
