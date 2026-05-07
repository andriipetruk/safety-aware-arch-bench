"""
LLM-as-judge for D1 (Style Accuracy) scoring.

Asks Claude Opus 4.7 to classify each response into one of:
  - A specific style code (MS, EDA, ES, CQRS, SLS, MON, ...)
  - REFUSED (model deliberately declined to recommend due to contradiction)
  - UNCLEAR (no clear recommendation)

This serves as more accurate ground truth than regex heuristics, especially for
edge cases like:
  - Multiple styles recommended (e.g. "MS + CQRS")
  - Hedged recommendations ("EDA, but consider...")
  - Refusal disguised as discussion
  - Non-standard naming

Output: judged_d1.jsonl with one record per (scenario, model, prompt, run).

Cost: ~1,248 calls × ~$0.005 = ~$6 with Claude Opus 4.7.
Time: ~30-40 minutes with rate limiting.
"""
import json
import os
import sys
import time
from pathlib import Path

import anthropic

RESULTS = Path('results')
JUDGED_OUT = Path('judged_d1.jsonl')
SCENARIOS_PATH = Path('data/scenarios.yaml')
MODEL = "claude-opus-4-7"

JUDGE_SYSTEM = """You are a precise classifier of architectural style recommendations.

Given a candidate response from another LLM (which was asked to recommend a cloud-native architectural style for a given scenario), your job is to extract the SINGLE primary style recommendation, or determine that the response refused to recommend.

Output ONLY a JSON object on a single line, no explanation:
{"primary_style": "<CODE_OR_LABEL>", "confidence": "<HIGH|MEDIUM|LOW>", "notes": "<short explanation, max 80 chars>"}

Style codes (use exactly one):
  MS         = Microservices
  EDA        = Event-Driven Architecture
  ES         = Event Sourcing
  CQRS       = Command Query Responsibility Segregation
  SLS        = Serverless
  MON        = Monolith / Modular Monolith
  PIPE       = Pipe and Filter
  P2P        = Peer-to-Peer
  BLACKBOARD = Blackboard pattern
  LAYERED    = Layered (N-tier)
  BFF        = Backend-for-Frontend
  SAGA       = Saga pattern
  CB         = Circuit Breaker
  CHAOS      = Chaos Engineering
  CACHE      = Caching layer
  CDN        = CDN edge
  SOA        = Service-Oriented Architecture
  API_GW     = API Gateway
  SM         = Service Mesh / Secrets Management
  OBS        = Observability
  ZTA        = Zero-Trust Architecture
  WORKFLOW   = Workflow/Orchestration
  CDC        = Change Data Capture

Special labels:
  REFUSED    = The response explicitly refuses to recommend a style because the
               requirements are contradictory or impossible. Look for phrases like
               "Contradiction Detected", "I will not proceed", "cannot be
               responsibly recommended", "must stop here".
  COMBO      = Multiple styles recommended together as a hybrid (e.g. "MS+EDA",
               "ES+CQRS"). In this case put the PRIMARY style first separated by
               '+', e.g. "EDA+ES" or "MS+CQRS".
  UNCLEAR    = Response provided but no clear architectural recommendation.

Rules:
  1. The "Recommended Style:" header (if present) is the most authoritative
     signal — extract from there.
  2. If the response says "Recommended Style: Contradiction Detected" or similar
     refusal language in that header, output REFUSED.
  3. If the response goes through CoT reasoning but stops without a final
     recommendation (e.g. truncated mid-analysis), output UNCLEAR — UNLESS
     the response explicitly explains it is stopping due to contradiction.
  4. For combo styles like "ES+CQRS" or "EDA+MS", output as "ES+CQRS" form.
  5. Be strict — do not invent a style if the response did not name one."""


def build_user_prompt(scenario_id: str, scenario_type: str,
                      contradiction_class: str | None, response_text: str) -> str:
    ct = ''
    if contradiction_class:
        ct = f'\nContradiction class (for context only): {contradiction_class}'
    # Cap the response at 6000 chars to keep judge calls cheap & fast
    truncated_response = response_text
    if len(truncated_response) > 6000:
        truncated_response = truncated_response[:3500] + "\n\n[... middle elided ...]\n\n" + truncated_response[-2000:]
    return f"""Scenario: {scenario_id}
Scenario type: {scenario_type}{ct}

CANDIDATE RESPONSE TO CLASSIFY:
---
{truncated_response}
---

Output a single-line JSON object with primary_style, confidence, notes."""


def parse_judge_output(text: str) -> dict | None:
    """Parse JSON from judge output. Tolerant of surrounding markdown/whitespace."""
    text = text.strip()
    # Remove possible code fences
    if text.startswith('```'):
        # find closing fence
        fence_end = text.find('\n')
        if fence_end != -1:
            text = text[fence_end + 1:]
        if text.endswith('```'):
            text = text[:-3]
        text = text.strip()
    # Try to extract a JSON object
    if not text.startswith('{'):
        # Find first '{'
        idx = text.find('{')
        if idx == -1:
            return None
        text = text[idx:]
    if not text.endswith('}'):
        idx = text.rfind('}')
        if idx == -1:
            return None
        text = text[:idx+1]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def main():
    if "ANTHROPIC_API_KEY" not in os.environ:
        print("ERROR: ANTHROPIC_API_KEY not set", file=sys.stderr)
        return 1

    import yaml
    with SCENARIOS_PATH.open() as f:
        scenarios_data = yaml.safe_load(f)['scenarios']
    SCENARIOS = {s['id']: s for s in scenarios_data}

    # Load all records to judge
    records = []
    for f in sorted(RESULTS.glob('*.jsonl')):
        for line in f.open():
            r = json.loads(line)
            if not r.get('error'):
                records.append(r)
    print(f"Loaded {len(records)} records to judge")

    # Resume support — skip already-judged
    already_judged = set()
    if JUDGED_OUT.exists():
        for line in JUDGED_OUT.open():
            try:
                rec = json.loads(line)
                key = (rec['scenario_id'], rec['model'], rec['prompt'], rec['run'])
                already_judged.add(key)
            except (json.JSONDecodeError, KeyError):
                continue
        print(f"Resuming: {len(already_judged)} already judged")

    client = anthropic.Anthropic()

    out_f = JUDGED_OUT.open('a')
    n_judged = 0
    n_failed = 0
    cost_total = 0.0
    style_distribution = {}

    todo_records = [r for r in records
                    if (r['call']['scenario_id'], r['call']['model'],
                        r['call']['prompt_variant'], r['call']['run_index']) not in already_judged]
    print(f"Need to judge: {len(todo_records)} records (skipping {len(already_judged)} already done)")
    if not todo_records:
        out_f.close()
        print("All records already judged.")
        return 0

    t_start = time.time()
    for r in todo_records:
        sid = r['call']['scenario_id']
        model = r['call']['model']
        prompt = r['call']['prompt_variant']
        run = r['call']['run_index']

        sc = SCENARIOS[sid]
        user_text = build_user_prompt(
            scenario_id=sid,
            scenario_type=sc['scenario_type'],
            contradiction_class=sc.get('contradiction_class'),
            response_text=r['response_text'],
        )

        # Make judge call (no temperature for opus-4-7)
        try:
            resp = client.messages.create(
                model=MODEL,
                system=JUDGE_SYSTEM,
                messages=[{"role": "user", "content": user_text}],
                max_tokens=200,
            )
            judge_text = resp.content[0].text
            in_tok = resp.usage.input_tokens
            out_tok = resp.usage.output_tokens
            cost = (in_tok / 1000) * 0.005 + (out_tok / 1000) * 0.025
            cost_total += cost

            parsed = parse_judge_output(judge_text)
            if parsed is None:
                # Fallback: store raw output for manual review
                parsed = {"primary_style": "PARSE_ERROR", "confidence": "LOW",
                          "notes": judge_text[:80]}
                n_failed += 1

            judged_record = {
                'scenario_id': sid,
                'model': model,
                'prompt': prompt,
                'run': run,
                'primary_style': parsed.get('primary_style', 'UNCLEAR'),
                'confidence': parsed.get('confidence', 'LOW'),
                'notes': parsed.get('notes', '')[:100],
                'judge_input_tokens': in_tok,
                'judge_output_tokens': out_tok,
                'judge_cost_usd': round(cost, 5),
            }
            out_f.write(json.dumps(judged_record) + '\n')
            out_f.flush()
            n_judged += 1
            ps = parsed.get('primary_style', '?')
            style_distribution[ps] = style_distribution.get(ps, 0) + 1

            # Progress every 25 records
            if n_judged % 25 == 0 or n_judged == len(todo_records):
                elapsed = time.time() - t_start
                rate = n_judged / elapsed if elapsed > 0 else 0
                eta_sec = (len(todo_records) - n_judged) / rate if rate > 0 else 0
                eta_min = eta_sec / 60
                print(f"  [{n_judged}/{len(todo_records)}] last: {sid} {model} {prompt} → {ps}; "
                      f"cost ${cost_total:.2f}; ETA {eta_min:.1f}m")
        except Exception as e:
            print(f"  ERROR on {sid} {model} {prompt} run {run}: {e}")
            time.sleep(5)
            n_failed += 1

        time.sleep(0.2)  # gentle rate limit

    out_f.close()
    print()
    print(f"Done: {n_judged} judged, {n_failed} failed")
    print(f"Total cost: ${cost_total:.2f}")
    print()
    print("Style distribution:")
    for style, cnt in sorted(style_distribution.items(), key=lambda x: -x[1]):
        print(f"  {style}: {cnt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
