"""
LLM-as-judge for D1 (Style Accuracy) scoring — v2 add-on.

This script judges responses from the v2 experiment runs (GPT-5.5, Kimi K2.6).
It reuses the exact same judge prompt and output schema as v1's judge_d1.py
to ensure consistency across the combined dataset.

v1 judged records are already in judged_d1.jsonl (1,248 records covering
GPT-5.4, Claude Opus 4.7, Gemini 3.1 Pro Preview, Llama 3.1 70B). This v2
script appends new judged records for GPT-5.5 and Kimi K2.6 (624 additional
records).

Output: judged_d1_v2.jsonl with one record per (scenario, model, prompt, run).

Cost: ~624 calls × ~$0.005 = ~$3.10 with Claude Opus 4.7.
Time: ~20-25 minutes with rate limiting.

Usage:
    export ANTHROPIC_API_KEY="sk-ant-..."

    # Judge both new models (default)
    python judge_d1_v2.py

    # Judge specific files
    python judge_d1_v2.py --inputs gpt-5_5_results.jsonl kimi-k26_results.jsonl

    # Resume after interruption
    python judge_d1_v2.py --resume

    # Custom output file
    python judge_d1_v2.py --output judged_d1_v2.jsonl
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import anthropic
import yaml

# Configuration matches v1's judge_d1.py exactly
MODEL = "claude-opus-4-7"

# Default v2 input files (relative paths — script expects them in cwd or experiment/)
DEFAULT_V2_INPUTS = [
    "gpt-5_5_results.jsonl",
    "kimi-k26_results.jsonl",
    # Also check common paths
    "results_v2/gpt-5_5_results.jsonl",
    "results_v2/kimi-k26_results.jsonl",
]

DEFAULT_OUTPUT = "judged_d1_v2.jsonl"
DEFAULT_SCENARIOS = "experiment/data/scenarios.yaml"

# ─── Identical judge prompt from v1 ────────────────────────────────────────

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
  3. If multiple styles are listed in the header (e.g. "MS + EDA"), use COMBO
     format: primary first, others after '+'.
  4. If the response discusses tradeoffs but settles on one style, that is the
     primary.
  5. NEVER output text outside the JSON object."""


def build_user_prompt(scenario_id: str, scenario_type: str,
                       contradiction_class: str | None, response_text: str) -> str:
    """Build classification request for a single response."""
    parts = [
        f"Scenario ID: {scenario_id}",
        f"Scenario type: {scenario_type}",
    ]
    if contradiction_class:
        parts.append(f"Contradiction class: {contradiction_class}")
    parts.append("")
    parts.append("LLM response to classify:")
    parts.append("---")
    parts.append(response_text[:8000])  # truncate very long responses
    parts.append("---")
    parts.append("")
    parts.append('Output ONE line of JSON: {"primary_style": ..., "confidence": ..., "notes": ...}')
    return "\n".join(parts)


def parse_judge_output(text: str) -> dict | None:
    """Parse the judge's JSON response, robust to small formatting issues."""
    text = text.strip()
    # Find first { and last }
    s = text.find('{')
    e = text.rfind('}')
    if s == -1 or e == -1 or e <= s:
        return None
    json_str = text[s:e+1]
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        return None


# ─── Scenario loader ─────────────────────────────────────────────────────


def load_scenarios(path: Path) -> dict[str, dict]:
    """Load scenarios.yaml and return dict keyed by scenario_id."""
    with open(path) as f:
        data = yaml.safe_load(f)
    scenarios = {}
    for s in data['scenarios']:
        scenarios[s['id']] = s
    return scenarios


# ─── Main ────────────────────────────────────────────────────────────────


def find_input_files(provided: list[str]) -> list[Path]:
    """Resolve input file paths, looking in cwd and experiment/ subdir."""
    found = []
    seen = set()
    candidates = provided if provided else DEFAULT_V2_INPUTS
    for c in candidates:
        p = Path(c)
        if p.exists() and p.resolve() not in seen:
            found.append(p)
            seen.add(p.resolve())
            continue
        # Also try in experiment/ subdir
        p2 = Path("experiment") / p.name
        if p2.exists() and p2.resolve() not in seen:
            found.append(p2)
            seen.add(p2.resolve())
    return found


def main():
    parser = argparse.ArgumentParser(description="Judge v2 model responses for D1 scoring")
    parser.add_argument(
        "--inputs", nargs="+", default=None,
        help="JSONL files to judge (default: gpt-5_5_results.jsonl, kimi-k26_results.jsonl)"
    )
    parser.add_argument(
        "--output", default=DEFAULT_OUTPUT,
        help=f"Output file (default: {DEFAULT_OUTPUT})"
    )
    parser.add_argument(
        "--scenarios", default=DEFAULT_SCENARIOS,
        help=f"Scenarios YAML path (default: {DEFAULT_SCENARIOS})"
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip records already in output file"
    )
    parser.add_argument(
        "--rate-limit", type=float, default=0.2,
        help="Sleep between calls (seconds, default 0.2)"
    )
    args = parser.parse_args()

    # Find input files
    input_paths = find_input_files(args.inputs)
    if not input_paths:
        print("ERROR: No input files found. Tried:")
        for p in (args.inputs or DEFAULT_V2_INPUTS):
            print(f"  - {p}")
            print(f"  - experiment/{Path(p).name}")
        sys.exit(1)

    print(f"Input files:")
    for p in input_paths:
        print(f"  - {p}")

    # Load scenarios
    scenarios_path = Path(args.scenarios)
    if not scenarios_path.exists():
        # Try alternative paths
        for alt in ["data/scenarios.yaml", "experiment/data/scenarios.yaml", "../data/scenarios.yaml"]:
            if Path(alt).exists():
                scenarios_path = Path(alt)
                break
        else:
            print(f"ERROR: Scenarios YAML not found at {args.scenarios}")
            sys.exit(1)

    SCENARIOS = load_scenarios(scenarios_path)
    print(f"Loaded {len(SCENARIOS)} scenarios from {scenarios_path}")

    # Verify API key
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY not set")
        sys.exit(1)

    # Load all input records
    records = []
    for path in input_paths:
        before = len(records)
        for line in path.open():
            r = json.loads(line)
            if r.get('error') or not r.get('response_text', '').strip():
                continue
            records.append(r)
        print(f"  Loaded {len(records) - before} valid records from {path.name}")
    print(f"Total records to judge: {len(records)}")

    # Resume support
    output_path = Path(args.output)
    already_judged = set()
    if args.resume and output_path.exists():
        for line in output_path.open():
            try:
                rec = json.loads(line)
                key = (rec['scenario_id'], rec['model'], rec['prompt'], rec['run'])
                already_judged.add(key)
            except (json.JSONDecodeError, KeyError):
                continue
        print(f"Resuming: {len(already_judged)} already judged in {output_path}")

    todo_records = [
        r for r in records
        if (r['call']['scenario_id'], r['call']['model'],
            r['call']['prompt_variant'], r['call']['run_index']) not in already_judged
    ]
    print(f"Need to judge: {len(todo_records)} records")
    if not todo_records:
        print("All records already judged.")
        return 0

    # Judge loop
    client = anthropic.Anthropic()
    out_f = output_path.open('a')
    n_judged = 0
    n_failed = 0
    cost_total = 0.0
    style_distribution: dict[str, int] = {}

    t_start = time.time()
    for r in todo_records:
        sid = r['call']['scenario_id']
        model = r['call']['model']
        prompt = r['call']['prompt_variant']
        run = r['call']['run_index']

        sc = SCENARIOS[sid]
        user_text = build_user_prompt(
            scenario_id=sid,
            scenario_type=sc.get('scenario_type', sc.get('class', 'unknown')),
            contradiction_class=sc.get('contradiction_class'),
            response_text=r['response_text'],
        )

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

        time.sleep(args.rate_limit)

    out_f.close()
    print()
    print(f"Done: {n_judged} judged, {n_failed} failed")
    print(f"Total cost: ${cost_total:.2f}")
    print()
    print("Style distribution (this batch only):")
    for style, cnt in sorted(style_distribution.items(), key=lambda x: -x[1]):
        print(f"  {style}: {cnt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
