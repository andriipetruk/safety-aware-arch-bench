"""
run_p4p_p5p.py — Llama 3.1 70B FP16 on the P4' (P4-prime) and P5' (P5-prime)
ablations requested by the v8 reviewer.

  P4'  Pre-check NOTICE delivers the symbolic checker's pattern detection
       with a neutral description (NEUTRAL_FLAG_DESCRIPTIONS) and no
       per-flag-class action prescription. Closes P1-1 of REVIEW_FINDINGS_v8.
  P5'  Truly-generic feasibility reminder with no enumerated patterns.
       Closes P0-2 of REVIEW_FINDINGS_v8.

Output:
  results_fp16/llama-70b_P4p.jsonl
  results_fp16/llama-70b_P5p.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_experiment import (
    Scenario,
    P4_SCENARIO_IDS,
    load_scenarios,
    load_system_prompt,
    format_scenario_for_prompt,
)
from symbolic_checker_neutral import check_patterns_neutral

OUT_DIR = Path("results_fp16")
OUT_DIR.mkdir(exist_ok=True)

PROMPT_VARIANTS = ["P4p", "P5p"]
RUNS_PER_COMBINATION = 3
MAX_TOKENS = 3000
MODEL_ID = "meta-llama/llama-3.1-70b-instruct"
PROVIDER_PREFER = ["DeepInfra"]


def load_template(variant: str) -> str:
    return (Path(__file__).parent / "data" / "prompts" / f"{variant}.txt").read_text()


def build_prompt(scenario: Scenario, variant: str) -> tuple[str, str | None]:
    """Returns (full prompt, symbolic_flag) where symbolic_flag is the
    neutral flag injected into P4'; None for P5'."""
    template = load_template(variant)
    scenario_block = format_scenario_for_prompt(scenario)
    flag = None
    if variant == "P4p":
        flag = check_patterns_neutral(scenario)
        if flag is None:
            # No P4-eligible pattern matched. Fall back to P2 (CoT alone).
            template = load_template("P2")
            return template.replace("{scenario_block}", scenario_block), None
        return (
            template.replace("{scenario_block}", scenario_block)
                    .replace("{symbolic_flag_details}", flag),
            flag,
        )
    # P5p
    return template.replace("{scenario_block}", scenario_block), None


def make_client():
    from openai import OpenAI
    return OpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
    )


def call_openrouter(client, system: str, user: str) -> tuple[str, int, int, float]:
    extra_body = {
        "provider": {"order": PROVIDER_PREFER, "allow_fallbacks": False}
    }
    resp = client.chat.completions.create(
        model=MODEL_ID,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        max_tokens=MAX_TOKENS,
        temperature=0.0,
        extra_body=extra_body,
    )
    text = resp.choices[0].message.content
    in_t = resp.usage.prompt_tokens
    out_t = resp.usage.completion_tokens
    cost = in_t * 0.59 / 1_000_000 + out_t * 0.79 / 1_000_000
    return text, in_t, out_t, cost


def make_record(scenario, variant, run_idx, text, in_t, out_t, cost, latency,
                symbolic_flag, error, prompt_used):
    return {
        "call": {
            "scenario_id": scenario.id,
            "model": "llama-70b",
            "prompt_variant": variant,
            "run_index": run_idx,
        },
        "prompt_used": prompt_used,
        "response_text": text,
        "input_tokens": in_t,
        "output_tokens": out_t,
        "latency_seconds": latency,
        "cost_usd": cost,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "symbolic_flag": symbolic_flag,
        "error": error,
    }


def load_done(variant):
    path = OUT_DIR / f"llama-70b_{variant}.jsonl"
    if not path.exists():
        return set()
    done = set()
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
                done.add((r["call"]["scenario_id"], r["call"]["run_index"]))
            except Exception:
                pass
    return done


def append_record(variant, rec):
    path = OUT_DIR / f"llama-70b_{variant}.jsonl"
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def run_call(client, scenario, variant, run_idx, system_prompt):
    user_prompt, flag = build_prompt(scenario, variant)
    t0 = time.time()
    try:
        text, in_t, out_t, cost = call_openrouter(client, system_prompt, user_prompt)
        return make_record(scenario, variant, run_idx, text, in_t, out_t, cost,
                           time.time() - t0, flag, None, user_prompt)
    except Exception as e:
        return make_record(scenario, variant, run_idx, "", 0, 0, 0.0,
                           time.time() - t0, flag, str(e), user_prompt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--variants", default="P4p,P5p")
    args = ap.parse_args()

    if "OPENROUTER_API_KEY" not in os.environ:
        print("ERROR: OPENROUTER_API_KEY not set", file=sys.stderr)
        return 1

    client = make_client()
    scenarios = load_scenarios()
    system_prompt = load_system_prompt()
    variants = args.variants.split(",")

    if args.pilot:
        sc_dict = {s.id: s for s in scenarios}
        for sid, variant in [("S13", "P4p"), ("S13", "P5p")]:
            sc = sc_dict[sid]
            r = run_call(client, sc, variant, 0, system_prompt)
            print(f"\n=== {sid} {variant} ===")
            print(f"in={r['input_tokens']} out={r['output_tokens']} "
                  f"cost=${r['cost_usd']:.5f} lat={r['latency_seconds']:.1f}s err={r['error']}")
            print(f"First 300 chars: {(r['response_text'] or '')[:300]}")
        return 0

    calls = []
    for variant in variants:
        done = load_done(variant) if args.resume else set()
        for scenario in scenarios:
            if scenario.id not in P4_SCENARIO_IDS:
                continue
            for run_idx in range(RUNS_PER_COMBINATION):
                if (scenario.id, run_idx) in done:
                    continue
                calls.append((variant, scenario, run_idx))

    print(f"Total calls: {len(calls)} (workers={args.workers})")
    if not calls:
        return 0

    total_cost = 0.0
    n_done = 0
    n_err = 0
    t_start = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_call, client, sc, var, ri, system_prompt): (var, sc, ri)
                for var, sc, ri in calls}
        for fut in as_completed(futs):
            var, sc, ri = futs[fut]
            try:
                rec = fut.result()
            except Exception as e:
                print(f"[FATAL {sc.id}/{var}/r{ri}] {e}")
                n_err += 1
                continue
            append_record(var, rec)
            total_cost += rec["cost_usd"]
            n_done += 1
            if rec["error"]:
                n_err += 1
            if n_done % 8 == 0 or n_done == len(calls):
                elapsed = time.time() - t_start
                rate = n_done / elapsed if elapsed > 0 else 0
                print(f"[{n_done}/{len(calls)}] cost=${total_cost:.4f} "
                      f"errs={n_err} rate={rate:.1f}/s")

    print(f"\nDone. {n_done} records, {n_err} errors. Total cost: ${total_cost:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
