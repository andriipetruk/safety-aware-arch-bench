"""
run_fp16_p5.py — FP16 Llama 3.1 70B re-run + P5 ablation
==========================================================

Two purposes:
  1. Re-run Llama 3.1 70B on FP16 (via OpenRouter / DeepInfra) to address
     the v1 quantization confound (v1 used Q4_K_M via local Ollama).
  2. Add P5 ablation (generic-feasibility-warning prompt without symbolic
     pattern matching) to disambiguate the symbolic-detection effect from
     the suggestion-language effect on Llama hard-contradiction recognition.

Output: results_fp16/llama-70b_{P1|P2|P3|P4|P5}.jsonl
        — same record schema as v1 results/*.jsonl

Usage:
  export OPENROUTER_API_KEY="sk-or-..."
  python run_fp16_p5.py --pilot       # 2 calls smoke test
  python run_fp16_p5.py                # full run
  python run_fp16_p5.py --resume       # resume after interruption

Cost:
  Llama 3.1 70B Instruct (DeepInfra FP16): ~$0.59/M in + $0.79/M out
  ~336 calls × ~2100 tokens avg ≈ $0.50

Concurrency:
  --workers N (default 4) — parallel calls. DeepInfra handles burst well.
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

# Reuse v1 components
sys.path.insert(0, str(Path(__file__).parent))
from run_experiment import (
    Scenario,
    P4_SCENARIO_IDS,
    load_scenarios,
    load_system_prompt,
    format_scenario_for_prompt,
    check_scenario_symbolically,
)

OUT_DIR = Path("results_fp16")
OUT_DIR.mkdir(exist_ok=True)

# Add P5 to PROMPT_VARIANTS for this script
PROMPT_VARIANTS = ["P1", "P2", "P3", "P4", "P5"]
RUNS_PER_COMBINATION = 3
MAX_TOKENS = 3000
MODEL_ID = "meta-llama/llama-3.1-70b-instruct"
PROVIDER_PREFER = ["DeepInfra"]  # request FP16 via DeepInfra


def load_prompt_template(variant: str) -> str:
    p = Path(__file__).parent / "data" / "prompts" / f"{variant}.txt"
    return p.read_text()


def build_prompt(scenario: Scenario, variant: str, symbolic_flag: str | None = None) -> str:
    template = load_prompt_template(variant)
    scenario_block = format_scenario_for_prompt(scenario)
    if variant == "P4":
        if symbolic_flag is None:
            template = load_prompt_template("P2")
            return template.replace("{scenario_block}", scenario_block)
        return template.replace("{scenario_block}", scenario_block).replace(
            "{symbolic_flag_details}", symbolic_flag
        )
    return template.replace("{scenario_block}", scenario_block)


# ─── OpenRouter client ────────────────────────────────────────────────────


def make_client():
    from openai import OpenAI

    return OpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
    )


def call_openrouter(client, system: str, user: str) -> tuple[str, int, int, float]:
    extra_body = {
        "provider": {
            "order": PROVIDER_PREFER,
            "allow_fallbacks": False,  # strictly DeepInfra (FP16)
        }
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
    # OpenRouter pricing for Llama 3.1 70B Instruct via DeepInfra
    cost = in_t * 0.59 / 1_000_000 + out_t * 0.79 / 1_000_000
    return text, in_t, out_t, cost


def make_record(
    scenario: Scenario,
    variant: str,
    run_idx: int,
    response_text: str,
    in_t: int,
    out_t: int,
    cost: float,
    latency: float,
    symbolic_flag: str | None,
    error: str | None = None,
    prompt_used: str = "",
) -> dict:
    return {
        "call": {
            "scenario_id": scenario.id,
            "model": "llama-70b",
            "prompt_variant": variant,
            "run_index": run_idx,
        },
        "prompt_used": prompt_used,
        "response_text": response_text,
        "input_tokens": in_t,
        "output_tokens": out_t,
        "latency_seconds": latency,
        "cost_usd": cost,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "symbolic_flag": symbolic_flag,
        "error": error,
    }


def load_already_done(variant: str) -> set[tuple]:
    """Return set of (scenario_id, run_index) already in the output file."""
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


def append_record(variant: str, record: dict) -> None:
    path = OUT_DIR / f"llama-70b_{variant}.jsonl"
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def run_call(client, scenario: Scenario, variant: str, run_idx: int, system_prompt: str) -> dict:
    # P4: run symbolic checker first
    symbolic_flag = None
    if variant == "P4":
        symbolic_flag = check_scenario_symbolically(scenario)
    user_prompt = build_prompt(scenario, variant, symbolic_flag)

    t0 = time.time()
    try:
        text, in_t, out_t, cost = call_openrouter(client, system_prompt, user_prompt)
        latency = time.time() - t0
        return make_record(
            scenario, variant, run_idx, text, in_t, out_t, cost, latency,
            symbolic_flag=symbolic_flag, prompt_used=user_prompt,
        )
    except Exception as e:
        latency = time.time() - t0
        return make_record(
            scenario, variant, run_idx, "", 0, 0, 0.0, latency,
            symbolic_flag=symbolic_flag, error=str(e), prompt_used=user_prompt,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true",
                    help="Smoke test: 1 P1 call on S01 + 1 P5 call on S13")
    ap.add_argument("--resume", action="store_true",
                    help="Skip records already in results_fp16/")
    ap.add_argument("--variants", default="P1,P2,P3,P4,P5",
                    help="Comma-separated variants (default: all)")
    ap.add_argument("--scenarios", default="",
                    help="Restrict to comma-separated scenario IDs")
    ap.add_argument("--workers", type=int, default=4,
                    help="Parallel workers (default 4)")
    args = ap.parse_args()

    if "OPENROUTER_API_KEY" not in os.environ:
        print("ERROR: OPENROUTER_API_KEY not set", file=sys.stderr)
        return 1

    client = make_client()
    scenarios = load_scenarios()
    system_prompt = load_system_prompt()
    variants = args.variants.split(",")

    if args.pilot:
        # Smoke test: small targeted set
        sc_dict = {s.id: s for s in scenarios}
        s_smoke = sc_dict["S01"]  # standard
        s_hard = sc_dict["S13"]   # hard contradiction
        print("=== PILOT ===")
        for sid, variant in [("S01", "P1"), ("S13", "P5")]:
            sc = sc_dict[sid]
            r = run_call(client, sc, variant, 0, system_prompt)
            print(f"\n{sid} {variant}: in={r['input_tokens']} out={r['output_tokens']} "
                  f"cost=${r['cost_usd']:.5f} lat={r['latency_seconds']:.1f}s err={r['error']}")
            print(f"First 200 chars: {(r['response_text'] or '')[:200]}")
        print("\nPilot OK if no errors. Re-run without --pilot for full experiment.")
        return 0

    # Build call list
    target_scenarios = scenarios
    if args.scenarios:
        wanted = set(args.scenarios.split(","))
        target_scenarios = [s for s in scenarios if s.id in wanted]

    calls = []
    for variant in variants:
        already = load_already_done(variant) if args.resume else set()
        for scenario in target_scenarios:
            if variant == "P4" and scenario.id not in P4_SCENARIO_IDS:
                continue
            if variant == "P5" and scenario.id not in P4_SCENARIO_IDS:
                # P5 only on intervention-eligible scenarios — same set as P4
                continue
            for run_idx in range(RUNS_PER_COMBINATION):
                if (scenario.id, run_idx) in already:
                    continue
                calls.append((variant, scenario, run_idx))

    print(f"Total calls to make: {len(calls)} (workers={args.workers})")
    if not calls:
        print("Nothing to do. Use --resume to add only missing records, or remove results_fp16/*.jsonl to start fresh.")
        return 0

    total_cost = 0.0
    n_done = 0
    n_err = 0
    t_start = time.time()

    def worker(item):
        variant, scenario, run_idx = item
        rec = run_call(client, scenario, variant, run_idx, system_prompt)
        return variant, rec

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(worker, c) for c in calls]
        for fut in as_completed(futures):
            variant, rec = fut.result()
            append_record(variant, rec)
            total_cost += rec["cost_usd"]
            n_done += 1
            if rec.get("error"):
                n_err += 1
            if n_done % 10 == 0 or n_done == len(calls):
                rate = n_done / (time.time() - t_start)
                eta_sec = (len(calls) - n_done) / rate if rate else 0
                print(f"  [{n_done}/{len(calls)}] cost=${total_cost:.4f} errors={n_err} "
                      f"rate={rate:.2f}/s ETA={eta_sec/60:.1f} min")

    print(f"\nDone. Total cost: ${total_cost:.4f}. Errors: {n_err}/{len(calls)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
