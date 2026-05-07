"""
run_kimi_3k.py — Kimi K2.6 ablation at 3000-token budget
==========================================================

Reproduces the same 312-call manifest as the published Kimi K2.6 run
(32 scenarios × 3 prompts × 3 runs + 8 P4 scenarios × 3 runs = 312)
but with `max_tokens = 3000` to match the budget given to GPT-5.5,
GPT-5.4, Claude Opus 4.7, Gemini 3.1 Pro Preview, and Llama 3.1 70B.

Purpose: address reviewer concern that Kimi's "frontier-equivalent"
metrics (Section 6.x, Table 4/5/6) may be confounded with its 4×
larger token budget.

Difference vs run_experiment_v2.py:
  - Single attempt at max_tokens=3000 (no 12k → 24k retry ladder).
  - Empty/truncated outputs preserved as data points (the ablation
    measures exactly this failure mode).
  - Network/rate-limit errors still retried (up to 5x with backoff).
  - Output: results_v2/kimi-k26_3k_results.jsonl
  - Parallelism: configurable concurrent workers (default 3).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from run_experiment import (  # type: ignore[import-not-found]
    Scenario,
    ExperimentCall,
    ExperimentResult,
    P4_SCENARIO_IDS,
    PROMPT_VARIANTS,
    RUNS_PER_COMBINATION,
    load_scenarios,
    load_system_prompt,
    build_prompt,
    check_scenario_symbolically,
)

from openai import OpenAI
from tqdm import tqdm

# --- Configuration -------------------------------------------------------

KIMI_MAX_TOKENS = 3000              # the whole point of this ablation
COST_PER_1K_INPUT = 0.0006          # $0.60 per 1M input tokens (Moonshot)
COST_PER_1K_OUTPUT = 0.0025         # $2.50 per 1M output tokens (Moonshot)
MODEL_KEY = "kimi-k26"
MODEL_ID = "kimi-k2.6"

OUT_PATH = Path("results_v2/kimi-k26_3k_results.jsonl")

MAX_API_RETRIES = 5
RETRY_DELAY_BASE = 2.0

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("kimi_3k")


def make_client() -> OpenAI:
    api_key = os.environ.get("MOONSHOT_API_KEY")
    if not api_key:
        raise RuntimeError("MOONSHOT_API_KEY not set in environment")
    return OpenAI(api_key=api_key, base_url="https://api.moonshot.ai/v1")


def call_kimi(client: OpenAI, system: str, user: str) -> tuple[str, int, int]:
    """Single-attempt Kimi K2.6 call at 3000-token budget. Returns (text, in_tok, out_tok)."""
    resp = client.chat.completions.create(
        model=MODEL_ID,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        max_tokens=KIMI_MAX_TOKENS,
        temperature=1.0,
        top_p=0.95,
    )
    content = resp.choices[0].message.content or ""
    return content, resp.usage.prompt_tokens, resp.usage.completion_tokens


def execute_one(
    call: ExperimentCall,
    scenarios_by_id: dict[str, Scenario],
    client: OpenAI,
    system_prompt: str,
) -> ExperimentResult:
    scenario = scenarios_by_id[call.scenario_id]
    symbolic_flag = (
        check_scenario_symbolically(scenario)
        if call.prompt_variant == "P4" else None
    )
    user_prompt = build_prompt(scenario, call.prompt_variant, symbolic_flag)

    last_err = None
    for attempt in range(MAX_API_RETRIES):
        try:
            t0 = time.time()
            text, in_tok, out_tok = call_kimi(client, system_prompt, user_prompt)
            latency = time.time() - t0
            cost = (in_tok / 1000) * COST_PER_1K_INPUT + \
                   (out_tok / 1000) * COST_PER_1K_OUTPUT
            return ExperimentResult(
                call=call,
                prompt_used=user_prompt,
                response_text=text,
                input_tokens=in_tok,
                output_tokens=out_tok,
                latency_seconds=latency,
                cost_usd=cost,
                timestamp=datetime.now(timezone.utc).isoformat(),
                symbolic_flag=symbolic_flag,
                error=None,
            )
        except Exception as e:
            last_err = repr(e)
            wait = RETRY_DELAY_BASE * (2 ** attempt)
            log.warning(
                f"  [{call.scenario_id} {call.prompt_variant} r{call.run_index}] "
                f"attempt {attempt + 1}/{MAX_API_RETRIES} failed: {e!r}. "
                f"Sleeping {wait:.1f}s..."
            )
            time.sleep(wait)
    return ExperimentResult(
        call=call,
        prompt_used=user_prompt,
        response_text="",
        input_tokens=0,
        output_tokens=0,
        latency_seconds=0.0,
        cost_usd=0.0,
        timestamp=datetime.now(timezone.utc).isoformat(),
        symbolic_flag=symbolic_flag,
        error=last_err,
    )


def build_manifest() -> tuple[list[ExperimentCall], dict[str, Scenario]]:
    scenarios = load_scenarios()
    sbi = {s.id: s for s in scenarios}
    calls = []
    for sid in (s.id for s in scenarios):
        for variant in PROMPT_VARIANTS:
            if variant == "P4" and sid not in P4_SCENARIO_IDS:
                continue
            for r in range(RUNS_PER_COMBINATION):
                calls.append(ExperimentCall(
                    scenario_id=sid, model=MODEL_KEY,
                    prompt_variant=variant, run_index=r,
                ))
    return calls, sbi


def load_completed(path: Path) -> set[tuple]:
    done = set()
    if not path.exists():
        return done
    with open(path) as f:
        for line in f:
            try:
                rec = json.loads(line)
                if rec.get("error") is None and rec.get("response_text"):
                    c = rec["call"]
                    done.add((c["scenario_id"], c["prompt_variant"], c["run_index"]))
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3,
                        help="Concurrent API workers (default: 3)")
    parser.add_argument("--resume", action="store_true",
                        help="Skip calls already completed in output file")
    parser.add_argument("--pilot", action="store_true",
                        help="Run only 3 scenarios × 4 prompts × 1 run = ~12 calls")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    calls, sbi = build_manifest()

    if args.pilot:
        pilot_sids = {"S04", "S13", "S19"}
        calls = [c for c in calls if c.scenario_id in pilot_sids and c.run_index == 0]
        log.info(f"PILOT mode: {len(calls)} calls")

    if args.resume:
        done = load_completed(OUT_PATH)
        before = len(calls)
        calls = [
            c for c in calls
            if (c.scenario_id, c.prompt_variant, c.run_index) not in done
        ]
        log.info(f"--resume: skipping {before - len(calls)} already-completed calls; "
                 f"{len(calls)} remaining")

    log.info(f"Plan: {len(calls)} calls, {args.workers} workers, "
             f"max_tokens={KIMI_MAX_TOKENS}, output={OUT_PATH}")

    if args.dry_run:
        log.info("DRY RUN — exiting before any API calls")
        return

    client = make_client()
    system_prompt = load_system_prompt()

    total_cost = 0.0
    n_empty = 0
    n_truncated = 0
    n_error = 0

    out_f = open(OUT_PATH, "a")
    pbar = tqdm(total=len(calls), desc="kimi@3k")

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {
            ex.submit(execute_one, c, sbi, client, system_prompt): c
            for c in calls
        }
        for fut in as_completed(futures):
            res = fut.result()
            out_f.write(json.dumps(asdict(res)) + "\n")
            out_f.flush()
            total_cost += res.cost_usd
            if res.error:
                n_error += 1
            elif not res.response_text.strip():
                n_empty += 1
            elif res.output_tokens >= KIMI_MAX_TOKENS - 50:
                n_truncated += 1
            pbar.update(1)
            pbar.set_postfix(cost=f"${total_cost:.2f}", empty=n_empty,
                             trunc=n_truncated, err=n_error)

    pbar.close()
    out_f.close()

    log.info(f"Done. Total cost ${total_cost:.2f}; "
             f"empty={n_empty}, truncated={n_truncated}, errors={n_error}")


if __name__ == "__main__":
    main()
