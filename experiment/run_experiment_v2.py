"""
Experiment Runner v2 — Adds Kimi K2.6 and GPT-5.5 to the benchmark
====================================================================

Paper: "Safety-Aware Architectural Reasoning in LLM-Assisted Cloud-Native
        Systems: A Benchmark Study with Symbolic Augmentation"
Author: Andrii Petruk

This v2 script runs the experiment for ONLY the two new models added in
revision: Kimi K2.6 (Moonshot AI) and GPT-5.5 (OpenAI). Existing data
for Claude Opus 4.7, Gemini 3.1 Pro Preview, and Llama 3.1 70B is
preserved from the original v1 run.

GPT-5.5 *replaces* GPT-5.4 in the published results. Original GPT-5.4
data remains in the v1 archive on Zenodo for transparency.

Reuses scenario/prompt loading and symbolic checker from v1's
run_experiment.py. Output format is compatible with v1 results.jsonl.

Total new calls expected:
    Kimi K2.6:  32 × 3 standard prompts × 3 runs +
                 8 × 1 P4 prompt × 3 runs
              = 288 + 24 = 312 calls
    GPT-5.5:    same arithmetic = 312 calls
    Total:      624 calls

Cost estimate:
    Kimi K2.6 (Moonshot direct): ~$3.50
    GPT-5.5  (OpenAI):           ~$35-40
    Total:                       ~$40

Usage:
    export MOONSHOT_API_KEY="sk-..."
    export OPENAI_API_KEY="sk-..."

    # Pilot run on 5 scenarios first to validate setup
    python run_experiment_v2.py --pilot

    # Full run for both models
    python run_experiment_v2.py

    # Single model
    python run_experiment_v2.py --model kimi-k26
    python run_experiment_v2.py --model gpt-5.5

    # Resume after interruption
    python run_experiment_v2.py --resume

Requirements:
    pip install openai pyyaml tqdm
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

# Reuse v1 components — this script must be in same directory as run_experiment.py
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

from tqdm import tqdm

# ─── New Model Configuration ──────────────────────────────────────────────

NEW_MODELS = {
    "kimi-k26": {
        "provider": "moonshot",
        "model_id": "kimi-k2.6",
        "cost_per_1k_input": 0.0006,    # $0.60 per 1M input tokens
        "cost_per_1k_output": 0.0025,   # $2.50 per 1M output tokens
    },
    "gpt-5.5": {
        "provider": "openai",
        "model_id": "gpt-5.5",
        "cost_per_1k_input": 0.005,     # $5.00 per 1M input tokens
        "cost_per_1k_output": 0.030,    # $30.00 per 1M output tokens
    },
}

# Higher token budget for both new models (matches v1's retry budget)
MAX_TOKENS_V2 = 3000

# Output directory for v2 runs (separate from v1)
RESULTS_DIR_V2 = Path("results_v2")

MAX_RETRIES = 5
RETRY_DELAY_BASE = 2.0
INTER_CALL_DELAY = 0.5  # seconds between calls (rate-limit friendly)


# ─── Logging ──────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("experiment_v2")


# ─── Provider Adapters for New Models ─────────────────────────────────────


class MoonshotProvider:
    """Kimi K2.6 via Moonshot AI native API (OpenAI-compatible)."""

    def __init__(self):
        from openai import OpenAI

        api_key = os.environ.get("MOONSHOT_API_KEY")
        if not api_key:
            raise RuntimeError(
                "MOONSHOT_API_KEY not set. Get one from https://platform.moonshot.ai/"
            )
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.moonshot.ai/v1",
        )

    def call(self, system: str, user: str, model_id: str) -> tuple[str, int, int]:
        """
        Call Kimi K2.6 in default Thinking mode with smart retry.

        Note: Moonshot's `max_tokens` parameter includes BOTH internal reasoning
        tokens AND user-visible output, unlike OpenAI's `max_completion_tokens`
        (which excludes reasoning) or Anthropic's separate thinking budget.
        Kimi's verbose reasoning chain may consume the entire output budget on
        complex scenarios, leaving the visible content field empty.

        We start with max_tokens=12000 (a generous budget covering reasoning
        + visible output for most scenarios). If the response comes back empty
        OR truncated (output_tokens >= max_tokens - 50), we retry with
        max_tokens=24000. If that ALSO fails, we accept the result as-is and
        let the experiment record it as truncated for downstream analysis.

        This asymmetric budget reflects API-level differences in how reasoning
        tokens are accounted; it does not bias the comparison. Kimi's
        user-visible output is comparable in length to other frontier models
        (~1500-6000 tokens visible content per call).

        Returns (response_text, input_tokens, output_tokens).
        """
        budgets = [12000, 24000]  # initial + retry budget
        last_response = None
        last_in = last_out = 0
        last_text = ""

        for attempt_idx, budget in enumerate(budgets):
            kwargs = {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "max_tokens": budget,
                "temperature": 1.0,    # Moonshot recommendation for Thinking mode
                "top_p": 0.95,
            }
            resp = self.client.chat.completions.create(**kwargs)
            content = resp.choices[0].message.content or ""
            in_tokens = resp.usage.prompt_tokens
            out_tokens = resp.usage.completion_tokens

            # Check if response is usable
            is_empty = not content.strip()
            is_truncated = out_tokens >= budget - 50

            if not is_empty and not is_truncated:
                # Clean response — return immediately
                return content, in_tokens, out_tokens

            # Save in case retry also fails
            last_text = content
            last_in = in_tokens
            last_out = out_tokens

            # Only retry once
            if attempt_idx == 0:
                log.info(
                    f"  [kimi retry] empty={is_empty} truncated={is_truncated} "
                    f"out_tokens={out_tokens}/{budget}, retrying with budget={budgets[1]}"
                )

        # Both attempts failed — return last attempt's data
        return last_text, last_in, last_out


class OpenAIProviderV2:
    """GPT-5.5 via OpenAI API (reasoning model — same interface as GPT-5.4)."""

    def __init__(self):
        from openai import OpenAI

        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    def call(self, system: str, user: str, model_id: str) -> tuple[str, int, int]:
        """
        Call GPT-5.5. Reasoning models reject custom temperature; we use
        max_completion_tokens instead of max_tokens.
        Returns (response_text, input_tokens, output_tokens).
        """
        kwargs = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_completion_tokens": MAX_TOKENS_V2,
        }
        resp = self.client.chat.completions.create(**kwargs)
        return (
            resp.choices[0].message.content or "",
            resp.usage.prompt_tokens,
            resp.usage.completion_tokens,
        )


PROVIDERS_V2 = {}


def get_provider_v2(provider_name: str):
    """Lazy-load v2 provider clients."""
    if provider_name not in PROVIDERS_V2:
        if provider_name == "moonshot":
            PROVIDERS_V2[provider_name] = MoonshotProvider()
        elif provider_name == "openai":
            PROVIDERS_V2[provider_name] = OpenAIProviderV2()
        else:
            raise ValueError(f"Unknown v2 provider: {provider_name}")
    return PROVIDERS_V2[provider_name]


# ─── Cost Calculation ─────────────────────────────────────────────────────


def compute_cost(model_key: str, in_tokens: int, out_tokens: int) -> float:
    """Compute USD cost for a single call."""
    cfg = NEW_MODELS[model_key]
    return (in_tokens / 1000.0) * cfg["cost_per_1k_input"] + \
           (out_tokens / 1000.0) * cfg["cost_per_1k_output"]


# ─── Single Call with Retries (v2) ────────────────────────────────────────


def run_single_call_v2(
    call: ExperimentCall,
    scenarios_by_id: dict[str, Scenario],
) -> ExperimentResult:
    """Execute single API call against a v2 model. Mirrors v1's run_single_call."""
    scenario = scenarios_by_id[call.scenario_id]
    system_prompt = load_system_prompt()

    symbolic_flag = None
    if call.prompt_variant == "P4":
        symbolic_flag = check_scenario_symbolically(scenario)

    user_prompt = build_prompt(scenario, call.prompt_variant, symbolic_flag)

    model_config = NEW_MODELS[call.model]
    provider = get_provider_v2(model_config["provider"])

    last_error = None
    for attempt in range(MAX_RETRIES):
        try:
            start = time.time()
            response_text, in_tokens, out_tokens = provider.call(
                system=system_prompt,
                user=user_prompt,
                model_id=model_config["model_id"],
            )
            latency = time.time() - start
            cost = compute_cost(call.model, in_tokens, out_tokens)

            return ExperimentResult(
                call=call,
                prompt_used=user_prompt,
                response_text=response_text,
                input_tokens=in_tokens,
                output_tokens=out_tokens,
                latency_seconds=latency,
                cost_usd=cost,
                timestamp=datetime.now(timezone.utc).isoformat(),
                symbolic_flag=symbolic_flag,
                error=None,
            )
        except Exception as e:
            last_error = str(e)
            wait = RETRY_DELAY_BASE * (2 ** attempt)
            log.warning(
                f"  [{call.scenario_id} {call.model} {call.prompt_variant} r{call.run_index}] "
                f"attempt {attempt + 1} failed: {e}. Retry in {wait:.1f}s..."
            )
            time.sleep(wait)

    # All retries failed — return error result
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
        error=last_error,
    )


# ─── Build Call Manifest ───────────────────────────────────────────────────


def build_call_manifest_v2(
    models: list[str],
    pilot_scenario_ids: list[str] | None = None,
) -> tuple[list[ExperimentCall], dict[str, Scenario]]:
    """Build call list and return (calls, scenario_lookup_dict)."""
    scenarios = load_scenarios()
    scenarios_by_id = {s.id: s for s in scenarios}

    if pilot_scenario_ids:
        scenario_ids = [sid for sid in pilot_scenario_ids if sid in scenarios_by_id]
    else:
        scenario_ids = [s.id for s in scenarios]

    calls = []
    for sid in scenario_ids:
        for model in models:
            for variant in PROMPT_VARIANTS:
                # P4 only on eligible scenarios
                if variant == "P4" and sid not in P4_SCENARIO_IDS:
                    continue
                for run_idx in range(RUNS_PER_COMBINATION):
                    calls.append(
                        ExperimentCall(
                            scenario_id=sid,
                            model=model,
                            prompt_variant=variant,
                            run_index=run_idx,
                        )
                    )
    return calls, scenarios_by_id


# ─── Resume Support ───────────────────────────────────────────────────────


def load_existing_results(jsonl_path: Path) -> set[tuple]:
    """Load already-completed call signatures to enable --resume."""
    completed = set()
    if not jsonl_path.exists():
        return completed
    with open(jsonl_path) as f:
        for line in f:
            try:
                rec = json.loads(line)
                if rec.get("error") is None and rec.get("response_text"):
                    call = rec["call"]
                    completed.add((
                        call["scenario_id"],
                        call["model"],
                        call["prompt_variant"],
                        call["run_index"],
                    ))
            except (json.JSONDecodeError, KeyError):
                continue
    return completed


# ─── Main Loop ─────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Run v2 experiment for new models.")
    parser.add_argument(
        "--model",
        choices=["kimi-k26", "gpt-5.5", "all"],
        default="all",
        help="Which model(s) to run (default: all)",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run only on a 5-scenario pilot subset (S04, S13, S19, S29, S31)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip already-completed calls",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print plan without making API calls",
    )
    args = parser.parse_args()

    if args.model == "all":
        models = ["kimi-k26", "gpt-5.5"]
    else:
        models = [args.model]

    pilot_ids = ["S04", "S13", "S19", "S29", "S31"] if args.pilot else None

    calls, scenarios_by_id = build_call_manifest_v2(models, pilot_ids)
    log.info(f"Total calls planned: {len(calls)} ({len(models)} models)")

    if args.dry_run:
        log.info("DRY RUN — exiting before any API calls")
        for m in models:
            mc = sum(1 for c in calls if c.model == m)
            log.info(f"  {m}: {mc} calls")
        return

    # Verify env vars BEFORE wasting API quota
    for model in models:
        if model == "kimi-k26" and not os.environ.get("MOONSHOT_API_KEY"):
            log.error("MOONSHOT_API_KEY not set. Aborting.")
            sys.exit(1)
        if model == "gpt-5.5" and not os.environ.get("OPENAI_API_KEY"):
            log.error("OPENAI_API_KEY not set. Aborting.")
            sys.exit(1)

    RESULTS_DIR_V2.mkdir(parents=True, exist_ok=True)

    for model in models:
        output_path = RESULTS_DIR_V2 / f"{model}_results.jsonl"
        completed = load_existing_results(output_path) if args.resume else set()
        if completed:
            log.info(f"  [{model}] resuming — {len(completed)} calls already complete")

        model_calls = [c for c in calls if c.model == model]
        pending = [
            c for c in model_calls
            if (c.scenario_id, c.model, c.prompt_variant, c.run_index) not in completed
        ]
        log.info(f"  [{model}] {len(pending)}/{len(model_calls)} calls pending")

        if not pending:
            log.info(f"  [{model}] nothing to do, skipping")
            continue

        total_cost = 0.0
        with open(output_path, "a") as f:
            for call in tqdm(pending, desc=f"Running {model}", unit="call"):
                result = run_single_call_v2(call, scenarios_by_id)
                f.write(json.dumps(asdict(result)) + "\n")
                f.flush()
                total_cost += result.cost_usd
                time.sleep(INTER_CALL_DELAY)

        log.info(f"  [{model}] complete. Total cost: ${total_cost:.2f}")
        log.info(f"  [{model}] results: {output_path}")

    log.info("All v2 experiment runs complete.")


if __name__ == "__main__":
    main()
