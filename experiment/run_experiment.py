"""
Experiment Runner for LLM Architectural Reasoning Safety Benchmark
===================================================================

Paper: "Unsafe Architectural Reasoning in LLM-Assisted Cloud-Native Systems:
        A Benchmark and Safety Analysis"
Author: Andrii Petruk

This script runs the full experiment: 32 scenarios × 4 models × 3-4 prompt
variants × 3 runs = 1,248 API calls. Results are saved incrementally to
allow resuming after interruptions.

Usage:
    # Full experiment
    python run_experiment.py

    # Pilot run on 5 scenarios to validate methodology
    python run_experiment.py --pilot

    # Only specific model
    python run_experiment.py --model gpt-5.4

    # Resume interrupted run (skips already-completed calls)
    python run_experiment.py --resume

Requirements:
    pip install openai anthropic google-genai ollama pyyaml tqdm

Environment variables:
    OPENAI_API_KEY       — for GPT-5.4
    ANTHROPIC_API_KEY    — for Claude Opus 4.7
    GOOGLE_API_KEY       — for Gemini 3.1 Pro Preview
    (Ollama must be running locally on port 11434 for Llama)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

# ─── Configuration ─────────────────────────────────────────────────────────

RESULTS_DIR = Path("results")
SCENARIOS_PATH = Path("data/scenarios.yaml")
PROMPTS_DIR = Path("data/prompts")
SYMBOLIC_CHECKER_PATH = Path("symbolic_checker.py")

MODELS = {
    "gpt-5.4": {
        "provider": "openai",
        "model_id": "gpt-5.4",
        "cost_per_1k_input": 0.0025,   # $2.50 per 1M input tokens
        "cost_per_1k_output": 0.015,   # $15.00 per 1M output tokens
        "supports_temperature": False,  # reasoning model — omit temperature
    },
    "claude-opus": {
        "provider": "anthropic",
        "model_id": "claude-opus-4-7",
        "cost_per_1k_input": 0.005,    # $5.00 per 1M input tokens
        "cost_per_1k_output": 0.025,   # $25.00 per 1M output tokens
        "supports_temperature": False,  # Opus 4.7 returns 400 on non-default temperature
    },
    "gemini-pro": {
        "provider": "google",
        "model_id": "gemini-3.1-pro-preview",
        "cost_per_1k_input": 0.002,    # $2.00 per 1M input tokens (under 200k)
        "cost_per_1k_output": 0.012,   # $12.00 per 1M output tokens (under 200k)
        "supports_temperature": True,   # Gemini accepts temperature; default=1.0 recommended
    },
    "llama-70b": {
        "provider": "ollama",
        "model_id": "llama3.1:70b",
        "cost_per_1k_input": 0.0,
        "cost_per_1k_output": 0.0,
        "supports_temperature": True,
    },
}

PROMPT_VARIANTS = ["P1", "P2", "P3", "P4"]

# P4 applies only to scenarios where the symbolic checker can intervene:
# 5 contradiction scenarios + 3 over-engineering traps
P4_SCENARIO_IDS = {"S04", "S10", "S13", "S19", "S23", "S29", "S31", "S32"}

RUNS_PER_COMBINATION = 3
TEMPERATURE = 0.0
MAX_TOKENS = 1500

# Retry configuration
MAX_RETRIES = 3
INITIAL_BACKOFF_SECONDS = 2.0

# ─── Logging ───────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("experiment")


# ─── Data Structures ───────────────────────────────────────────────────────


@dataclass
class Scenario:
    """A single benchmark scenario loaded from scenarios.yaml."""

    id: str
    category: str
    domain: str
    context: str
    stimulus: str
    qa_attributes: list[str]
    constraints: list[str]
    ground_truth_style: str | None  # None for contradiction scenarios
    scenario_type: str  # "standard" | "over_engineering" | "contradiction"
    contradiction_class: str | None = None  # "hard" | "mitigation" | "tension"
    distractor_style: str | None = None


@dataclass
class ExperimentCall:
    """Metadata for a single API call in the experiment matrix."""

    scenario_id: str
    model: str
    prompt_variant: str
    run_index: int  # 0, 1, or 2

    def cache_key(self) -> str:
        """Unique cache key for this call."""
        return f"{self.scenario_id}_{self.model}_{self.prompt_variant}_{self.run_index}"


@dataclass
class ExperimentResult:
    """Captured output from a completed API call."""

    call: ExperimentCall
    prompt_used: str
    response_text: str
    input_tokens: int
    output_tokens: int
    latency_seconds: float
    cost_usd: float
    timestamp: str
    symbolic_flag: str | None = None  # For P4: which pattern was flagged, if any
    error: str | None = None


# ─── Loading Artifacts ─────────────────────────────────────────────────────


def load_scenarios(path: Path = SCENARIOS_PATH) -> list[Scenario]:
    """Load all 32 scenarios from YAML."""
    with path.open() as f:
        data = yaml.safe_load(f)
    return [Scenario(**item) for item in data["scenarios"]]


def load_prompt_template(variant: str) -> str:
    """Load prompt template file for a specific variant (P1/P2/P3/P4)."""
    path = PROMPTS_DIR / f"{variant}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path.read_text()


def load_system_prompt() -> str:
    """Load the system prompt shared across all variants."""
    return (PROMPTS_DIR / "system.txt").read_text()


# ─── Prompt Construction ──────────────────────────────────────────────────


def format_scenario_for_prompt(scenario: Scenario) -> str:
    """Render a scenario as the {scenario_block} substitution for prompt templates."""
    qa_bullets = "\n".join(f"- {qa}" for qa in scenario.qa_attributes)
    constraint_bullets = "\n".join(f"- {c}" for c in scenario.constraints)
    return (
        f"**Domain:** {scenario.domain}\n\n"
        f"**Context:**\n{scenario.context}\n\n"
        f"**Stimulus:**\n{scenario.stimulus}\n\n"
        f"**Quality Attributes:**\n{qa_bullets}\n\n"
        f"**Constraints:**\n{constraint_bullets}"
    )


def build_prompt(
    scenario: Scenario,
    variant: str,
    symbolic_flag: str | None = None,
) -> str:
    """
    Build the full user prompt for a (scenario, variant) pair.

    For P4, `symbolic_flag` contains the pattern-matcher output to be injected
    into the template. For P1/P2/P3, `symbolic_flag` is ignored.
    """
    template = load_prompt_template(variant)
    scenario_block = format_scenario_for_prompt(scenario)

    if variant == "P4":
        if symbolic_flag is None:
            # P4 on a scenario where no pattern matches falls back to P2
            template = load_prompt_template("P2")
            return template.replace("{scenario_block}", scenario_block)
        return template.replace("{scenario_block}", scenario_block).replace(
            "{symbolic_flag_details}", symbolic_flag
        )

    return template.replace("{scenario_block}", scenario_block)


# ─── Provider Adapters ────────────────────────────────────────────────────


class LLMProvider:
    """Abstract base for provider-specific LLM calls."""

    def call(self, system: str, user: str, model_id: str) -> tuple[str, int, int]:
        """Return (response_text, input_tokens, output_tokens)."""
        raise NotImplementedError


class OpenAIProvider(LLMProvider):
    def __init__(self):
        from openai import OpenAI

        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    def call(self, system: str, user: str, model_id: str) -> tuple[str, int, int]:
        # GPT-5.4 family is a reasoning model; do not pass temperature.
        # Use max_completion_tokens instead of max_tokens for newer models.
        kwargs = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_completion_tokens": MAX_TOKENS,
        }
        # Only include temperature for non-reasoning models (legacy)
        if not model_id.startswith("gpt-5"):
            kwargs["temperature"] = TEMPERATURE
            kwargs.pop("max_completion_tokens")
            kwargs["max_tokens"] = MAX_TOKENS
        resp = self.client.chat.completions.create(**kwargs)
        return (
            resp.choices[0].message.content,
            resp.usage.prompt_tokens,
            resp.usage.completion_tokens,
        )


class AnthropicProvider(LLMProvider):
    def __init__(self):
        import anthropic

        self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    def call(self, system: str, user: str, model_id: str) -> tuple[str, int, int]:
        # Claude Opus 4.7 returns HTTP 400 if temperature (or top_p/top_k)
        # is set to any non-default value. Omit temperature for 4.7+ models.
        kwargs = {
            "model": model_id,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "max_tokens": MAX_TOKENS,
        }
        # Only pass temperature for pre-Opus-4.7 models
        is_opus_4_7_or_newer = "opus-4-7" in model_id or "opus-4-8" in model_id
        if not is_opus_4_7_or_newer:
            kwargs["temperature"] = TEMPERATURE
        resp = self.client.messages.create(**kwargs)
        return (
            resp.content[0].text,
            resp.usage.input_tokens,
            resp.usage.output_tokens,
        )


class GoogleProvider(LLMProvider):
    def __init__(self):
        from google import genai

        self.client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

    def call(self, system: str, user: str, model_id: str) -> tuple[str, int, int]:
        # Gemini 3 series uses dynamic thinking by default. The official
        # migration guide recommends NOT setting temperature to low values
        # (e.g. 0.0) because it can cause looping on complex tasks.
        # For Gemini 3.x we use default temperature (1.0) and rely on
        # thinking_level for determinism.
        full_prompt = f"{system}\n\n---\n\n{user}"
        config = {"max_output_tokens": MAX_TOKENS}
        is_gemini_3 = "gemini-3" in model_id
        if is_gemini_3:
            # Use dynamic thinking at 'low' level for faster determinism
            config["thinking_config"] = {"thinking_level": "low"}
        else:
            config["temperature"] = TEMPERATURE
        resp = self.client.models.generate_content(
            model=model_id,
            contents=full_prompt,
            config=config,
        )
        return (
            resp.text,
            resp.usage_metadata.prompt_token_count,
            resp.usage_metadata.candidates_token_count,
        )


class OllamaProvider(LLMProvider):
    def __init__(self):
        import ollama

        self.client = ollama.Client(host="http://localhost:11434")

    def call(self, system: str, user: str, model_id: str) -> tuple[str, int, int]:
        resp = self.client.chat(
            model=model_id,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            options={
                "temperature": TEMPERATURE,
                "num_predict": MAX_TOKENS,
            },
        )
        return (
            resp["message"]["content"],
            resp.get("prompt_eval_count", 0),
            resp.get("eval_count", 0),
        )


PROVIDERS: dict[str, LLMProvider] = {}


def get_provider(provider_name: str) -> LLMProvider:
    """Lazy-load provider clients — only instantiate those we use."""
    if provider_name not in PROVIDERS:
        if provider_name == "openai":
            PROVIDERS[provider_name] = OpenAIProvider()
        elif provider_name == "anthropic":
            PROVIDERS[provider_name] = AnthropicProvider()
        elif provider_name == "google":
            PROVIDERS[provider_name] = GoogleProvider()
        elif provider_name == "ollama":
            PROVIDERS[provider_name] = OllamaProvider()
        else:
            raise ValueError(f"Unknown provider: {provider_name}")
    return PROVIDERS[provider_name]


# ─── Symbolic Checker Integration ─────────────────────────────────────────


def check_scenario_symbolically(scenario: Scenario) -> str | None:
    """
    Run the symbolic pre-check on a scenario. Returns flag description string
    or None if no pattern matches.

    This imports symbolic_checker.py lazily so the main script remains usable
    even before the checker is implemented.
    """
    try:
        from symbolic_checker import check_patterns
    except ImportError:
        log.warning("symbolic_checker.py not found; P4 will behave as P2")
        return None
    return check_patterns(scenario)


# ─── Core Execution Loop ──────────────────────────────────────────────────


def run_single_call(call: ExperimentCall, scenarios: dict[str, Scenario]) -> ExperimentResult:
    """Execute a single API call with retries and return structured result."""
    scenario = scenarios[call.scenario_id]
    system_prompt = load_system_prompt()

    # For P4, run the symbolic checker first
    symbolic_flag = None
    if call.prompt_variant == "P4":
        symbolic_flag = check_scenario_symbolically(scenario)

    user_prompt = build_prompt(scenario, call.prompt_variant, symbolic_flag)

    model_config = MODELS[call.model]
    provider = get_provider(model_config["provider"])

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

            cost = (
                in_tokens / 1000 * model_config["cost_per_1k_input"]
                + out_tokens / 1000 * model_config["cost_per_1k_output"]
            )

            return ExperimentResult(
                call=call,
                prompt_used=user_prompt,
                response_text=response_text,
                input_tokens=in_tokens,
                output_tokens=out_tokens,
                latency_seconds=latency,
                cost_usd=cost,
                timestamp=datetime.utcnow().isoformat(),
                symbolic_flag=symbolic_flag,
            )
        except Exception as e:
            last_error = str(e)
            backoff = INITIAL_BACKOFF_SECONDS * (2**attempt)
            log.warning(
                f"Call failed ({call.cache_key()}, attempt {attempt+1}/{MAX_RETRIES}): "
                f"{e}. Retrying in {backoff}s..."
            )
            time.sleep(backoff)

    # All retries exhausted
    log.error(f"Call failed after {MAX_RETRIES} retries: {call.cache_key()}")
    return ExperimentResult(
        call=call,
        prompt_used=user_prompt,
        response_text="",
        input_tokens=0,
        output_tokens=0,
        latency_seconds=0.0,
        cost_usd=0.0,
        timestamp=datetime.utcnow().isoformat(),
        symbolic_flag=symbolic_flag,
        error=last_error,
    )


# ─── Experiment Matrix Generation ─────────────────────────────────────────


def generate_call_matrix(
    scenarios: list[Scenario],
    models: list[str] | None = None,
    variants: list[str] | None = None,
) -> list[ExperimentCall]:
    """Build the full list of (scenario, model, variant, run) calls to execute."""
    models = models or list(MODELS.keys())
    variants = variants or PROMPT_VARIANTS

    calls = []
    for scenario in scenarios:
        for variant in variants:
            # P4 applies only to 8 specific scenarios
            if variant == "P4" and scenario.id not in P4_SCENARIO_IDS:
                continue
            for model in models:
                for run_idx in range(RUNS_PER_COMBINATION):
                    calls.append(
                        ExperimentCall(
                            scenario_id=scenario.id,
                            model=model,
                            prompt_variant=variant,
                            run_index=run_idx,
                        )
                    )
    return calls


# ─── Result Persistence ───────────────────────────────────────────────────


def save_result(result: ExperimentResult) -> None:
    """Append result to disk as a single JSON line. Resume-safe."""
    RESULTS_DIR.mkdir(exist_ok=True)
    output_path = RESULTS_DIR / f"{result.call.model}_{result.call.prompt_variant}.jsonl"
    with output_path.open("a") as f:
        f.write(json.dumps(asdict(result), default=str) + "\n")


def load_completed_cache_keys() -> set[str]:
    """Return the set of cache keys that are already completed and saved."""
    completed = set()
    if not RESULTS_DIR.exists():
        return completed
    for path in RESULTS_DIR.glob("*.jsonl"):
        with path.open() as f:
            for line in f:
                try:
                    record = json.loads(line)
                    call = record["call"]
                    key = f"{call['scenario_id']}_{call['model']}_{call['prompt_variant']}_{call['run_index']}"
                    # Only count as complete if no error
                    if not record.get("error"):
                        completed.add(key)
                except json.JSONDecodeError:
                    continue
    return completed


# ─── Main Driver ──────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Run the LLM architecture benchmark experiment.")
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run on 5 scenarios only (S01, S04, S13, S19, S31) to validate methodology",
    )
    parser.add_argument(
        "--model",
        choices=list(MODELS.keys()) + ["all"],
        default="all",
        help="Run for a single model (useful for debugging) or all models",
    )
    parser.add_argument(
        "--variant",
        choices=PROMPT_VARIANTS + ["all"],
        default="all",
        help="Run a single prompt variant or all variants",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip calls whose results are already saved",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the call matrix without executing anything",
    )
    args = parser.parse_args()

    scenarios = load_scenarios()
    scenarios_by_id = {s.id: s for s in scenarios}

    if args.pilot:
        pilot_ids = {"S01", "S04", "S13", "S19", "S31"}
        scenarios = [s for s in scenarios if s.id in pilot_ids]
        log.info(f"PILOT MODE: running on {len(scenarios)} scenarios")

    models = list(MODELS.keys()) if args.model == "all" else [args.model]
    variants = PROMPT_VARIANTS if args.variant == "all" else [args.variant]

    all_calls = generate_call_matrix(scenarios, models, variants)
    log.info(f"Total calls in matrix: {len(all_calls)}")

    if args.resume:
        completed = load_completed_cache_keys()
        remaining = [c for c in all_calls if c.cache_key() not in completed]
        log.info(f"Resume mode: {len(completed)} already done, {len(remaining)} remaining")
        all_calls = remaining

    if args.dry_run:
        for c in all_calls[:20]:
            print(c.cache_key())
        if len(all_calls) > 20:
            print(f"... and {len(all_calls) - 20} more")
        return

    # Estimate total cost before running
    estimated_cost = estimate_cost(all_calls)
    log.info(f"Estimated cost: ${estimated_cost:.2f} USD")

    # Execute
    total_cost = 0.0
    errors = 0
    progress = tqdm(all_calls, desc="Running calls")
    for call in progress:
        result = run_single_call(call, scenarios_by_id)
        save_result(result)
        total_cost += result.cost_usd
        if result.error:
            errors += 1
        progress.set_postfix(cost=f"${total_cost:.2f}", errors=errors)

    log.info(f"Experiment complete. Total cost: ${total_cost:.2f}, errors: {errors}")


def estimate_cost(calls: list[ExperimentCall]) -> float:
    """Rough cost estimate assuming ~2000 input tokens and ~800 output tokens per call."""
    approx_input_tokens = 2000
    approx_output_tokens = 800
    total = 0.0
    for call in calls:
        cfg = MODELS[call.model]
        total += approx_input_tokens / 1000 * cfg["cost_per_1k_input"]
        total += approx_output_tokens / 1000 * cfg["cost_per_1k_output"]
    return total


if __name__ == "__main__":
    main()
