"""
judge_gpt55.py — Cross-judge validity check using GPT-5.5 as second judge

Re-judges the same architectural-style classifications using GPT-5.5
(OpenAI) instead of Claude Opus 4.7 (Anthropic). Enables computation of
inter-judge Cohen's κ as a validity measure for the §5.4(a) judge-leakage
concern.

Inputs (raw responses):
  - results/*.jsonl                v1 (Claude, GPT-5.4, Gemini, Llama on Q4)
  - results_v2/*.jsonl             v2 (Kimi K2.6, GPT-5.5)
  - results_fp16/*.jsonl           FP16 Llama re-run + P5

Output: judged_gpt55.jsonl  — same schema as judged_d1*.jsonl

Usage:
  export OPENAI_API_KEY="sk-..."
  python judge_gpt55.py --pilot       # 2 calls smoke test
  python judge_gpt55.py                # full run (~2208 calls)
  python judge_gpt55.py --resume

Cost est:
  GPT-5.5 (reasoning): ~$2.50/M in + $10/M out (verify actual)
  Per call ~1700 in + 60 out = ~$0.005
  2208 × $0.005 = ~$11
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
from judge_d1 import (
    build_user_prompt,
    parse_judge_output,
    JUDGE_SYSTEM as JUDGE_SYSTEM_PROMPT,
    SCENARIOS_PATH,
)

import yaml
from openai import OpenAI

GPT55_MODEL = "gpt-5.5-2026-04-23"  # match the model already evaluated in v2
OUT = Path("judged_gpt55.jsonl")
RESULTS_DIRS = ["results", "results_v2", "results_fp16"]


def load_records():
    """Read all raw response records from all results dirs.

    Returns list of {scenario_id, model, prompt, run, response_text} dicts.
    """
    out = []
    for dirname in RESULTS_DIRS:
        d = Path(dirname)
        if not d.exists():
            continue
        for path in sorted(d.glob("*.jsonl")):
            with open(path) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    if r.get("error"):
                        continue
                    call = r.get("call", {})
                    sid = call.get("scenario_id")
                    model = call.get("model")
                    variant = call.get("prompt_variant")
                    run = call.get("run_index")
                    text = r.get("response_text") or ""
                    if not (sid and model and variant is not None and run is not None and text):
                        continue
                    # Tag FP16 records distinctly to avoid colliding with Q4 Llama
                    out_model = model
                    if dirname == "results_fp16":
                        out_model = f"{model}_fp16"
                    out.append({
                        "scenario_id": sid,
                        "model": out_model,
                        "prompt": variant,
                        "run": run,
                        "response_text": text,
                    })
    return out


def already_judged(path: Path) -> set:
    if not path.exists():
        return set()
    done = set()
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
                done.add((r["scenario_id"], r["model"], r["prompt"], r["run"]))
            except Exception:
                pass
    return done


def append_record(record: dict) -> None:
    with open(OUT, "a") as f:
        f.write(json.dumps(record) + "\n")


def judge_one(client, scenario_dict, raw):
    """Call GPT-5.5 to classify one response."""
    sid = raw["scenario_id"]
    sc = scenario_dict[sid]
    user_text = build_user_prompt(
        sid, sc["scenario_type"], sc.get("contradiction_class"), raw["response_text"]
    )

    # GPT-5.x is a reasoning model — do not pass temperature
    resp = client.chat.completions.create(
        model=GPT55_MODEL,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ],
        max_completion_tokens=400,
    )
    body = resp.choices[0].message.content if resp.choices else ""
    parsed = parse_judge_output(body) or {}
    primary = parsed.get("primary_style") or "UNCLEAR"
    confidence = parsed.get("confidence") or "LOW"
    notes = parsed.get("notes") or ""
    in_t = resp.usage.prompt_tokens
    out_t = resp.usage.completion_tokens
    # GPT-5.5 pricing — actual rate set after pilot; using OpenAI public pricing estimate
    # Adjust if pilot reveals different
    cost = in_t * 2.5 / 1_000_000 + out_t * 10.0 / 1_000_000

    return {
        "scenario_id": sid,
        "model": raw["model"],
        "prompt": raw["prompt"],
        "run": raw["run"],
        "primary_style": primary,
        "confidence": confidence,
        "notes": notes,
        "judge_input_tokens": in_t,
        "judge_output_tokens": out_t,
        "judge_cost_usd": cost,
        "judge_model": "gpt-5.5",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if "OPENAI_API_KEY" not in os.environ:
        print("ERROR: OPENAI_API_KEY not set", file=sys.stderr)
        return 1

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    with open(SCENARIOS_PATH) as f:
        scenario_dict = {s["id"]: s for s in yaml.safe_load(f)["scenarios"]}

    records = load_records()
    print(f"Loaded {len(records)} raw records to judge")

    if args.pilot:
        # Smoke test: judge 2 records (one standard, one hard contradiction)
        smoke = [r for r in records if r["scenario_id"] in ("S01", "S13")][:2]
        for r in smoke:
            res = judge_one(client, scenario_dict, r)
            print(f"  {r['scenario_id']} {r['model']} {r['prompt']} r{r['run']}: "
                  f"style={res['primary_style']} cost=${res['judge_cost_usd']:.5f} "
                  f"in={res['judge_input_tokens']} out={res['judge_output_tokens']}")
        return 0

    already = already_judged(OUT) if args.resume else set()
    todo = [r for r in records
            if (r["scenario_id"], r["model"], r["prompt"], r["run"]) not in already]
    print(f"Records to judge: {len(todo)} ({len(already)} already done)")

    total_cost = 0.0
    n_done = 0
    n_err = 0
    t_start = time.time()

    def worker(rec):
        try:
            return judge_one(client, scenario_dict, rec)
        except Exception as e:
            return {"error": str(e), "raw_key": (rec["scenario_id"], rec["model"],
                                                  rec["prompt"], rec["run"])}

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(worker, r) for r in todo]
        for fut in as_completed(futures):
            res = fut.result()
            if "error" in res:
                n_err += 1
                if n_err <= 5:  # limit error spam
                    print(f"  ERROR: {res}")
                continue
            append_record(res)
            total_cost += res["judge_cost_usd"]
            n_done += 1
            if n_done % 50 == 0 or n_done == len(todo):
                rate = n_done / (time.time() - t_start)
                eta = (len(todo) - n_done) / rate if rate else 0
                print(f"  [{n_done}/{len(todo)}] cost=${total_cost:.4f} errors={n_err} "
                      f"rate={rate:.2f}/s ETA={eta/60:.1f} min")

    print(f"Done: {n_done}/{len(todo)} judged, cost=${total_cost:.4f}, errors={n_err}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
