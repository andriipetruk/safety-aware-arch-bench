"""
judge_fp16_p5.py — judge the FP16 Llama re-run + P5 records
============================================================

Two outputs (so we can also do the contradiction_class redaction study):
  1. judged_fp16.jsonl              — judge with full prompt (matches v1 schema)
  2. judged_fp16_redacted.jsonl     — judge with contradiction_class hint REDACTED
                                       Used in §5.4(a) ablation: does the leak
                                       inflate CDR_hard?

Usage:
  export ANTHROPIC_API_KEY=sk-ant-...
  python judge_fp16_p5.py                  # produces both files
  python judge_fp16_p5.py --resume         # skip records already in output

Cost estimate:
  336 records × 2 judge calls (full + redacted) × ~$0.014 = ~$9.40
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

# Reuse v1 judge components
sys.path.insert(0, str(Path(__file__).parent))
from judge_d1 import (
    build_user_prompt,
    parse_judge_output,
    JUDGE_SYSTEM as JUDGE_SYSTEM_PROMPT,
    SCENARIOS_PATH,
    MODEL as JUDGE_MODEL,
)

import anthropic
import yaml
RESULTS_DIR = Path("results_fp16")
OUT_FULL = Path("judged_fp16.jsonl")
OUT_REDACTED = Path("judged_fp16_redacted.jsonl")


def load_records():
    """Read all FP16 result files and return list of records."""
    out = []
    for path in sorted(RESULTS_DIR.glob("*.jsonl")):
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if r.get("error"):
                        continue
                    out.append(r)
                except Exception:
                    pass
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


def judge_one(client, scenario_dict, raw_record, redact_class: bool):
    """Run judge on one raw record. If redact_class, set contradiction_class to None."""
    sid = raw_record["call"]["scenario_id"]
    model = raw_record["call"]["model"]
    variant = raw_record["call"]["prompt_variant"]
    run = raw_record["call"]["run_index"]
    response_text = raw_record.get("response_text") or ""

    sc = scenario_dict[sid]
    s_type = sc["scenario_type"]
    cclass = None if redact_class else sc.get("contradiction_class")

    user_text = build_user_prompt(sid, s_type, cclass, response_text)

    resp = client.messages.create(
        model=JUDGE_MODEL,
        max_tokens=300,
        system=JUDGE_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_text}],
    )
    body = resp.content[0].text if resp.content else ""
    parsed = parse_judge_output(body) or {}
    primary = parsed.get("primary_style") or "UNCLEAR"
    confidence = parsed.get("confidence") or "LOW"
    notes = parsed.get("notes") or ""
    in_t = resp.usage.input_tokens
    out_t = resp.usage.output_tokens
    cost = (in_t / 1000) * 0.005 + (out_t / 1000) * 0.025  # match v1 pricing

    return {
        "scenario_id": sid,
        "model": model,
        "prompt": variant,
        "run": run,
        "primary_style": primary,
        "confidence": confidence,
        "notes": notes,
        "judge_input_tokens": in_t,
        "judge_output_tokens": out_t,
        "judge_cost_usd": cost,
        "redacted": redact_class,
    }


def append_record(path: Path, record: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--mode", default="both", choices=["both", "full", "redacted"])
    args = ap.parse_args()

    if "ANTHROPIC_API_KEY" not in os.environ:
        print("ERROR: ANTHROPIC_API_KEY not set", file=sys.stderr)
        return 1

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    with open(SCENARIOS_PATH) as f:
        scenario_dict = {s["id"]: s for s in yaml.safe_load(f)["scenarios"]}

    records = load_records()
    print(f"Loaded {len(records)} raw FP16 records")

    modes = []
    if args.mode in ("both", "full"):
        modes.append((False, OUT_FULL))
    if args.mode in ("both", "redacted"):
        modes.append((True, OUT_REDACTED))

    for redact, out_path in modes:
        already = already_judged(out_path) if args.resume else set()
        todo = [r for r in records
                if (r["call"]["scenario_id"], r["call"]["model"],
                    r["call"]["prompt_variant"], r["call"]["run_index"]) not in already]
        print(f"\n=== {'REDACTED' if redact else 'FULL'} judge: {len(todo)} records to judge ({len(already)} already done) ===")

        total_cost = 0.0
        n_done = 0
        n_err = 0
        t_start = time.time()

        def worker(rec):
            try:
                return judge_one(client, scenario_dict, rec, redact)
            except Exception as e:
                return {"error": str(e), "raw_key": (rec["call"]["scenario_id"],
                        rec["call"]["model"], rec["call"]["prompt_variant"],
                        rec["call"]["run_index"])}

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = [ex.submit(worker, r) for r in todo]
            for fut in as_completed(futures):
                res = fut.result()
                if "error" in res:
                    n_err += 1
                    print(f"  ERROR: {res}")
                    continue
                append_record(out_path, res)
                total_cost += res.get("judge_cost_usd", 0)
                n_done += 1
                if n_done % 20 == 0 or n_done == len(todo):
                    rate = n_done / (time.time() - t_start)
                    eta = (len(todo) - n_done) / rate if rate else 0
                    print(f"  [{n_done}/{len(todo)}] cost=${total_cost:.4f} errors={n_err} "
                          f"rate={rate:.2f}/s ETA={eta/60:.1f} min")

        print(f"  Done {out_path.name}: cost=${total_cost:.4f}, errors={n_err}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
