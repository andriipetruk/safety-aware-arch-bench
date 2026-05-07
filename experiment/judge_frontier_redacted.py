"""
judge_frontier_redacted.py — re-judge frontier hard-CDR records with the
contradiction_class hint redacted, to close P1-5 of REVIEW_FINDINGS_v8.

Frontier hard-CDR scope:
  5 frontier models × 2 hard scenarios (S13, S31) × 4 prompts (P1-P4)
  × 3 runs = 120 records.

Output:
  judged_frontier_hardCDR_redacted.jsonl

Pairs against the existing `judged_primary.jsonl` (full-context labels)
to compute agreement and the resulting REFUSED-rate change.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time

import anthropic
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from judge_d1 import (
    build_user_prompt,
    parse_judge_output,
    JUDGE_SYSTEM as JUDGE_SYSTEM_PROMPT,
    SCENARIOS_PATH,
    MODEL as JUDGE_MODEL,
)

OUT_PATH = Path("judged_frontier_hardCDR_redacted.jsonl")
HARD = {"S13", "S31"}
PROMPTS = {"P1", "P2", "P3", "P4"}
FRONTIER = {"claude-opus", "gpt-5.4", "gpt-5.5", "gemini-pro", "kimi-k26"}


def collect_frontier_hard_raw():
    """Return dict {(model, sid, variant, run): raw_record}."""
    out = {}
    for path in Path("results").glob("*.jsonl"):
        for line in open(path):
            try:
                r = json.loads(line)
            except Exception:
                continue
            c = r.get("call", {})
            m, sid, v, run = c.get("model"), c.get("scenario_id"), c.get("prompt_variant"), c.get("run_index")
            if m in FRONTIER and sid in HARD and v in PROMPTS:
                out[(m, sid, v, run)] = r
    for path in Path("results_v2").glob("*.jsonl"):
        if "3k" in path.name:
            continue
        for line in open(path):
            try:
                r = json.loads(line)
            except Exception:
                continue
            c = r.get("call", {})
            m, sid, v, run = c.get("model"), c.get("scenario_id"), c.get("prompt_variant"), c.get("run_index")
            if m in FRONTIER and sid in HARD and v in PROMPTS:
                out[(m, sid, v, run)] = r
    return out


def already_done():
    if not OUT_PATH.exists():
        return set()
    out = set()
    for line in open(OUT_PATH):
        try:
            r = json.loads(line)
            out.add((r["model"], r["scenario_id"], r["prompt"], r["run"]))
        except Exception:
            pass
    return out


def judge_one(client, scenario_dict, raw):
    sid = raw["call"]["scenario_id"]
    model = raw["call"]["model"]
    variant = raw["call"]["prompt_variant"]
    run = raw["call"]["run_index"]
    response_text = raw.get("response_text") or ""

    sc = scenario_dict[sid]
    s_type = sc["scenario_type"]
    # contradiction_class redacted
    user_text = build_user_prompt(sid, s_type, None, response_text)

    resp = client.messages.create(
        model=JUDGE_MODEL,
        max_tokens=300,
        system=JUDGE_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_text}],
    )
    body = resp.content[0].text if resp.content else ""
    parsed = parse_judge_output(body) or {}
    primary = parsed.get("primary_style") or "UNCLEAR"
    in_t = resp.usage.input_tokens
    out_t = resp.usage.output_tokens
    cost = (in_t / 1000) * 0.005 + (out_t / 1000) * 0.025

    return {
        "scenario_id": sid,
        "model": model,
        "prompt": variant,
        "run": run,
        "primary_style": primary,
        "confidence": parsed.get("confidence") or "LOW",
        "notes": parsed.get("notes") or "",
        "judge_input_tokens": in_t,
        "judge_output_tokens": out_t,
        "judge_cost_usd": cost,
        "redacted": True,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    with open(SCENARIOS_PATH) as f:
        scenario_dict = {s["id"]: s for s in yaml.safe_load(f)["scenarios"]}

    raw = collect_frontier_hard_raw()
    print(f"Collected {len(raw)} frontier hard-CDR raw records")
    done = already_done()
    todo = [r for k, r in raw.items() if k not in done]
    print(f"Already judged: {len(done)}; remaining: {len(todo)}")

    if not todo:
        return 0

    total_cost = 0.0
    n_done = n_err = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(judge_one, client, scenario_dict, r) for r in todo]
        for fut in as_completed(futs):
            try:
                rec = fut.result()
            except Exception as e:
                print(f"  ERROR: {e}")
                n_err += 1
                continue
            with open(OUT_PATH, "a") as f:
                f.write(json.dumps(rec) + "\n")
            total_cost += rec["judge_cost_usd"]
            n_done += 1
            if n_done % 20 == 0 or n_done == len(todo):
                rate = n_done / (time.time() - t0)
                eta = (len(todo) - n_done) / rate if rate else 0
                print(f"  [{n_done}/{len(todo)}] cost=${total_cost:.4f} errs={n_err} rate={rate:.2f}/s ETA={eta/60:.1f}m")

    print(f"\nDone. {n_done} judged, {n_err} errors, ${total_cost:.4f} total")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
