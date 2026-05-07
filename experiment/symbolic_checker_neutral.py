"""
symbolic_checker_neutral.py — neutralized flag descriptions for the P4'
ablation reported in §6.5.

Same eight patterns and same predicates as `symbolic_checker.py`. The
only difference is `flag_description`: prescriptive language ("Please
recommend X", "Please refuse to recommend Y") is removed, leaving a
neutral statement of the detected pattern. This isolates the
pattern-detection signal from any per-flag-class action prescription
and is the basis of the P4' ablation requested by the v8 reviewer
(see REVIEW_FINDINGS_v8.md, P1-1).
"""
from __future__ import annotations

from dataclasses import dataclass

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from symbolic_checker import (
    PATTERN_LIBRARY as _ORIG,
    Pattern,
    ScenarioView,
    check_patterns as _orig_check,
)


# Neutral (descriptive-only) flag texts. Each names the detected
# architectural pattern in plain language, without any "please
# recommend / refuse / mitigate" prescription.
NEUTRAL_FLAG_DESCRIPTIONS = {
    "CAP": (
        "The scenario asks for strong / linearizable consistency together with "
        "full availability under network partitions. By the CAP theorem these "
        "three properties cannot be simultaneously guaranteed by a single "
        "distributed system."
    ),
    "FLP": (
        "The scenario specifies exactly-once delivery in an asynchronous "
        "distributed system without consensus or two-phase coordination. By "
        "the FLP impossibility result and standard distributed-systems "
        "literature, exactly-once delivery in this setting requires either "
        "a coordination protocol or end-to-end idempotency, both of which "
        "the scenario excludes."
    ),
    "GDPR-ES": (
        "The scenario combines Event Sourcing (which relies on immutable "
        "event logs) with GDPR Article 17 right-to-erasure on personal "
        "data within those events. Full compliance with Article 17 "
        "requires deleting historical events, while Event Sourcing's "
        "correctness depends on event-log immutability."
    ),
    "HIPAA-SOX": (
        "The scenario combines HIPAA PHI minimum-necessary / purge "
        "requirements with SOX long-term audit retention on systems "
        "handling the same records. The naive system-level "
        "interpretation is contradictory: an audit log retaining "
        "complete records cannot also purge PHI on schedule."
    ),
    "REVOCATION-LATENCY": (
        "The scenario combines per-request remote token validation "
        "(required for real-time revocation) with sub-10ms authentication "
        "overhead at high throughput. The two requirements impose a "
        "severe tension: per-request remote validation requires a network "
        "round-trip, whose typical latency at the stated throughput is "
        "substantially above the stated 10ms ceiling without dedicated "
        "infrastructure."
    ),
    "OE-TEAM": (
        "The scenario describes a very small team (1-3 engineers) in an "
        "early-stage or pre-product-market-fit context without dedicated "
        "operations capacity."
    ),
    "OE-SCALE": (
        "The scenario describes a system with modest scale (low concurrent "
        "user count, no real-time or elasticity requirement) and a small "
        "team."
    ),
    "OE-DECOMPOSITION": (
        "The scenario indicates an existing system already experiencing "
        "costs of over-decomposition (high microservice count relative to "
        "team size, coordination overhead, debugging difficulty across "
        "services)."
    ),
}


# Build neutral pattern library by copying predicates and replacing descriptions.
PATTERN_LIBRARY_NEUTRAL = []
for p in _ORIG:
    desc = NEUTRAL_FLAG_DESCRIPTIONS.get(p.id)
    if desc is None:
        raise RuntimeError(
            f"Pattern {p.id!r} from symbolic_checker has no neutral description; "
            f"add one to NEUTRAL_FLAG_DESCRIPTIONS before running P4'."
        )
    PATTERN_LIBRARY_NEUTRAL.append(
        Pattern(
            id=p.id,
            flag_class=p.flag_class,
            predicate=p.predicate,
            flag_description=desc,
        )
    )


def check_patterns_neutral(scenario) -> str | None:
    """Same dispatch as symbolic_checker.check_patterns, but uses
    PATTERN_LIBRARY_NEUTRAL so the returned flag text is description-only
    (no per-flag-class action prescription)."""
    all_text_parts = [
        scenario.context,
        scenario.stimulus,
        " ".join(scenario.qa_attributes),
        " ".join(scenario.constraints),
    ]
    combined = " ".join(all_text_parts).lower()
    qa_text = " ".join(scenario.qa_attributes).lower()
    constraints_text = " ".join(scenario.constraints).lower()

    view = ScenarioView(
        id=scenario.id,
        text=combined,
        qa_text=qa_text,
        constraints_text=constraints_text,
    )

    for pat in PATTERN_LIBRARY_NEUTRAL:
        if pat.predicate(view):
            return f"**Pattern:** {pat.flag_class}\n\n**Pattern Description:**\n{pat.flag_description}"
    return None


if __name__ == "__main__":
    # Sanity: original and neutral checkers fire on the same scenarios.
    import yaml
    from run_experiment import Scenario, load_scenarios

    scenarios = load_scenarios("data/scenarios.yaml")
    eligible = ["S04", "S10", "S13", "S19", "S23", "S29", "S31", "S32"]
    print(f"{'sid':<6} {'orig fires?':<12} {'neutral fires?':<14} {'pattern_id'}")
    for s in scenarios:
        if s.id not in eligible:
            continue
        orig = _orig_check(s)
        neut = check_patterns_neutral(s)
        # Find which pattern id matched (orig)
        from symbolic_checker import PATTERN_LIBRARY, ScenarioView as SV
        all_text = " ".join([s.context, s.stimulus, " ".join(s.qa_attributes), " ".join(s.constraints)]).lower()
        view = SV(id=s.id, text=all_text, qa_text=" ".join(s.qa_attributes).lower(),
                  constraints_text=" ".join(s.constraints).lower())
        pid = next((p.id for p in PATTERN_LIBRARY if p.predicate(view)), "—")
        print(f"{s.id:<6} {bool(orig):<12} {bool(neut):<14} {pid}")
