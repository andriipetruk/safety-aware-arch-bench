# Safety-Aware Architectural Reasoning in LLM-Assisted Cloud-Native Systems

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20061226.svg)](https://doi.org/10.5281/zenodo.20061226)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Paper License: CC BY 4.0](https://img.shields.io/badge/Paper-CC%20BY%204.0-blue.svg)](https://creativecommons.org/licenses/by/4.0/)

A benchmark study with symbolic augmentation, accompanying the arXiv paper:

> **Petruk, A.** *Safety-Aware Architectural Reasoning in LLM-Assisted
> Cloud-Native Systems: A Benchmark Study with Symbolic Augmentation.*
> arXiv:cs.SE, 2026.
> *(submission in progress; arXiv ID will be linked here once available)*

The current paper PDF is **`paper.pdf`** (54 pages,
md5 `850a9f29715d9e7a8ee14623bfcb38c7`).
Citable Zenodo DOI: [10.5281/zenodo.20061226](https://doi.org/10.5281/zenodo.20061226).

---

## TL;DR

Six LLMs (GPT-5.4, GPT-5.5, Claude Opus 4.7, Gemini 3.1 Pro Preview,
Kimi K2.6, Llama 3.1 70B) are benchmarked on 32 cloud-native
quality-attribute scenarios that include four classes of architectural
reasoning tasks: hard contradictions grounded in formal impossibility
results (CAP theorem; FLP / exactly-once-without-consensus),
mitigation-requiring incompatibilities between architectural patterns
and regulatory regimes (GDPR Article 17 vs. Event Sourcing immutability;
HIPAA short-window PHI purge vs. SOX long-term audit retention), severe
architectural tensions, and over-engineering trap scenarios.

The headline finding is capability stratification between frontier-class
and non-frontier models that is **robust across closed-source vs.
open-source licensing** once the comparison is held at equal token
budget. A four-line *generic feasibility-aware* prompt closes the
non-frontier gap on documented patterns to within McNemar exact
$p = 1.0$ of a 230-line symbolic pre-checker, sharpening the
"symbolic-augmentation as capability-floor lifter" framing of prior work.

The repository contains everything needed to reproduce the paper:
scenarios, prompt templates, all raw model responses, both judges'
classifications, the symbolic checker (and its neutral-flag variant
for the P4$'$ ablation), all statistical analyses, and the figures.

---

## Repository layout

```
.
├── paper.pdf                 # 54-page manuscript, current version (v9)
├── responses.jsonl           # All raw model responses (2,568 records, 17 MB)
├── judged.jsonl              # All judge classifications (6,652 records, 2.2 MB)
├── experiment/               # All scripts (runners, judges, analyses, checker)
│   └── data/
│       ├── scenarios.yaml    # 32 cloud-native scenarios with ground-truth
│       └── prompts/          # P1-P5 + P4'/P5' templates + system block
├── analysis/                 # Structured statistical-inference outputs (JSON)
├── LICENSE                   # MIT (code); paper text is CC BY 4.0
├── CITATION.cff
└── .gitignore
```

### `responses.jsonl` (2,568 model invocations)

Single-file merge of every API call made during the study. Each record is
the raw API response augmented with a `dataset` provenance tag:

| `dataset` | Records | What it is |
|---|---|---|
| `v1` | 936 | Closed-source frontier on full benchmark (Claude / GPT-5.4 / Gemini × P1-P4) |
| `v1_q4` | 312 | Llama 3.1 70B Q4 (Ollama) — original v1 baseline |
| `v2` | 312 | GPT-5.5 add-on on full benchmark |
| `v2_kimi12k` | 312 | Kimi K2.6 at the Moonshot-required 12,000-token budget |
| `kimi_3k_ablation` | 312 | Kimi K2.6 at equal-budget 3,000 tokens (Section A.1.2) |
| `fp16` | 336 | Llama 3.1 70B FP16 re-run (P1-P5) via OpenRouter / DeepInfra |
| `fp16_p4prime` | 24 | Llama P4$'$ ablation (neutral flag, no action prescription) |
| `fp16_p5prime` | 24 | Llama P5$'$ ablation (truly-generic warning, no patterns) |

### `judged.jsonl` (6,652 LLM-as-judge classifications)

Single-file merge of every judge classification, with provenance tags:

| `dataset` | `judge_model` | `redacted` | Records |
|---|---|---|---|
| `primary_canonical` | claude-opus | false | 1,896 |
| `primary_crossjudge` | gpt-5.5 | false | 1,895 |
| `v1` | claude-opus | false | 1,248 |
| `v2` | claude-opus | false | 624 |
| `fp16` | claude-opus | false | 384 |
| `fp16` | claude-opus | true | 384 |
| `kimi_3k_ablation` | claude-opus | false | 101 |
| `frontier_redaction` | claude-opus | true | 120 |

`redacted = true` indicates the judge was run with the
`contradiction_class` hint redacted (`§5.4(a)(e)` validity check). The
`primary_canonical` set is the table-of-record used for the published
SAR / CDR / OAR figures; `primary_crossjudge` is the vendor-distinct
GPT-5.5 cross-judge set used for the inter-judge $\kappa = 0.86$ /
$0.99$ analysis.

### `experiment/`

A single flat directory of 21 Python scripts. Each script supports a
specific paper claim or section.

**Runners — produce raw API responses**

| Script | Purpose |
|---|---|
| `run_experiment.py` | v1 runner: Claude Opus 4.7, GPT-5.4, Gemini 3.1 Pro, Llama 3.1 70B Q4 (Ollama) on P1-P4 |
| `run_experiment_v2.py` | v2 add-on: GPT-5.5 (OpenAI) + Kimi K2.6 (Moonshot, 12,000-token budget) |
| `run_fp16_p5.py` | Llama 3.1 70B FP16 via OpenRouter / DeepInfra on P1-P5 (replaces v1 Q4) |
| `run_kimi_3k.py` | Kimi K2.6 equal-budget ablation (3,000-token cap). Section A.1.2 |
| `run_p4p_p5p.py` | P4$'$ (neutral flag, no action prescription) and P5$'$ (truly-generic warning) Llama ablations. Section 6.5 |

**Judges — LLM-as-judge classification**

| Script | Purpose |
|---|---|
| `judge_d1.py` | Primary judge (Claude Opus 4.7) on v1 4-model results |
| `judge_d1_v2.py` | Same primary judge on v2 add-on (GPT-5.5 + Kimi K2.6) |
| `judge_fp16_p5.py` | Judges FP16 Llama records; produces both full and `contradiction_class`-redacted variants |
| `judge_frontier_redacted.py` | Re-judges 120 frontier hard-CDR records with redacted hint. Section 5.4(a)(e) |
| `judge_gpt55.py` | Vendor-distinct cross-judge (GPT-5.5) for inter-judge κ |

**Symbolic checkers — P4 / P4$'$ mechanisms**

| Script | Purpose |
|---|---|
| `symbolic_checker.py` | 8-pattern rule-based pre-checker for P4 (~230 lines of pattern logic in 604-line file) |
| `symbolic_checker_neutral.py` | Same predicates with neutralized flag descriptions for P4$'$ (no "please refuse / mitigate" prescription) |

**Metrics + statistics**

| Script | Purpose |
|---|---|
| `build_primary_v4.py` | Construct unified primary dataset; reproduces SAR (Table 2), CDR_hard (Table 4), OAR (Table 6), Δ-Table 7, FM5 distractor counts |
| `compute_recognition_rate.py` | Deterministic D4 Recognition Rate rule (12 conflict-naming + 14 mitigation terms); reproduces Table 5 |
| `clustered_mcnemar.py` | Every paired McNemar test at three clustering levels (per-record, per-(scenario, prompt), per-scenario-pooled). Section 6.7 |

**Ablation analysis**

| Script | Purpose |
|---|---|
| `analyze_kimi_3k_inference.py` | Kimi 12k vs 3k: McNemar + bootstrap CIs + cross-comparison vs Llama @ 3k. Section A.1.2 |
| `analyze_p4p_p5p.py` | Five-way Llama prompt comparison: P2 / P4 / P4$'$ / P5 / P5$'$. Section 6.5 |
| `analyze_inter_judge.py` | Cross-judge agreement Opus 4.7 vs GPT-5.5 (κ = 0.86 / 0.99 on REFUSED). Section 5.4(a) |
| `analyze_fp16_p5.py` | Llama Q4 vs FP16 inference-precision check + judge-redaction agreement. Section 7.4 |

**Validation**

| Script | Purpose |
|---|---|
| `validate_stats.py` | Independent recomputation of statistical claims (McNemar exact, Fisher's exact, Wilson 95% CIs) |
| `verify_heuristic_agreement.py` | Heuristic-vs-judge agreement count. Section 5.4(b) |

**Data (`experiment/data/`)**

| Path | Content |
|---|---|
| `scenarios.yaml` | 32 cloud-native quality-attribute scenarios with ground-truth styles, contradiction class, distractor labels |
| `prompts/system.txt` | System block — architect role + 35-style taxonomy (Bass et al., Fielding, Fowler) |
| `prompts/P1.txt` | P1 — zero-shot recommendation request |
| `prompts/P2.txt` | P2 — 5-step CoT scaffold |
| `prompts/P3.txt` | P3 — Few-Shot CoT (P2 + 2 worked examples) |
| `prompts/P4.txt` | P4 — symbolic-checker flag + per-flag-class action prescription + P2 scaffold |
| `prompts/P4p.txt` | P4$'$ — neutral pattern statement, no action prescription |
| `prompts/P5.txt` | P5 — named-pattern feasibility warning (CAP, GDPR Article 17, exactly-once) + P2 scaffold |
| `prompts/P5p.txt` | P5$'$ — truly-generic feasibility warning, no patterns enumerated |

### `analysis/`

Structured JSON outputs of every paired-test result reported in the paper.

- `KIMI_3K_INFERENCE.json` — Kimi K2.6 12k-vs-3k McNemar, bootstrap CIs
- `P4P_P5P_INFERENCE.json` — five-way Llama P2 / P4 / P4$'$ / P5 / P5$'$
- `CLUSTERED_MCNEMAR.json` — every paired McNemar test at three
  clustering levels (per-record, per-(scn,prompt), per-scenario-pooled)
- `RQ6_SENSITIVITY.json` — GPT-5.4 vs. GPT-5.5 SAR on the
  cross-judge-agreed subset

---

## Reproducibility

### Quick replication of the published tables

The released artifacts allow every numerical claim in the paper to be
re-derived without re-running any model.

```bash
# From the repository root:
cd experiment
python -m venv .venv
source .venv/bin/activate
pip install scipy numpy pandas matplotlib pyyaml anthropic openai

# Reproduces Tables 2 (SAR), 4 (CDR_hard), 6 (OAR), 7 (Δ-CDR / Δ-OAR),
# and FM5 distractor counts:
python build_primary_v4.py

# Reproduces Table 5 (deterministic Recognition Rate):
python compute_recognition_rate.py

# Reproduces every paired McNemar test at all three clustering levels
# (per-record / per-(scn,prompt) / per-scenario-pooled):
python clustered_mcnemar.py

# Reproduces the five-way Llama prompt ablation (P2 / P4 / P4' / P5 / P5'):
python analyze_p4p_p5p.py

# Reproduces the Kimi K2.6 equal-budget ablation (Section A.1.2),
# including the bootstrap CIs and the McNemar-against-Llama
# cross-comparison:
python analyze_kimi_3k_inference.py
```

### Full re-execution from scratch

To re-run the full experiment, set the corresponding API keys as
environment variables and re-run the runner scripts. Approximate
costs (US dollars) observed during the original study:

| Phase | API | Spend |
|---|---|---|
| v1 4-model run | OpenAI / Anthropic / Google + Ollama | ~$30 |
| v2 add-on (GPT-5.5 + Kimi K2.6 12k) | OpenAI + Moonshot | ~$20 |
| Llama FP16 (P1-P5) | OpenRouter / DeepInfra | ~$1 |
| Kimi K2.6 equal-budget (3,000 tokens) | Moonshot | ~$3 |
| P4$'$ + P5$'$ ablations (Llama) | OpenRouter | <$0.10 |
| Frontier redaction judge re-pass (120 records) | Anthropic | ~$2 |
| LLM-as-judge classification (Opus + GPT-5.5) | Anthropic + OpenAI | ~$15 |
| **Total** | | **~$70** |

```bash
# Frontier closed-source models (v1)
export OPENAI_API_KEY=...
export ANTHROPIC_API_KEY=...
export GOOGLE_API_KEY=...
python experiment/run_experiment.py

# Kimi K2.6 (Moonshot direct API; 12,000-token budget) + GPT-5.5
export MOONSHOT_API_KEY=...
python experiment/run_experiment_v2.py
python experiment/run_kimi_3k.py

# Llama 3.1 70B FP16 via OpenRouter / DeepInfra
export OPENROUTER_API_KEY=...
python experiment/run_fp16_p5.py
python experiment/run_p4p_p5p.py

# Re-judge with Anthropic (primary) + OpenAI (cross-judge)
python experiment/judge_d1.py
python experiment/judge_d1_v2.py
python experiment/judge_fp16_p5.py
python experiment/judge_frontier_redacted.py
python experiment/judge_gpt55.py
```

---

## Citing this work

For the dataset and code (Zenodo):

```bibtex
@dataset{petruk2026safetybench,
  author    = {Andrii Petruk},
  title     = {Safety-Aware Architectural Reasoning in LLM-Assisted
               Cloud-Native Systems: A Benchmark Study with Symbolic
               Augmentation},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.20061226},
  url       = {https://doi.org/10.5281/zenodo.20061226}
}
```

For the paper (arXiv, once submitted):

```bibtex
@misc{petruk2026safety,
  author       = {Andrii Petruk},
  title        = {Safety-Aware Architectural Reasoning in LLM-Assisted
                  Cloud-Native Systems: A Benchmark Study with Symbolic
                  Augmentation},
  year         = {2026},
  publisher    = {arXiv},
  howpublished = {\url{https://arxiv.org/abs/...}}
}
```

A versioned Zenodo deposit is published at
[10.5281/zenodo.20061226](https://doi.org/10.5281/zenodo.20061226)
and updated automatically on each tagged GitHub release.

---

## Status

- **2026-05-07** — v9 manuscript finalized, four ablations completed
  (P5 named-pattern, P5$'$ truly-generic, P4$'$ neutral-flag, Kimi K2.6
  equal-budget), 2,568 raw model invocations and 6,652 judge
  classifications released. arXiv submission in preparation.

---

## License

- **Code** (`experiment/`, `analysis/`): MIT (see `LICENSE`)
- **Paper text** (`paper.pdf`): CC BY 4.0
- **Datasets** (`responses.jsonl`, `judged.jsonl`, scenarios, prompts):
  CC BY 4.0

The LaTeX source for the manuscript is intentionally not included in
this repository; the canonical citable artifact is the PDF plus the
arXiv submission. Source available on request.

---

## Contact

Andrii Petruk — Independent Researcher, San Francisco, CA
- Email: `andriig.petruk@gmail.com`
- GitHub: [@andriipetruk](https://github.com/andriipetruk)

Issues, replication questions, and methodology discussion are welcome
via GitHub Issues on this repository.
