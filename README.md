# PEITHO: A Cognitive Agent with LLMs for Sentiment Classification and Interpretability in Social Media Sarcasm

Peitho (formerly HERMES) is a cognitive appraisal agent for sentiment classification grounded in Scherer's Component Process Model (CPM). It implements Theory-Driven Chain-of-Thought (TD-CoT) reasoning via a multi-stage pipeline built with LangGraph and Llama 4 Scout (via Groq).

This repository contains the **TASS 2019 PE (Spanish)** version of Peitho. The English version (SemEval-2017, SemEval-2018 and TweetEval) lives in [Peitho](https://github.com/Jeylop1313/Peitho).

## Architecture

Peitho processes each tweet through 4 sequential Stimulus Evaluation Checks (SECs), followed by a convergence node that produces the final sentiment label:

```
Relevance ⇄ Tools → Implication → Coping → Normative → Convergence → END
```

Each SEC analyzes a different dimension of cognitive appraisal as defined by CPM:

- **SEC 1 — Relevance**: Novelty, familiarity, intrinsic pleasantness, goal relevance. Has access to web search tools for context verification.
- **SEC 2 — Implication**: Causal attribution, goal conduciveness, discrepancy from expectation, urgency.
- **SEC 3 — Coping**: Control, power, adjustment potential.
- **SEC 4 — Normative**: Internal and external standards, self-positioning.
- **Convergence**: Integrates the 4 SEC outputs into a final sentiment label (P / N / NEU / NONE).

## Benchmark

- **Dataset**: TASS 2019, Peru subset (train partition, 966 tweets; labels P, N, NEU, NONE)
- **Primary metrics**: AvgRec, Macro-F1
- **Secondary metrics**: F1^PN, Accuracy, Micro-F1
- **Model**: Llama 4 Scout via Groq API

## Results

| System | Tweets | AvgRec | Macro-F1 | F1^PN | Accuracy |
|---|---|---|---|---|---|
| Peitho (4 SECs + Convergence) | 964 | 0.4778 | 0.3406 | 0.6028 | 0.4326 |
| Zero-shot baseline | 966 | 0.5001 | 0.3730 | 0.6334 | 0.4482 |
| CoT baseline | 966 | 0.5138 | 0.4044 | 0.6334 | 0.4648 |

Two tweets were skipped by Peitho after repeated API failures. The predictions and metric reports (per-class metrics, confusion matrices) are deposited in Zenodo with restricted access; `benchmarks.py` and `res_ablation_tass2019PE.py` regenerate the full diagnostic reports from the predictions.
### Reasoning evaluation (TASS 2019 PE, 40 comments, 40 participants)

Similarity between Peitho's summarized SEC traces and the human traces written under the same protocol (cosine similarity, `paraphrase-multilingual-mpnet-base-v2`; comment as unit of analysis, n = 40; paired t-test; TOST equivalence with margin dz = ±0.5). Code: `reasoning_evaluation/`.

| SEC | Peitho-Human | Human-Human | p |
|---|---|---|---|
| Relevance | 0.582 ± 0.082 | 0.574 ± 0.107 | 0.607 |
| Implication | 0.551 ± 0.102 | 0.547 ± 0.119 | 0.789 |
| Coping | 0.527 ± 0.097 | 0.531 ± 0.098 | 0.754 |
| Normative | 0.488 ± 0.105 | 0.495 ± 0.123 | 0.681 |
| **Global** | **0.537 ± 0.068** | **0.537 ± 0.085** | **0.985** |

Global: t(39) = 0.019; equivalent within the margin (TOST p = 0.002; 90% CI of the difference [−0.018, 0.018]).

Discriminative capacity of the metric (Peitho-Human vs Human-Human by correspondence level): equivalence appears only when traces share comment and SEC.

| Level | Peitho-Human | Human-Human | p |
|---|---|---|---|
| 1. Same comment, same SEC | 0.537 | 0.537 | 0.985 |
| 2. Same comment, different SEC | 0.498 | 0.474 | 0.021 |
| 3. Different comment, same SEC | 0.380 | 0.420 | < 0.001 |
| 4. Different comment, different SEC | 0.354 | 0.380 | < 0.001 |

Taken together with the classification results, Peitho reasons as close to humans as humans do to each other, yet does not classify better than zero-shot or CoT on the same base model.


## Project Structure

```
requirements.txt                      # Exact package versions used for the reported results
pyproject.toml                        # Project metadata and minimum dependencies
langgraph.json                        # LangGraph Studio configuration
.env.example                          # Template for API keys
src/
├── peitho/
│   ├── Graph.py                      # LangGraph pipeline (4 SECs + Convergence)
│   ├── State.py                      # Agent state and convergence output schema
│   ├── configuration.py              # Runtime configuration
│   ├── paths.py                      # Where results are stored (results/classification/)
│   ├── relevance.py                  # SEC 1 prompt
│   ├── implications.py               # SEC 2 prompt
│   ├── coping.py                     # SEC 3 prompt
│   ├── normative.py                  # SEC 4 prompt
│   ├── converge_tass2019PE.py        # Convergence prompt (P / N / NEU / NONE)
│   ├── tools.py                      # Tavily search tools (SEC 1 only)
│   ├── utils.py                      # Model initialization
│   ├── batch_runner.py               # Batch evaluation with checkpointing and retry
│   ├── benchmarks.py                 # Metrics and error diagnostics for the full pipeline
│   ├── ablation.py                   # Zero-shot and CoT baselines (no CPM pipeline)
│   ├── res_ablation_tass2019PE.py    # Metrics, error diagnostics and comparison for the baselines
│   └── TASS2019_country_PE_train.xml # TASS 2019 Peru dataset (not tracked; obtain it from the TASS organizers)
results/                              # Not tracked by git; outputs are deposited in Zenodo
└── classification/
    ├── raw/                              # Raw JSON outputs (not tracked by git)
    ├── diagnostics_output_tass2019PE/    # Full-pipeline reports
    └── diagnostics_ablation_tass2019PE/  # Baseline reports (zero_shot/, cot/ and comparison.md)
reasoning_evaluation/                 # Reasoning evaluation (see reasoning_evaluation/README.md)
```

## Getting Started

### 1. Clone and install

Python 3.13 was used to produce the reported results.

```bash
git clone https://github.com/Jeylop1313/Peitho-reasoning-eval.git
cd Peitho-reasoning-eval
python -m venv .venv
```

Activate the environment (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` on macOS/Linux), then install the exact versions and the package:

```bash
pip install -r requirements.txt
pip install -e .
```

### 2. Set up API keys

```bash
cp .env.example .env
```

Edit `.env` and add:

```
GROQ_API_KEY=your-groq-api-key
TAVILY_API_KEY=your-tavily-api-key
```

### 3. Run interactively (LangGraph Studio)

From the repository root:

```bash
langgraph dev
```

### 4. Run the batch evaluation

The dataset path is relative to `src/`, so run the scripts from that folder:

```bash
cd src
python -m peitho.batch_runner
```

Writes `results/classification/raw/results_tass2019PE.json` (the folder is created automatically). Supports checkpointing: if interrupted, re-running the same command resumes from where it left off.

### 5. Generate diagnostics

```bash
python -m peitho.benchmarks
```

Reads the raw results from `results/classification/raw/` and produces `results/classification/diagnostics_output_tass2019PE/` with the metrics summary, confusion matrix, error traces and per-pattern error files.

### 6. Run and evaluate the baselines

```bash
python -m peitho.ablation
python -m peitho.res_ablation_tass2019PE
```

Set `TECHNIQUE` (`"zero_shot"` or `"cot"`) at the top of `ablation.py` and run it once per technique; each run writes its JSON to `results/classification/raw/`. `res_ablation_tass2019PE.py` then writes `results/classification/diagnostics_ablation_tass2019PE/` with one report per technique and `comparison.md`.

On Windows, if the console cannot display some characters (for example `→`), set `PYTHONIOENCODING=utf-8` before running the scripts.

## Reproducibility

Settings used to produce the results reported in the paper.

**Environment**
- Python 3.13.2 with the package versions in `requirements.txt`.
- In that file, `grpcio` and `protobuf` are set to versions compatible with `langgraph-api`; they are used only by LangGraph Studio and do not affect the pipeline or the baselines.

**Model**
- `meta-llama/llama-4-scout-17b-16e-instruct`, served through the Groq API.
- Temperature 0 in every call.
- Maximum output tokens: 2048 per call in Peitho (SEC nodes and convergence); 1024 in the baselines.

**Peitho pipeline**
- All prompts are in Spanish, like the dataset, and the avatar passed to every SEC is "Usuario hispanohablante de Twitter, Perú".
- Each SEC node runs a two-phase loop: phase 0 is exploratory reasoning; phase 1 forces the node to commit to a text output without tools.
- Only SEC 1 (Relevance) has tools: Tavily web search, `search_depth="basic"`, at most 3 results per query (`max_search_results` in `configuration.py`).
- The convergence node returns the label through a structured tool call (`ConvergenceInfo`). The prompt and label set are selected with `convergence_variant`; the only variant, and the default, is `tass2019PE`.
- Output: `results/classification/raw/results_tass2019PE.json`, one record per tweet with the four SEC traces, the convergence reasoning and label, loop counts, time and token usage.

**Baselines (`ablation.py`)**
- One model call per tweet, no tools, no CPM pipeline.
- Zero-shot: task description and output format only.
- CoT: the zero-shot prompt plus "Pensemos paso a paso." No reasoning steps are prescribed.
- Select the condition and dataset with the `TECHNIQUE` and `DATASET` constants at the top of the file.

**Failures and retries**
- API calls are retried up to 3 times with exponential backoff on rate limits (429) and server errors (5xx).
- A tweet that still fails is stored without a label (`convergence` is empty) and is reported as skipped by `benchmarks.py`.

**Run dates**
- TASS 2019 PE: Peitho, zero-shot and CoT, May 2026.

**Determinism**
- Temperature 0 does not guarantee identical outputs from a hosted model, and Tavily results depend on the date of the search. Re-running the pipeline can therefore produce small differences; the predictions deposited in Zenodo are the reference results.

**Reports**
- The published reports were produced by an earlier version of `benchmarks.py` and `res_ablation_tass2019PE.py` with Spanish headings. The current scripts write the same content (metrics, counts and traces) with English headings, matching the English version of Peitho. The model-written traces inside the reports are in Spanish, as produced by the model.

## Key Features

- **Theory-Driven CoT**: Each SEC implements a specific cognitive appraisal dimension from Scherer's CPM, constraining the LLM's reasoning toward theoretically meaningful dimensions.
- **Checkpointing**: Batch runner saves progress after each tweet. Resume by re-running the same command.
- **Retry with backoff**: Exponential backoff on rate limits (429) and server errors (5xx).
- **Token tracking**: Accumulated across all nodes and loops via LangGraph reducers.
- **Error diagnostics**: Per-pattern error files with full SEC traces for qualitative analysis.

## Naming note

Peitho was originally developed under the name **HERMES**, and the experiments reported in the paper were run with that name. For this reason:

- The agent prompts (`relevance.py`, `implications.py`, `coping.py`, `normative.py` and `converge_tass2019PE.py`) still address the model as "HERMES". They are kept unchanged so that the code matches exactly what produced the reported results.
- The model-generated reasoning traces in `results/classification/diagnostics_output_tass2019PE/` (`correct_all.md` and the `errors_*.md` files) also refer to the agent as "HERMES", because that is what the model actually wrote.

Everywhere else (documentation, package name, script headers and report titles) the project is called Peitho.

## License

MIT. See `LICENSE`. The project started from LangChain's data-enrichment template, whose copyright notice is kept in the license file.

## Author

Yeison López — Psychology undergraduate at Universidad Nacional de Colombia (UNAL). Thesis project on NLP-based sentiment classification using cognitive appraisal theory.
