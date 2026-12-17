# DeepQuest

**DeepQuest** is an agent-based framework for Alzheimer's disease (AD) research. It connects knowledge gaps in review articles to testable hypotheses, checks whether the available cohort data can support those hypotheses, prioritizes feasible research tasks, runs iterative experiments, and compares resulting claims with a literature evidence corpus.

<p align="center">
<img src="assets/fig_1.svg" width="90%">
</p>

<p align="center">
<b>Figure 1: Overview of the DeepQuest framework for automated AD research.</b>
</p>

## Workflow

1. **Formulate research questions.** Extract unresolved findings from AD reviews, consolidate related limitations, and generate hypotheses linked to each limitation.
2. **Check data feasibility.** Summarize cohort tables and imaging availability, assess each hypothesis against available variables and observations, and prepare reusable research assets.
3. **Prioritize hypotheses.** Compare eligible *individual hypotheses* in randomized groups of five and update Elo scores across repeated rounds. The resulting ranking and Top-K selection are hypothesis-level.
4. **Run and audit experiments.** For each selected hypothesis, coordinate experimental planning, coding, technical review, and bounded scientific follow-up rounds.
5. **Assess knowledge contribution.** Build a corpus of structured findings from research papers and compare supported experimental claims with retrieved evidence. The audit distinguishes rediscovery, extension, candidate new discovery, and uncertain claims.

The evidence audit is a separate command-line stage after experiment execution. Its “candidate new discovery” label is relative to the supplied evidence corpus and does not establish that no prior work exists elsewhere.


<p align="center">
<img src="assets/fig_2.svg" width="90%">
</p>

<p align="center">
<b>Figure 2: Architecture of DeepQuest.</b>
</p>

## Reported results

The accompanying manuscript reports 42 data-feasible hypotheses from OASIS-3. DeepQuest exceeded the strongest baseline in 14 of 15 evaluator–dimension comparisons of hypothesis quality. Its complete experimental pipeline produced claims classified as candidate new discovery or extension for 40 of 42 tasks (95.24%) under the paper's evidence-audit protocol. 

## Repository contents

| Path | Purpose |
| --- | --- |
| `build_research.py` | Build the research space, data-feasibility records, prepared assets, and hypothesis ranking. |
| `run_deepquest.py` | Run experiments from a configured research build, or create a build first. |
| `build_evidence_corpus.py` | Extract structured findings and embeddings from supplied research papers. |
| `run_evidence_audit.py` | Audit an experiment run against a selected evidence corpus. |
| `src/ad_deepquest/` | Pipeline, agents, data handling, ranking, experiment, and audit code. |
| `config.example.yaml` | Configuration template. |
| `requirements.txt` and `pyproject.toml` | Python dependency declarations. |

## Setup

Python 3.11 or newer is required. The dependency declaration uses **AgentScope 2.0.5**. Install the listed Python packages in an isolated environment:

```bash
python -m pip install -r requirements.txt
```

Copy `config.example.yaml` to `config.yaml` and fill in the required paths and model settings. In particular, set the review PDF directory, cohort table directory, image root, output directories, model names, gateway URL, and `gateway.api_key_env`. Set the environment variable named by `gateway.api_key_env` in your own environment; do not place an API key in the YAML file.

The dataset, review papers, finding papers, SPECTER2 weights, and model/API access are external inputs and are not included in this repository. Obtain any controlled data through its provider and follow the applicable access terms. Set `specter2.base_model`, `paper_adapter`, and `query_adapter` to your local weights before building or auditing an evidence corpus.

### Agent models

| Agent role | Model |
| --- | --- |
| `limitation_reader` | `gpt-5.6-luna` |
| `limitation_reconciliation` | `gpt-5.6-luna` |
| `hypothesis_generation` | `gpt-5.6-luna` |
| `hypothesis_ranking` | `gpt-5.6-luna` |
| `research_agent` | `gpt-5.6-sol` |
| `audit_agent` | `gpt-5.6-sol` |
| `codex` | `gpt-5.6-luna` |
| `evidence_reader` | `gpt-5.6-luna` |
| `evidence_auditor` | `gpt-5.6-luna` |

### Run the stages
After configuring `config.yaml`, the repository entry points are:

```bash
python build_research.py
python run_deepquest.py
python build_evidence_corpus.py
python run_evidence_audit.py /path/to/experiment_run --corpus-id YOUR_CORPUS_ID
```

`build_research.py` writes a build under `paths.research_builds_dir`, including `ranking/output.json`. Set `workflow.research_build_id` to reuse that build in `run_deepquest.py`; if it is unset, the run command creates a new build. Set `workflow.only_run_top_k: true` to execute only the highest-ranked hypotheses; `workflow.top_k` controls how many are selected. The evidence audit requires a completed experiment run and a corpus ID, supplied either with `--corpus-id` or through `workflow.evidence_corpus_id`.

## Outputs

Research builds and experiment runs are written to the configured output directories. The build preserves limitation-to-hypothesis mappings, feasibility decisions, prepared assets, hypothesis-level ranking records, and Top-K IDs. Experiment runs keep per-hypothesis inputs, execution artifacts, results, and audit traces. Evidence corpus builds and evidence audits write their own outputs under the configured corpus and run directories.

## Research use

DeepQuest is a research workflow, not a clinical decision system. Experimental findings and novelty assessments require independent scientific review and validation beyond the evidence corpus used in a particular audit.
