# DeepQuest

**DeepQuest** is an agent-based framework for automated Alzheimer's disease (AD) research, from knowledge gap identification to experimental validation and knowledge assessment.

<p align="center">
<img src="assets/fig_1.svg" width="90%">
</p>

<p align="center">
<b>Figure 1: Overview of DeepQuest.</b>
</p>

## Workflow

1. **Hypothesis formation.** Identify knowledge gaps in AD reviews and generate testable hypotheses.
2. **Data feasibility assessment.** Evaluate hypotheses against available cohort data and prepare research assets.
3. **Hypothesis prioritization.** Rank eligible hypotheses through randomized groupwise comparisons and Elo updates.
4. **Multi-round experimentation.** Coordinate experimental planning, code execution, technical auditing, and iterative refinement.
5. **Knowledge assessment.** Compare experimental findings against a reference corpus to identify rediscoveries, extensions, candidate new discoveries, and uncertain findings.

<p align="center">
<img src="assets/fig_2.svg" width="90%">
</p>

<p align="center">
<b>Figure 2: Architecture of DeepQuest.</b>
</p>

## Setup

**Requirements:** Python ≥ 3.11, AgentScope 2.0.5.

```bash
python -m pip install -r requirements.txt
```

Copy `config.example.yaml` to `config.yaml` and configure the data paths, model settings, and API gateway. Set the API key through the environment variable specified by `gateway.api_key_env`.

The workflow requires cohort data, review articles, research papers, and local SPECTER2 weights. Prompt templates and modality-specific image preprocessing modules are not included in this release.

### Agent Models

| Agent role | Model |
| --- | --- |
| `research_agent`, `audit_agent` | `gpt-5.6-sol` |
| All other agents | `gpt-5.6-luna` |

## Usage

```bash
# Build the research space and rank hypotheses
python build_research.py

# Run experiments
python run_deepquest.py

# Build the evidence corpus
python build_evidence_corpus.py

# Audit experimental findings
python run_evidence_audit.py /path/to/experiment_run --corpus-id YOUR_CORPUS_ID
```

Set `workflow.research_build_id` to reuse an existing research build. Configure `workflow.top_k` during ranking and enable `workflow.only_run_top_k` to execute the selected hypotheses.

## Outputs

DeepQuest saves hypothesis rankings, data feasibility assessments, experimental artifacts, final claims, and evidence audit results in the configured output directories.