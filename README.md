# OrchestrateRM

OrchestrateRM trains a small neural network to score how efficiently a team of AI agents handled a task, using the agents' own logs as the only training signal.

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
[![Docs](https://img.shields.io/badge/docs-online-blue.svg)](https://automate-capture.github.io/orchestrator-rm/)

**Status:** an experimental implementation, installed from source, not published to PyPI. Everything in the repository runs on synthetic data: arithmetic questions answered by five mock agents that return canned text and random token counts. It has not been tried on a real multi-agent system, and it records no results; the paper in `paper/` says it reports none.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/learn-dark.svg">
    <img src="docs/assets/figures/learn-light.svg" alt="Two agent traces answer the same query, Compute: 42 + 58, with the same answer, 100. One calls only the calculator agent; the other calls five agents. The pair generator treats the cheaper trace as the winner. The reward model reads each trace and is trained so that the winner gets the higher score." width="820">
  </picture>
</p>

## The idea

In a multi-agent system, an *orchestrator* decides which sub-agent (a calculator, a planner, a searcher) to call next. A *trace* is the log of one run: which agents were called, in what order, and how many tokens each used. Two runs can reach the same answer by very different routes, and the shorter route is usually better. Judging that by hand does not scale.

OrchestrateRM avoids the hand labelling. It groups traces that ended with the same answer, ranks them by cost (tokens plus 100 per agent call), and treats the cheaper trace as the winner of each pair. A *reward model* is then trained on those pairs with the *Bradley-Terry* loss, a standard way to learn a score from "A beat B" comparisons: it pushes the score of the winner above the score of the loser. The model reads a trace as a sequence of events through a small transformer and outputs one number.

Because the label is cost, the model learns to reproduce the cost formula's preferences from the shape of a trace. It does not learn whether an answer is correct, and this repository does not measure whether it learns anything beyond the formula it was given.

An `Orchestrator` policy network, trained against the reward model with a REINFORCE-style update, is included.

## Install

```bash
pip install git+https://github.com/Automate-Capture/orchestrator-rm.git
```

Python 3.10 or later. The distribution is named `orchestrator-rm`; the Python package you import is **`orchestrator_rm`**. The only declared dependency is PyTorch (`torch>=2.0`), which is a large download.

To work on it locally:

```bash
git clone https://github.com/Automate-Capture/orchestrator-rm.git
cd orchestrator-rm
pip install -e ".[dev]"
pytest -q
```

## Try it

```python
from orchestrator_rm.cost_metric import CostMetric
from orchestrator_rm.data_utils import SyntheticDataset
from orchestrator_rm.pair_generator import PairGenerator
from orchestrator_rm.reward_model import OrchestratorRewardModel
from orchestrator_rm.eval import Evaluator

# 1. Synthetic traces: 16 arithmetic queries, each answered 4 ways
dataset = SyntheticDataset(seed=42)
traces = dataset.make_dataset(num_queries=16, traces_per_query=4)

# 2. Pairs: within each answer group, the cheaper trace wins
pairs = PairGenerator(CostMetric()).generate_pairs(traces)

# 3. Fit the Bradley-Terry reward model
model = OrchestratorRewardModel(d_model=16, nhead=4, num_layers=1)
model.fit(pairs, epochs=12, lr=1e-3)

# 4. Score a hand-made pair: one agent call versus five
efficient, inefficient = dataset.make_contrastive_pair()
print(Evaluator(model).evaluate_pairwise(efficient, inefficient))
# a dict with keys score_a, score_b, winner ("a" or "b") and margin
```

`fit` returns the average loss per epoch. The loop scores one trace at a time on the CPU, so a run of this size can take minutes. The `winner` key says which trace the model scored higher; nothing in the repository records how often it picks the cheaper one.

For the whole pipeline in one call, `OrchestrationTrainer(...).train(num_queries=..., rm_epochs=..., policy_epochs=...)` (`trainer.py`) builds the data and pairs, fits the reward model, then trains an `Orchestrator` against it.

## How it works

| Step | Code | What it does |
|---|---|---|
| Make traces | `SyntheticDataset`, `TraceCollector` | Five mock agents (`calculator`, `planner`, `verifier`, `searcher`, `summarizer`). Four fixed strategies, from `calculator` alone to all five agents, run on each query. A trace is a dict with `events` (select, tool call, result), an `outcome` and `metadata` (total tokens, total calls). |
| Pair | `PairGenerator`, `CostMetric` | Groups traces by `outcome`, then pairs every two traces in a group whose costs differ. Cost is `token_weight × tokens + call_penalty × calls` (1.0 and 100.0 by default). |
| Encode | `TraceEncoder` | Each event becomes a vector from its type, agent and two numbers (tokens and step, scaled within the trace). A transformer encoder reads the sequence and the outputs are averaged. |
| Score | `OrchestratorRewardModel` | A two-layer head turns the encoding into one score. `fit` minimises `-log sigmoid(score_winner - score_loser)` with Adam, one pair at a time. |
| Evaluate | `Evaluator` | `evaluate_pairwise` scores two traces; `run_acceptance_test` checks that the one-call trace outscores the five-call trace. |
| Act | `Orchestrator` | A small network that picks the next agent from the step count, token count and last agent. `policy_gradient_step` uses the reward model's score as the reward. |

## Modules

All under `src/orchestrator_rm/`.

| Module | Contents |
|--------|----------|
| `cost_metric` | `CostMetric`: tokens plus a per-call penalty. |
| `data_utils` | `SyntheticDataset`: arithmetic queries and the four agent strategies. |
| `trace_collector` | `TraceCollector`: runs registered agent functions and logs every step. |
| `pair_generator` | `PairGenerator`: preference pairs from traces. |
| `encoder` | `TraceEncoder`: transformer over trace events. |
| `reward_model` | `OrchestratorRewardModel`: score head, `fit`, `score`, `save`, `load`. |
| `eval` | `Evaluator`: pairwise comparison and an acceptance test. |
| `orchestrator` | `Orchestrator`: agent-selection policy and its gradient step. |
| `trainer` | `OrchestrationTrainer`: the full pipeline. |

`OrchestratorRewardModel.load` calls `torch.load(..., weights_only=False)`, so only load checkpoints you made yourself.

## Documentation and paper

- [Documentation site](https://automate-capture.github.io/orchestrator-rm/)
- The repository's own write-up, "Reward Modeling for Multi-Agent Orchestration" (Young, 2026), is in [`paper/`](paper/) as [LaTeX source](paper/main.tex) and [PDF](paper/OrchestrateRM-Young2026.pdf). It describes this package and states that no empirical performance numbers are reported. The repository does not name an earlier paper that this code implements.
- The figure is rebuilt by `docs/assets/figures/src/figures.py`.

## Licence

[MIT](LICENSE) © Andrew Young / Automate Capture Research

This is an experimental implementation produced by an autonomous research pipeline. Published code alone does not establish independent reproduction or production readiness.
