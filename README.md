# Non-Autoregressive Model: research repository

Research into a text-to-text **non-autoregressive** architecture built from a hierarchical serial encoder, cross-encoder (cross-depth) communication, multiple decoder branches and iterative refinement of a masked output canvas. Everything runs on **CPU only**.

> **Status: Stage 0 (environment, repository and research foundation).** No model has been implemented or trained yet, and there are no experimental results. Every claim in `docs/` is either cited prior work or a hypothesis to be tested.

## Documents

| File | Contents |
|---|---|
| [docs/research_vision.md](docs/research_vision.md) | Goals, the three research branches, scope boundaries |
| [docs/literature_review.md](docs/literature_review.md) | 112 verified papers, novelty gap analysis, known failure modes |
| [docs/mathematical_architecture.md](docs/mathematical_architecture.md) | Branch A draft v0.1: equations, shapes, parameter counts, FLOPs, hypotheses |
| [docs/experimental_methodology.md](docs/experimental_methodology.md) | Datasets, metrics, pre-registered tournament scoring, statistics, tracking schema |
| [docs/research_log.md](docs/research_log.md) | Chronological log and stage reports |

## Reproducing the environment report

```bash
pip install -r requirements.txt
python -m src.utils.env_report --out experiments/reports/environment.json
python -m experiments.scripts.cpu_benchmark --out experiments/reports/cpu_benchmark.json
```

## Integrity rules (summary)

- No metric appears in a document unless a saved result file produced it.
- Test sets are evaluated once, after model selection on validation.
- Failed and negative experiments are kept and reported.
- No autoregressive fallback inside any non-autoregressive model. AR models are separate baselines.
