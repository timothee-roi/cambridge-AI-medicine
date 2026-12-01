# Predicting rare diagnoses from hospital records (MIMIC-IV)

Deep learning models can predict the diagnoses of a patient's next hospital visit from their past visits.
They work well for common diseases, but much less well for rare ones. This project asks two questions:
how do current models really compare on rare diagnoses, and what actually helps?

To answer them, I built a benchmark that trains and evaluates 19 models in exactly the same way on
MIMIC-IV, a database of de-identified hospital records. The models range from simple baselines to
Transformers, ontology-based models and looped Transformers with adaptive depth.

Research project, University of Cambridge (Department of Computer Science and Technology), 2026.
Full report: [`report/main.pdf`](report/main.pdf).

## Main findings

- **The labels had to be fixed first.** 10.7% of ICD-10 diagnosis rows use a code whose mapping to ICD-9
  is ambiguous. The usual rule (keep the first target) gives some of them the wrong label: for example,
  essential hypertension becomes a hypertensive complication. I corrected the mapping before running the
  benchmark.
- **Most rare diseases are not in the label space.** Only 37% of the rare diseases listed in the Mondo
  ontology can be expressed with the CCS diagnosis categories used for this task.
- **Simple models are hard to beat.** A bag-of-codes MLP (sample-AUPRC 0.520) and a GRU (0.515) do better
  than the standard Transformer backbone (0.489).
- **Visit order matters most for rare labels.** Telling the Transformer the order of the visits, and
  predicting from the last one, raises AUPRC on the rarest labels from 0.087 to 0.107. This is the largest
  gain in the benchmark.
- **More depth does not help rare labels.** Deeper and looped Transformers gain at most about one point
  overall. Adaptive depth saves 17–43% of the computation, but patients with rare diagnoses stop
  earlier, not later.

![Benchmark results](figures/benchmark_dotplot.png)

*Test set, corrected labels, mean over 2–3 seeds. Dashed line: the Transformer backbone.*

| Model | Sample-AUPRC | Sample-AUPRC, rarest quartile | Label-AUPRC, rarest quartile |
|---|---|---|---|
| Bag of codes (MLP) | **0.520** | 0.349 | 0.080 |
| GRU | 0.515 | 0.350 | 0.083 |
| Transformer backbone | 0.489 | 0.323 | 0.087 |
| Transformer + visit positions | 0.502 | **0.355** | **0.107** |
| Looped Transformer (4 loops) | 0.495 | 0.321 | 0.090 |
| Looped Transformer, adaptive depth | 0.503 | 0.322 | 0.081 |

All 19 models are in [`results/benchmark_summary.csv`](results/benchmark_summary.csv) and in Section 4 of
the report.

## What is in this repository

```
notebooks/   analysis notebooks, from preprocessing (01) to the benchmark (10)
src/         the rarepred package: data, models, training, metrics
scripts/     Slurm jobs, label correction, figures for the report
results/     measured results (JSON/CSV), aggregate only
report/      the report (LaTeX source and PDF)
docs/        how to run everything on a GPU cluster
```

Every number in the report comes from `results/` or from the saved output of a notebook.

The notebooks test four possible reasons why rare labels are hard:

- **A.** Rare codes get poor input embeddings, because they are seen too rarely in training.
- **B.** Summing many codes per visit dilutes the signal of a single rare code.
- **C.** The problem is on the output side: the classifier for rare labels is poorly trained.
- **D.** Rare codes appear in very different contexts, which makes them harder to learn.

## Data and privacy

MIMIC-IV is used under the PhysioNet credentialed data use agreement. No patient-level data is in this
repository: raw tables, processed data, checkpoints and predictions stay on the cluster and are excluded
by `.gitignore`. Notebook outputs contain aggregate statistics only. The public resources (Mondo, HPO, CCS
descriptions) contain no patient information.

## Running the code

Python 3.12, PyTorch 2.7, PyHealth 2.0.2 (see `requirements.txt`). You need your own PhysioNet access to
MIMIC-IV. To test the pipeline without it, `rarepred.synthetic.make_synthetic` creates synthetic data in the
same format; results on synthetic data are meaningless.

Step-by-step instructions for the cluster are in [`docs/running.md`](docs/running.md).

## Status

Done: preprocessing, label correction, code audit, and the benchmark of 19 models. Still to run: attention
pooling within visits, the knowledge-based model (RAG embeddings), and the backbone on the original labels.
