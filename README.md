# Next-visit diagnosis prediction for rare diseases on MIMIC-IV

Foundation-model backbones for multi-label next-visit diagnosis prediction on MIMIC-IV, and a study of why they
fail on rare labels. Pietro Liò group, Department of Computer Science and Technology, University of Cambridge.

The report is in [`report/main.pdf`](report/main.pdf) (source `report/main.tex`). Every number it contains is
traceable to [`results/measured_results.json`](results/measured_results.json) or to the saved outputs of a
notebook; experiments that have not run yet are marked as pending.

## Repository

```
notebooks/
  00_exploration.ipynb            first look at MIMIC-IV (outputs cleared)
  01_preprocessing.ipynb          cohort, code mappings (GEM, CCS, ATC), splits, samples
  02_backbone_transformer.ipynb   three modality Transformers + concatenation (MedCo backbone)
  03_looped_transformer.ipynb     weight-tied looped backbone with adaptive depth
  04_rare_disease_resources.ipynb rare diseases (Mondo, HPO) in the CCS label space; GEM audit   [public data, run]
  05_knowledge_base_rag.ipynb     retrieved knowledge documents per code; text embeddings          [documents built]
  06_knowledge_embeddings.ipynb   LLM / RAG initialised embeddings, shrinkage, knowledge readout
  07_backbone_ablations.ipynb     fusion of the three encoders (concat / sum / cross-attention), set pooling
  08_rare_code_analysis.ipynb     per-label diagnostics: frequency, recurrence, diversity, geometry, MedCo groups
  09_mimic_code_audit.ipynb       GEM artefact on MIMIC-IV diagnosis rows, rare-disease codes vs label rarity  [run]
  10_benchmark.ipynb              THE BENCHMARK: 21 models (baselines, RNNs, Transformers, GRAM, knowledge/RAG,
                                  deep, looped: layer loop vs model loop, adaptive depth); trains missing runs,
                                  aggregates, writes the LaTeX tables of the report
src/rarepred/                     data loading, models, metrics, training, resources, knowledge retrieval
scripts/                          Slurm scripts for the HubIA DGX, download of public resources, report figures
results/                          measured results (JSON/CSV); no patient-level data
figures/, report/
```

Hypothesis A (embedding corruption), C (classifier decoupling) and the first clustering notebook were run on a
local machine and are summarised in the report; they still need to be added under `notebooks/`.

## Benchmark results so far (December 2026)

Final for this version of the report: 19 models, corrected labels, test set, mean over seeds 42 and 123
(`results/benchmark_summary.csv`, report Section 4). Not evaluated: `transformer_setpool` (memory fix in the code, not
rerun), `knowledge_rag_readout` (needs Notebook 5), the backbone on the original labels.

| model | sample-AUPRC | rarest quartile | label-AUPRC, rarest quartile |
|---|---|---|---|
| `bag_of_codes` | 0.520 | 0.349 | 0.080 |
| `gru` | 0.515 | 0.350 | 0.083 |
| `transformer` (MedCo backbone) | 0.489 | 0.323 | 0.087 |
| `transformer_pos_last` | 0.502 | **0.355** | **0.107** |
| `loop_T4` / `layerloop_L2T2` / `modelloop_L2T2` | 0.495 / 0.495 / 0.495 | 0.321 / 0.332 / 0.321 | 0.090 / 0.085 / 0.087 |
| `loop_T4_gate` (adaptive) | 0.503 | 0.322 | 0.081 |

Aggregate again at any time with `python scripts/aggregate_benchmark.py` (reads the JSON files only).

## Status (November 2026)

| experiment | notebook | status |
|---|---|---|
| Backbone | 02 | done: test sample-AUPRC 0.471, rarest quartile 0.290, most frequent 0.543 |
| Label space vs rare diseases, GEM audit | 04 | done |
| MIMIC-IV code audit (GEM artefact, rare-disease codes) | 09 | done on `diagnoses_icd` (approximate cohort: no `admissions` table) |
| Corrected labels (`gem_targets_corrected`) and retrained baseline | 01, 02 | planned, first |
| Knowledge documents | 05 | done (589 CCS categories); text encoding runs on the cluster |
| Knowledge injection (LLM, RAG, shrinkage, readout) | 06 | implemented, tested end to end on synthetic data |
| Fusion and pooling ablations | 07 | implemented, tested end to end on synthetic data |
| Looped Transformer | 03 | corrected (dropout on the recurrent state), rerun pending |
| Per-label diagnostics on the converged model | 08 | implemented, tested end to end on synthetic data |

## Running the benchmark on the HubIA DGX

```bash
cd ~/cambridge_project
python scripts/relabel_gem.py --processed processed --hosp data/hosp --out processed_gemfix   # corrected labels, once
mkdir -p logs && sbatch scripts/benchmark.sbatch                    # 21 models x seed 42, 4 jobs at a time
SEED=123 sbatch scripts/benchmark.sbatch && SEED=7 sbatch scripts/benchmark.sbatch
MODELS="transformer" PROCESSED=processed OUT=results/benchmark/original sbatch --array=0-0 scripts/benchmark.sbatch
# when the jobs are done: aggregate and write the paper tables
cd notebooks && BENCH_TRAIN=0 BENCH_SEEDS=42,123,7 papermill 10_benchmark.ipynb executed/10_benchmark.ipynb
cd ../report && latexmk -pdf main.tex
```
`knowledge_rag_readout` needs `processed_gemfix/knowledge_embeddings_BioLORD-2023.npz` (Notebook 5 with
`RAREPRED_PROCESSED=processed_gemfix`); without it the job for that model fails and the others are unaffected.

## Running the analysis notebooks on the HubIA DGX

```bash
# once, on a machine with internet access (public resources only)
./scripts/fetch_external.sh                  # -> data/external/
rsync -av data/external/ dgx:~/cambridge_project/data/external/

# on the DGX, from ~/cambridge_project/notebooks
mkdir -p logs executed
NB=05_knowledge_base_rag sbatch ../scripts/run_notebook.sbatch                       # writes processed/knowledge_embeddings_BioLORD-2023.npz
for c in baseline desc rag rag_shrink readout rag_readout; do
  NB=06_knowledge_embeddings RAREPRED_RUN=$c sbatch ../scripts/run_notebook.sbatch
done
NB=06_knowledge_embeddings sbatch ../scripts/run_notebook.sbatch                     # aggregate (reloads checkpoints)
for c in concat_sum sum_sum cross_sum concat_set cross_set; do
  NB=07_backbone_ablations RAREPRED_RUN=$c sbatch ../scripts/run_notebook.sbatch
done
LOOPED_RUN=L4_geometric sbatch -p prod40 ../scripts/job_looped.sbatch
NB=08_rare_code_analysis sbatch ../scripts/run_notebook.sbatch                       # needs checkpoints/backbone_ccs.pt or baseline_seed42.pt
```

Notebook 5 downloads BioLORD-2023 from Hugging Face; if the compute nodes have no internet access, download
it once on the login node (`python -c "from sentence_transformers import SentenceTransformer as S; S('FremyCompany/BioLORD-2023')"`).
At most four jobs run at once on the account (two on `prod40`/`prod80`). Notebooks read their configuration
from environment variables (`RAREPRED_RUN`, `RAREPRED_SEED`, `RAREPRED_MAX_EPOCHS`, `RAREPRED_ENCODER`,
`RAREPRED_ENCODER_TAG`, `RAREPRED_LAMBDA0`; `LOOPED_RUN`, `LOOPED_MAX_EPOCHS` for Notebook 3). A finished
configuration is reloaded from `checkpoints/` instead of retrained unless `RAREPRED_RETRAIN=1`.

To test the pipeline without MIMIC-IV, generate synthetic artifacts with the same format
(`rarepred.synthetic.make_synthetic`) into a separate `processed/` directory and point `RAREPRED_ROOT` /
`RAREPRED_PROCESSED` to it. Numbers obtained on synthetic data are meaningless and must not be reported.

## Data governance

MIMIC-IV is used under the PhysioNet credentialed data use agreement. Raw tables, processed samples,
checkpoints and predictions stay on the cluster and are excluded by `.gitignore`; notebook outputs committed
here contain aggregate statistics only. Patient records must not be sent to external LLM services; code
descriptions and the public resources of Notebooks 4 and 5 contain no patient information.

## Environment

Python 3.12, `torch` 2.7 (CUDA 12.6 on the DGX), `pyhealth==2.0.2`; see `requirements.txt`.
