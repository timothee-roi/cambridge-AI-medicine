# Running the project on a GPU cluster

These instructions are for the Slurm cluster used in this project (a DGX with A100 GPUs). Paths and
partition names will differ on other clusters.

## 1. Benchmark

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

## 2. Analysis notebooks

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
