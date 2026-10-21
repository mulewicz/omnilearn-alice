# OmniLearn for Quark/Gluon Tagging

This repository contains the Quark/Gluon (Q/G) tagging work based on OmniLearn/PET. It supports the Pythia Q/G benchmark and reconstructed ALICE QGML data, including fine-tuning, detector-level baselines, checkpoint evaluation and reliability studies.

The underlying OmniLearn method is described in [Mikuni & Nachman (2024)](https://doi.org/10.5281/zenodo.14977180).

## Installation

Install the dependencies listed in `requirements.txt`. TensorFlow/Keras must use legacy Keras for the supplied PET checkpoints and training launchers:

```bash
export TF_USE_LEGACY_KERAS=1
pip install -r requirements.txt
```

## Data

### Pythia Q/G benchmark

Download or prepare the EnergyFlow Q/G files, then preprocess them into `QG_jets*.npz` shards:

```bash
python preprocessing/preprocess_qg.py --folder /path/to/data
```

The standard split is file-based: files 0–15 for training, 16–17 for validation and 18–19 for testing.

### ALICE / QGML

The curated ALICE data are in `data/qgml_finetune/splits/`. They use a deterministic event-level 80/10/10 train/validation/test split. Quarks have label `0`; gluons have label `1`.

See [data/qgml_finetune/README.md](data/qgml_finetune/README.md) for the shard format, PID representation and data provenance.

To create a new reconstructed dataset directly from a complete AO2D file, run:

```bash
python -m scripts.alice.build_reconstructed_dataset \
  --input-root /path/to/AO2D_merged_577.root \
  --output-dir data/qgml_reconstructed_577
```

The builder drops only unknown flavour labels, retains `fLabelAmbiguous` as
metadata, splits whole `DF_*` groups deterministically into train/validation/test,
and writes compact compressed shards. It preserves `part_charge` and a forced
one-hot pion/kaon/proton assignment as additional arrays. For a small example
suitable for GitHub, add `--max-jets-per-split 5000`.

To balance only the reconstructed train split to 50:50 without changing
validation or test, run:

```bash
python -m scripts.alice.balance_reconstructed_train \
  --input-train-dir data/qgml_reconstructed_577/train \
  --output-train-dir data/qgml_reconstructed_577_balanced/train
```

This under-samples inside `jet pT × jet eta × NConstituents` strata; therefore
both classes retain matched kinematic distributions rather than only matched
global counts.

`data/qgml_reconstructed_577_example/` is a compact committed example derived
from this dataset. Full reconstructed shards are intentionally excluded from
ordinary Git history and stored through Git LFS. Clone with
`git lfs pull` to retrieve the full train, validation and test shards.

On the cluster, retrieve the repository and every reconstructed shard with Git
LFS:

```bash
git clone git@github.com:mulewicz/omnilearn-alice.git
cd omnilearn-alice
git lfs pull
```

On the cluster, set `REPO_ROOT` and `CONDA_ENV`, adjust the resource directives
at the top of `scripts/runners/submit_alice_reconstructed_finetune.sbatch`, then
submit it with `sbatch`. The job uses `forcedpid10`, computes train-only
normalization if necessary, trains on the balanced train shards and validates on
the untouched validation shards.

## Training

Run these commands from the repository root.

```bash
# Pythia Q/G fine-tuning
bash scripts/runners/run_training.sh

# ALICE QGML fine-tuning with ClosestMatch10 PID features
bash scripts/runners/run_training_alice_fine_tune.sh

# ALICE detector16 model trained from scratch
bash scripts/runners/run_training_alice_scratch_raw15.sh

# ALICE DetectorAwarePET: separate physics/TPC-TOF streams with cross-attention
bash scripts/runners/run_training_alice_detector_aware.sh

# ALICE Deep Sets baseline
bash scripts/runners/run_training_alice_deepsets.sh

# ALICE tree baseline
python -m scripts.alice.train_alice_tree_baseline
```

Before ALICE training, validate the local shards:

```bash
python -m scripts.alice.validate_alice_npz
```

## Predictions and baselines

```bash
# Create held-out ALICE predictions from the fine-tuned PET checkpoint
python -m scripts.alice.generate_alice_finetune_predictions

# Evaluate reconstructed-data feature ablations and tree baselines
python -m scripts.alice.evaluate_reconstructed_ablations
```

`python -m scripts.alice.generate_alice_finetune_predictions` accepts `--checkpoint`, `--output` and `--feature-mode` (`closestmatch10` or `detector16`). Prediction archives are kept in `data/`.

For Pythia checkpoint inference, use the consolidated CLI:

```bash
python -m scripts.pythia_qg.generate_predictions \
  --checkpoint /path/to/checkpoint.weights.h5 \
  --output data/my_checkpoint_predictions.npz \
  --fit-reliability
```

## Notebooks

- `notebooks/eda_reconstructed_qgml.ipynb` — data quality, EDA and event-level split checks for reconstructed ALICE Q/G data.
- `notebooks/analyze_alice_finetuned_model.ipynb` — performance and difficult-region analysis for the ALICE ClosestMatch10 fine-tuned model.
- `notebooks/evaluate_omnilearn.ipynb` — evaluate one saved Pythia Q/G OmniLearn prediction archive.
- `notebooks/compare_and_analyze_omnilearn.ipynb` — compare epoch 6, 9, 15 fine-tuned and 18 OmniLearn checkpoints on the common Pythia Q/G test split.
- `notebooks/reliability_analysis_epoch15.ipynb` — calibration, confidence and phase-space analysis for the epoch-15 fine-tuned checkpoint.

The notebooks are output-free and resolve paths when opened from either the repository root or `notebooks/`. Reliability artefacts for epoch 15 are stored in `data/reliability/fine_tune_epoch_015/`.

## Repository map

```text
preprocessing/   Q/G data preparation and loaders
scripts/core/    PET model, shared Q/G loaders and training entry point
scripts/alice/   ALICE/QGML data, DetectorAwarePET, training, prediction and baselines
scripts/pythia_qg/
                 Pythia Q/G checkpoint inference
scripts/reliability/
                 calibration, uncertainty and OOD helpers
scripts/runners/ Q/G training launchers
scripts/legacy/  archived unsupported non-Q/G code; not part of this workflow
data/            prediction archives, reliability artefacts and ALICE QGML shards
notebooks/       EDA, model evaluation, checkpoint comparison and reliability analysis
```
