# ALICE QGML fine-tuning data

`splits/` is the curated dataset used by `--dataset aliceqg`.

It contains a deterministic event-level 80/10/10 train/validation/test split
of `run1`--`run6`. Quarks use label `0`; gluons use label `1`. The selected
dataset has G/Q = 2.0 after global density-aware undersampling. Every NPZ
shard has at most 20,000 jets and is below 7 MB, so it is safe to commit to
GitHub without Git LFS.

Run training with:

```bash
bash scripts/run_training_alice_fine_tune.sh
```

The script calls `scripts/validate_alice_npz.py` before training. The source
ROOT files are intentionally excluded from Git.
