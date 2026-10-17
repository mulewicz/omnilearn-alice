# ALICE QGML fine-tuning data

`splits/` is the curated dataset used by `--dataset aliceqg`.

It contains a deterministic event-level 80/10/10 train/validation/test split
of `run1`--`run6`. Quarks use label `0`; gluons use label `1`. The selected
dataset has G/Q = 2.0 after global density-aware undersampling. Every NPZ
shard has at most 20,000 jets and is below 7 MB, so it is safe to commit to
GitHub without Git LFS.

Run training with:

```bash
bash scripts/runners/run_training_alice_fine_tune.sh
```

The script calls `python -m scripts.alice.validate_alice_npz` before training. The source
ROOT files are intentionally excluded from Git.

At load time, `AliceNPZDataLoader` creates the 10 PET particle features
`part_deta`, `part_dphi`, the five log-kinematic features, `part_hyp`, and
one-hot `isPion`/`isKaon`/`isProton`. PID uses ClosestMatch: it selects only
the closest pi/K/p hypothesis when its detector n-sigma distance is below 3.
With TOF available the TPC and TOF distances are combined in quadrature;
otherwise the TPC distance is used. The four jet features are `jet_pt`,
`jet_eta`, `jet_mass`, and `NConstituents`.
