# Pilot: how much does the training seed move the MAttr circuit?

A snapshot, taken on 2026-11-10 and extended on 2026-11-12, of the seed-variance pilot for the
optimizer-robustness study. It covers IOI / GPT-2 and IOI / Qwen-2.5-0.5B. In each cell, one
optimizer setting is trained with 18 seeds (10 by Yuqi, 8 by Yulu), plus a second run of seed 42.

- **Live copies.** The team directory holds the live tables:
  `/projectnb/cs599b1/projects/mattr-optim/results/optim/` (`circuits.csv`, `analysis/`). They
  grow as more runs finish. The raw run files (scores, training snapshots, MIB evaluation
  pickles; about 160 MB) stay there and are not in git.
- **Code.** The code that made these files is `scripts/optim/` on branch
  `yu7itu/optim-framework`. It is not on `main` yet. Yulu's 16 runs were launched with
  `scripts/mib/launch/seeds_ioi.qsub` on `main`, recorded with `record_run.py`, and are linked
  into the team directory as `node/adam8_lr0.05/s1000x`.
- **wandb.** Yuqi's runs and both analyses are logged to `yuqi-tu-boston-universiry/MAttr-opt`,
  as runs `seedvar-adam8_lr0.05-ioi_gpt2` and `seedvar-adam8_lr0.05-ioi_qwen2.5` (10 seeds).
  Yulu's training runs are in project `mattr-optim` as `ioi_<model>_s<seed>`.

## Setup

These are MAttr node scores, using the paper's headline node recipe:
- Adam with ε = 1e-8 and lr 0.05.
- 500 steps, with uniform k and soft top-k masking.
- `--mode iso`. The input node is scored.
- Training on the train split; MIB evaluation on the validation split.

The seeds are 42–51 (Yuqi) and 10000–10007 (Yulu). The extra run of seed 42 is
`smoke/rerun_adam8/s42`. Every run used an L40S GPU.

| Cell | Scored nodes | SGE jobs | torch | Time per run |
|---|---|---|---|---|
| IOI / GPT-2 | 157 | 8511803; s42 and s50 from the packing test, 8511761 / 8511762; seeds 10000–10007: 8511783 / 8511800 | 2.12.0+cu130 (seeds 42–51), +cu126 (10000–10007) | about 12.5 min |
| IOI / Qwen-2.5-0.5B | 361 | 8527236; seeds 10000–10007: 8544574 | 2.12.0+cu126 | 22–24 min |

The `commit` column gives the code for each run.
- GPT-2 ran at f414208 (s42, s50) and 7be9217 (the rest), both on the branch above.
- Qwen ran at 7be9217, plus uncommitted changes to `configs.py` and `make_manifest.py` that add
  Qwen to the pilot's list of cells.
- Seeds 10000–10007 ran at 287acd9 on `main`, whose `src/` and `scripts/mib/eval_mib.py` are
  the upstream originals; the training code is the same as on the branch.
- `src/` and `scripts/mib/` are identical at both commits. Only `pyproject.toml` and `uv.lock`
  differ: 7be9217 has the cu126 torch pin from `main`. All GPT-2 runs used the same cu130
  environment.

The cells used different CUDA builds of the same torch version, and within GPT-2 the two seed
blocks differ in build too. Compare across those lines with that in mind. The same-seed rerun
shows training is deterministic within a build.

## Results

The overlap is the Jaccard index between seeds' circuits, with the input node kept, as in the
paper's `scripts/mib/seed_stats.py` (dropping it moves every number below by at most 0.01).
Circuit sizes are fractions of the scored nodes, using MIB's `int(p * n)` rule.

| | GPT-2 | Qwen-2.5-0.5B |
|---|---|---|
| Same seed run twice | identical (max score difference 0) | identical |
| CPR, mean ± sd over 18 seeds | 1.836 ± 0.008 | 1.556 ± 0.013 |
| Compactness | 0.409 ± 0.004 | 0.453 ± 0.011 |
| Jaccard @ 5% | 0.85 (7 nodes) | 0.82 (18 nodes) |
| Jaccard @ 10% | 0.85 (15 nodes) | 0.81 (36 nodes) |
| Jaccard @ 20% | 0.94 (31 nodes) | 0.88 (72 nodes) |
| Random circuits of the same size | 0.01–0.11 | 0.01–0.11 |
| Spearman ρ of the full ranking | 0.96 | 0.91 |
| Faithfulness @ 5% / 10% / 20% | 0.12 / 1.04 / 2.31 | 0.50 / 1.11 / 1.86 |

What the numbers show:
- **The seed moves only the edge of the circuit.** The top components are the same in every
  seed. What changes is which near-tied components fall just inside or just outside the cut.
  - GPT-2: a8.h10 ranks first in all 18 seeds. Of the 11 components in every seed's 10%
    circuit, 7 are heads from the published IOI circuit, 3 are MLPs, and one is the input node.
    The input node itself ranks 4th–9th, so it is in every circuit of 10% and up but only in
    16 of 18 at 5%.
  - Qwen: a20.h9, a21.h0, m16 and m0 are in every seed's 2% circuit; a22.h0 in 17 of 18.
  - At 20%, 28 of GPT-2's 31 nodes and 56 of Qwen's 72 nodes are chosen in every seed.
- **Five seeds per arm are enough.** Take the mean overlap from only 5 of the 18 seeds. At 10%
  and 20%, its sd is 0.016–0.034, well inside the planned equivalence margin of 0.1.
- **Small sizes cannot decide H1.** At 1–2%, a circuit is 1–6 nodes, and faithfulness is 0
  there, except for Qwen at 2% (0.29). At 5%, Qwen's faithfulness (0.502) sits right on the
  0.5 gate.

## Files

- **`circuits.csv`**: one row per (run, task, model). Columns:
  - the run directory and the run's arguments;
  - CPR, Compactness, and faithfulness and accuracy at 1, 2, 5, 10 and 20%;
  - `n_nodes`;
  - `k01` … `k50`: the top-k nodes in rank order, `;`-joined. This is exactly the set MIB keeps
    for k nodes, input included;
  - `ranking`: the full order;
  - `commit`, `host` and `recorded_at`: the run's code, its node, and when it finished.

  Read it with `pd.read_csv(...)` and `set(row["k07"].split(";"))`.
- **`seedvar_adam8_lr0.05_ioi_<model>_overlap.csv`**: one row per circuit size (input node
  kept in every set; `seed_variance.py` on the branch drops it, these files were made with a
  copy that keeps it). Columns:
  - the Jaccard across seeds: mean, sd and minimum over seed pairs, and its 90% bootstrap CI
    over seeds;
  - `random`: what random circuits of that size would give;
  - `subset_*`: how much the mean moves when only 5 seeds are used;
  - `spearman`: the Spearman ρ of the full ranking.
- **`seedvar_adam8_lr0.05_ioi_<model>_freq.csv`**: one row per component. Columns:
  - its mean, sd, best and worst rank over seeds;
  - `freq_<p>`: how many seeds' circuits of size p contain it;
  - for GPT-2, its role in the published IOI circuit.
- **`seedvar_adam8_lr0.05_ioi_<model>_traj.csv`**: one row per training snapshot (every 50
  steps). Columns:
  - the top-10% circuit's Jaccard across seeds;
  - the top-10% circuit's Jaccard with each run's final circuit.
