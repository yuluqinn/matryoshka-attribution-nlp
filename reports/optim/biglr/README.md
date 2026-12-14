# Qwen2.5-7B: do the optimizer and the learning rate change the circuit?

A snapshot, taken on 2026-12-14, of the `biglr` phase (`scripts/optim/README.md`) together with the
Adam lr 0.05 runs of `big`. It covers IOI on Qwen2.5-7B (813 scored nodes), 500 steps, the 10
settings of the small-model study and seeds 42–51 (Yuqi) and 10000–10009 (Yulu): **197 of 200
runs**. Every number below comes from the CSV files in this directory.

- **Missing.** Seed 10009 of SGD lr 10, Adam lr 0.2 and Muon lr 3 (array tasks 88–90 of job
  9217349). They were queued when every L40S node went offline on 2026-12-14; those three settings
  have 19 seeds here. Rerun the commands below when they finish.
- **Live copies.** `/projectnb/cs599b1/projects/mattr-optim/results/optim/` (`circuits.csv`,
  `analysis/`). The raw run files stay there.
- **Code.** The `biglr` runs ran at `5a8af7e`, `b9c5ec8`, `0a56d19` or `2d2f73b` (the `commit`
  column of `circuits.csv`); between them only docs, `array.qsub`'s retry and `overlap.py` changed,
  not `src/` or `scripts/mib/`. The analysis ran at `2d2f73b`:
  ```bash
  uv run python scripts/optim/summarize.py                                # perf.csv (7B rows, 500 steps)
  uv run python scripts/optim/overlap.py compare --models qwen2.5-7b      # compare.csv
  ```
  `compare --drop-failed` gives the same file, byte for byte: no run failed.

## Setup

- The paper's node recipe, as in `reports/optim/lr/`. 7B is evaluated on the first 1000 validation
  prompts (batch 4), so its CPR is not comparable with the small models'.
- All runs on L40S GPUs. A 16-core run on a `czcb-buyin-pub` node gave bit-identical scores and
  evaluation to a 12-core run on `l40s` (`smoke/tiny_qwen2.5-7b_pub16` against `smoke/tiny_qwen2.5-7b`).
- Four of Yuqi's runs died at start-up on a lock collision in the shared dataset cache and were
  rerun with the same settings.
- The rule is `overlap.py compare`'s: the circuit changed between two settings if the 90% bootstrap
  CI (10,000 resamples) of (mean within-setting Jaccard − mean cross-setting Jaccard) lies above 0.
  "Extra" is that gap as components of the k-node circuit: how many more differ between runs of two
  settings than between two seeds of one setting. 10% is k = 81, 20% is k = 162.

## Results

1. **No run fails.** The input node is inside the 20% circuit in all 197 runs. On GPT-2, 15 of 200 were not.

2. **Performance** (`perf.csv`; mean ± sd over seeds).

   | setting | seeds | CPR | faith. 10% | faith. 20% |
   |---|---|---|---|---|
   | SGD lr 1 | 20 | 1.429 ± 0.005 | 1.392 | 1.737 |
   | SGD lr 3 (base) | 20 | 1.423 ± 0.008 | 1.368 | 1.726 |
   | SGD lr 10 | 19 | 1.395 ± 0.028 | 1.316 | 1.696 |
   | Adam lr 0.01 | 20 | 1.377 ± 0.006 | 1.198 | 1.700 |
   | Adam lr 0.05 (base) | 20 | 1.421 ± 0.008 | 1.352 | 1.727 |
   | Adam lr 0.2 | 19 | 1.414 ± 0.008 | 1.321 | 1.705 |
   | Adam ε=1e-2 lr 0.05 (base) | 20 | 1.420 ± 0.009 | 1.343 | 1.730 |
   | Muon lr 0.3 | 20 | 1.428 ± 0.006 | 1.375 | 1.737 |
   | Muon lr 1 (base) | 20 | 1.413 ± 0.008 | 1.339 | 1.714 |
   | Muon lr 3 | 19 | 1.376 ± 0.017 | 1.236 | 1.656 |

   The four base settings are within 0.010 CPR of each other. The smallest Adam lr and the largest
   SGD and Muon lrs are the worst.

3. **The optimizer changes few components** (`compare.csv`, kind `optimizer`: each at its base lr).

   | pair | within a / b, 10% | cross, 10% | extra, 10% | extra, 20% | result |
   |---|---|---|---|---|---|
   | Adam vs Adam ε=1e-2 | .829 / .838 | .832 | 0.0 | 0.2 | not detected at both sizes |
   | SGD vs Muon | .773 / .749 | .753 | 0.4 | 0.8 | changed |
   | SGD vs Adam | .773 / .829 | .772 | 1.5 | 1.5 | changed |
   | SGD vs Adam ε=1e-2 | .773 / .838 | .770 | 1.8 | 2.0 | changed |
   | Adam vs Muon | .829 / .749 | .747 | 2.2 | 2.5 | changed |
   | Adam ε=1e-2 vs Muon | .838 / .749 | .742 | 2.7 | 3.6 | changed |

   With 20 seeds five of six pairs are detected, but the largest is 2.7 of 81 components at 10% and
   3.6 of 162 at 20%. Two seeds of Adam alone differ by about 7.6 of 81 (`reports/optim/big/`).

4. **A poor learning rate changes more** (kind `lr`).

   | pair | extra, 10% | extra, 20% | CPR a / b |
   |---|---|---|---|
   | Adam 0.01 vs 0.05 | 6.6 | 14.3 | 1.377 / 1.421 |
   | Adam 0.01 vs 0.2 | 7.0 | 15.7 | 1.377 / 1.414 |
   | Adam 0.05 vs 0.2 | 1.2 | 2.3 | 1.421 / 1.414 |
   | SGD 1 vs 3 | 0.4 | 1.3 | 1.429 / 1.423 |
   | SGD 1 vs 10 | 1.5 | 3.1 | 1.429 / 1.395 |
   | SGD 3 vs 10 | 0.4 (not detected) | 1.1 | 1.423 / 1.395 |
   | Muon 0.3 vs 1 | 0.6 | 1.8 | 1.428 / 1.413 |
   | Muon 0.3 vs 3 | 1.8 | 4.7 | 1.428 / 1.376 |
   | Muon 1 vs 3 | 0.6 | 0.9 | 1.413 / 1.376 |

   The large gaps all involve Adam at lr 0.01, which also has the lowest faithfulness at 10%. Among
   settings that perform alike the gap is at most 2.3 components at 20%.

5. **Across optimizers at other lrs** (kind `mixed`, 30 pairs per size): changed in 29 of 30 at both
   sizes; the largest gap is 9.8 components at 10% and 18.4 at 20%.

The picture matches the small models (`reports/optim/lr/`): seeds move the circuit most, the
optimizer at a reasonable lr moves it by a few components, and a poorly chosen lr moves it more.
