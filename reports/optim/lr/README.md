# Optimizer and learning-rate runs: do they select the same circuit?

A snapshot, taken on 2026-12-02, of the `optim` and `lr` phases (`scripts/optim/README.md`). It
covers IOI on GPT-2 small and Qwen2.5-0.5B: 10 settings (optimizer, learning rate) x 20 seeds x 2
models = 400 runs. Every number below comes from the CSV files in this directory.

- **Live copies.** `/projectnb/cs599b1/projects/mattr-optim/results/optim/` (`circuits.csv`,
  `analysis/`). The raw run files stay there.
- **Code.** `scripts/optim/` at `949ce4f` made every run; the analysis ran at the commit that adds
  this directory. Commands:
  ```bash
  uv run python scripts/optim/summarize.py                        # perf.csv
  uv run python scripts/optim/overlap.py compare                  # compare.csv
  uv run python scripts/optim/overlap.py compare --drop-failed    # compare_nofail.csv
  ```

## Setup

- The paper's node recipe (soft top-k, T = 0.5, uniform k, 500 steps, interchange patching, input
  node scored), training on train and evaluating on the whole validation split.
- Settings: SGD at lr 1, 3, 10; Adam with ε = 1e-8 at lr 0.01, 0.05, 0.2; Adam with ε = 1e-2 at lr
  0.05; Muon on the score vector as one 1 x N row (normalized momentum) at lr 0.3, 1, 3. The base
  lrs, used to compare optimizers, are SGD 3, both Adams 0.05 and Muon 1.
- Seeds 42–51 (Yuqi) and 10000–10009 (Yulu) for every setting. Adam ε = 1e-8 at lr 0.05 for
  seeds 10000–10009 came from `scripts/mib/launch/seeds_ioi.qsub`.
- All runs on L40S GPUs. Reruns are exact: the same seed gives the same scores across torch builds
  (cu130 and cu126), nodes and the two launchers (`overlap.py rerun`, seeds 42 and 10000).
- Eight runs failed at start-up on 2026-11-30 (a lock collision in the shared dataset cache). They
  were rerun with the same settings, reading the dataset offline.
- Circuits count the input node. The rule: a circuit changed between two settings if the 90%
  bootstrap CI of (mean within-setting Jaccard − mean cross-setting Jaccard) lies above 0. Cross
  pairs never share a seed. 10% and 20% decide; smaller sizes are in the CSVs.

## Results

1. **Some runs fail, and that depends on the optimizer and the step size.** On GPT-2, 15 of 200 runs
   push the input node to the bottom of the ranking. A circuit without the input node has
   faithfulness exactly 0, so these runs are useless at every compared size (CPR 0.25, or 1.30 for
   one Muon run whose input node ranks 50th). They occur only with large steps: SGD lr 3 (1 of 20)
   and lr 10 (3), Muon lr 1 (4) and lr 3 (7). No Adam run and no Qwen run fails. `overlap.failed`
   defines a failed run as one whose input node is outside its 20% circuit. We chose that
   definition after seeing these runs, and it picks out exactly the runs whose faithfulness is 0
   at every compared size.
2. **Adam's ε does not change the circuit.** ε = 1e-8 and ε = 1e-2 at lr 0.05 agree as well as two
   seeds of one setting, in both models and at both sizes, with CIs within ±0.01 (Table 2).
3. **SGD and Adam select different circuits in Qwen but not detectably in GPT-2.** In Qwen the
   difference is about 0.4 (10%) and 0.8–1.1 (20%) extra components per pair of runs, beyond seed
   noise. In GPT-2 the CI's upper end is at most 0.031 at 10% and 0.009 at 20%: any difference is
   under about a third of a component.
4. **Muon differs from Adam** in Qwen (0.7–2.0 components). In GPT-2 it differs at 20% by 0.2
   components with failed runs left out; with them kept, at 10% and 20% by 0.2–0.4. Muon and SGD
   are not detectably different in Qwen; in GPT-2 they differ only at 20% with failed runs left out
   (0.2 components).
5. **Larger steps make the seed matter more** (Table 4). Within-setting overlap falls as the lr
   grows, for every optimizer in Qwen (at 10%: SGD 0.79 → 0.72 → 0.64, Adam 0.85 → 0.81 → 0.69,
   Muon 0.76 → 0.66 → 0.56) and for SGD and Muon in GPT-2 (Adam: 0.86 → 0.83 → 0.83). In Jaccard
   terms these drops (0.1–0.2 in Qwen) are several times the largest optimizer gap (0.045).
6. **Learning rates that train poorly change the circuit the most.** Adam at lr 0.01 differs from
   the other Adam lrs by 0.9–4.5 components, but its CPR is also lower (GPT-2 1.800 vs 1.834, Qwen
   1.470 vs 1.556): it looks under-trained, not like an equally good alternative. The other lr pairs
   differ by 0–1.7 components, and the larger differences involve SGD lr 10 or Muon lr 3, which
   also lose CPR.

Read with care:
- **A "changed" can be small.** With 20 seeds the rule detects differences of a fraction of a
  component; read the gap in components.
- **"Not detected" is not "the same".** The rule has no equivalence margin.
- **Compare performance first** (Table 1). Settings with lower CPR or failed runs differ for a
  reason other than the optimizer's preference.
- **Many comparisons.** 24 optimizer rows and 36 lr rows at the two deciding sizes; expect a few
  false "changed" at the 5% level per direction.
- **Two models, one task, validation split.** Test-split numbers are not computed yet.
- **To decide together:** which version of Tables 2–3 the final report uses (all runs, or failed
  runs left out), and whether failure rate is reported as its own result.

### Table 1. Performance and failed runs (20 seeds each, validation)

| Setting | GPT-2 CPR | failed | Qwen2.5-0.5B CPR | failed |
|---|---|---|---|---|
| `sgd_lr1` | 1.840 ± 0.005 | 0 | 1.566 ± 0.017 | 0 |
| `sgd_lr3` | 1.761 ± 0.356 | 1 | 1.563 ± 0.021 | 0 |
| `sgd_lr10` | 1.594 ± 0.579 | 3 | 1.524 ± 0.037 | 0 |
| `adam8_lr0.01` | 1.800 ± 0.010 | 0 | 1.470 ± 0.009 | 0 |
| `adam8_lr0.05` | 1.834 ± 0.010 | 0 | 1.556 ± 0.012 | 0 |
| `adam8_lr0.2` | 1.832 ± 0.008 | 0 | 1.550 ± 0.018 | 0 |
| `adam2_lr0.05` | 1.835 ± 0.009 | 0 | 1.556 ± 0.008 | 0 |
| `muon_lr0.3` | 1.836 ± 0.010 | 0 | 1.552 ± 0.011 | 0 |
| `muon_lr1` | 1.558 ± 0.576 | 4 | 1.541 ± 0.020 | 0 |
| `muon_lr3` | 1.232 ± 0.740 | 7 | 1.493 ± 0.036 | 0 |

### Table 2. Optimizers, each at its base lr

Gap = within − cross Jaccard, 90% CI, then the gap in components. **changed** = CI above 0.

| Model | Pair | Size | All runs | Failed runs left out |
|---|---|---|---|---|
| GPT-2 | `sgd_lr3` vs `adam8_lr0.05` (1/0 failed) | 10% | +0.011 [-0.004, +0.029] +0.1 | +0.012 [-0.003, +0.031] +0.1 |
| GPT-2 | `sgd_lr3` vs `adam8_lr0.05` (1/0 failed) | 20% | +0.000 [-0.005, +0.008] +0.0 | +0.000 [-0.003, +0.005] +0.0 |
| GPT-2 | `sgd_lr3` vs `adam2_lr0.05` (1/0 failed) | 10% | +0.007 [-0.007, +0.026] +0.1 | +0.008 [-0.005, +0.027] +0.1 |
| GPT-2 | `sgd_lr3` vs `adam2_lr0.05` (1/0 failed) | 20% | +0.001 [-0.005, +0.009] +0.0 | +0.001 [-0.003, +0.006] +0.0 |
| GPT-2 | `sgd_lr3` vs `muon_lr1` (1/4 failed) | 10% | +0.018 [-0.003, +0.049] +0.2 | +0.011 [-0.003, +0.028] +0.1 |
| GPT-2 | `sgd_lr3` vs `muon_lr1` (1/4 failed) | 20% | +0.013 [-0.003, +0.036] +0.3 | +0.010 [+0.001, +0.021] +0.2 **changed** |
| GPT-2 | `adam8_lr0.05` vs `adam2_lr0.05` | 10% | -0.001 [-0.007, +0.008] -0.0 | -0.001 [-0.007, +0.008] -0.0 |
| GPT-2 | `adam8_lr0.05` vs `adam2_lr0.05` | 20% | +0.000 [-0.003, +0.004] +0.0 | +0.000 [-0.003, +0.004] +0.0 |
| GPT-2 | `adam8_lr0.05` vs `muon_lr1` (0/4 failed) | 10% | +0.023 [+0.003, +0.051] +0.2 **changed** | +0.014 [-0.001, +0.033] +0.1 |
| GPT-2 | `adam8_lr0.05` vs `muon_lr1` (0/4 failed) | 20% | +0.020 [+0.003, +0.045] +0.4 **changed** | +0.010 [+0.001, +0.021] +0.2 **changed** |
| GPT-2 | `adam2_lr0.05` vs `muon_lr1` (0/4 failed) | 10% | +0.026 [+0.005, +0.055] +0.3 **changed** | +0.015 [-0.000, +0.033] +0.1 |
| GPT-2 | `adam2_lr0.05` vs `muon_lr1` (0/4 failed) | 20% | +0.020 [+0.004, +0.045] +0.4 **changed** | +0.011 [+0.002, +0.021] +0.2 **changed** |
| Qwen2.5-0.5B | `sgd_lr3` vs `adam8_lr0.05` | 10% | +0.017 [+0.006, +0.029] +0.4 **changed** | +0.017 [+0.006, +0.029] +0.4 **changed** |
| Qwen2.5-0.5B | `sgd_lr3` vs `adam8_lr0.05` | 20% | +0.019 [+0.011, +0.028] +0.8 **changed** | +0.019 [+0.011, +0.028] +0.8 **changed** |
| Qwen2.5-0.5B | `sgd_lr3` vs `adam2_lr0.05` | 10% | +0.019 [+0.008, +0.032] +0.4 **changed** | +0.019 [+0.008, +0.032] +0.4 **changed** |
| Qwen2.5-0.5B | `sgd_lr3` vs `adam2_lr0.05` | 20% | +0.025 [+0.017, +0.033] +1.1 **changed** | +0.025 [+0.017, +0.033] +1.1 **changed** |
| Qwen2.5-0.5B | `sgd_lr3` vs `muon_lr1` | 10% | +0.005 [-0.003, +0.014] +0.1 | +0.005 [-0.003, +0.014] +0.1 |
| Qwen2.5-0.5B | `sgd_lr3` vs `muon_lr1` | 20% | +0.005 [-0.003, +0.015] +0.2 | +0.005 [-0.003, +0.015] +0.2 |
| Qwen2.5-0.5B | `adam8_lr0.05` vs `adam2_lr0.05` | 10% | +0.000 [-0.004, +0.005] +0.0 | +0.000 [-0.004, +0.005] +0.0 |
| Qwen2.5-0.5B | `adam8_lr0.05` vs `adam2_lr0.05` | 20% | +0.001 [-0.002, +0.004] +0.0 | +0.001 [-0.002, +0.004] +0.0 |
| Qwen2.5-0.5B | `adam8_lr0.05` vs `muon_lr1` | 10% | +0.028 [+0.016, +0.041] +0.7 **changed** | +0.028 [+0.016, +0.041] +0.7 **changed** |
| Qwen2.5-0.5B | `adam8_lr0.05` vs `muon_lr1` | 20% | +0.036 [+0.026, +0.048] +1.6 **changed** | +0.036 [+0.026, +0.048] +1.6 **changed** |
| Qwen2.5-0.5B | `adam2_lr0.05` vs `muon_lr1` | 10% | +0.032 [+0.020, +0.044] +0.8 **changed** | +0.032 [+0.020, +0.044] +0.8 **changed** |
| Qwen2.5-0.5B | `adam2_lr0.05` vs `muon_lr1` | 20% | +0.045 [+0.036, +0.055] +2.0 **changed** | +0.045 [+0.036, +0.055] +2.0 **changed** |

### Table 3. Learning rates within one optimizer

Gap = within − cross Jaccard, 90% CI, then the gap in components. **changed** = CI above 0.

| Model | Pair | Size | All runs | Failed runs left out |
|---|---|---|---|---|
| GPT-2 | `sgd_lr1` vs `sgd_lr3` (0/1 failed) | 10% | +0.002 [-0.008, +0.016] +0.0 | +0.002 [-0.007, +0.014] +0.0 |
| GPT-2 | `sgd_lr1` vs `sgd_lr3` (0/1 failed) | 20% | +0.003 [-0.003, +0.011] +0.1 | +0.003 [-0.001, +0.009] +0.1 |
| GPT-2 | `sgd_lr1` vs `sgd_lr10` (0/3 failed) | 10% | +0.022 [-0.001, +0.054] +0.2 | +0.009 [-0.006, +0.029] +0.1 |
| GPT-2 | `sgd_lr1` vs `sgd_lr10` (0/3 failed) | 20% | +0.017 [+0.002, +0.042] +0.3 **changed** | +0.009 [+0.001, +0.018] +0.2 **changed** |
| GPT-2 | `sgd_lr3` vs `sgd_lr10` (1/3 failed) | 10% | +0.008 [-0.011, +0.036] +0.1 | +0.004 [-0.009, +0.020] +0.0 |
| GPT-2 | `sgd_lr3` vs `sgd_lr10` (1/3 failed) | 20% | +0.006 [-0.008, +0.028] +0.1 | +0.003 [-0.003, +0.010] +0.1 |
| GPT-2 | `adam8_lr0.01` vs `adam8_lr0.05` | 10% | +0.180 [+0.143, +0.219] +1.8 **changed** | +0.180 [+0.143, +0.219] +1.8 **changed** |
| GPT-2 | `adam8_lr0.01` vs `adam8_lr0.05` | 20% | +0.060 [+0.042, +0.079] +1.0 **changed** | +0.060 [+0.042, +0.079] +1.0 **changed** |
| GPT-2 | `adam8_lr0.01` vs `adam8_lr0.2` | 10% | +0.216 [+0.183, +0.251] +2.2 **changed** | +0.216 [+0.183, +0.251] +2.2 **changed** |
| GPT-2 | `adam8_lr0.01` vs `adam8_lr0.2` | 20% | +0.055 [+0.037, +0.074] +0.9 **changed** | +0.055 [+0.037, +0.074] +0.9 **changed** |
| GPT-2 | `adam8_lr0.05` vs `adam8_lr0.2` | 10% | +0.007 [-0.006, +0.024] +0.1 | +0.007 [-0.006, +0.024] +0.1 |
| GPT-2 | `adam8_lr0.05` vs `adam8_lr0.2` | 20% | +0.008 [+0.001, +0.018] +0.1 **changed** | +0.008 [+0.001, +0.018] +0.1 **changed** |
| GPT-2 | `muon_lr0.3` vs `muon_lr1` (0/4 failed) | 10% | +0.025 [+0.003, +0.057] +0.3 **changed** | +0.009 [-0.004, +0.025] +0.1 |
| GPT-2 | `muon_lr0.3` vs `muon_lr1` (0/4 failed) | 20% | +0.013 [-0.002, +0.037] +0.3 | +0.006 [-0.003, +0.016] +0.1 |
| GPT-2 | `muon_lr0.3` vs `muon_lr3` (0/7 failed) | 10% | +0.126 [+0.080, +0.181] +1.6 **changed** | +0.073 [+0.043, +0.104] +0.8 **changed** |
| GPT-2 | `muon_lr0.3` vs `muon_lr3` (0/7 failed) | 20% | +0.071 [+0.032, +0.124] +1.6 **changed** | +0.025 [+0.013, +0.039] +0.5 **changed** |
| GPT-2 | `muon_lr1` vs `muon_lr3` (4/7 failed) | 10% | +0.037 [+0.004, +0.084] +0.5 **changed** | +0.027 [+0.006, +0.051] +0.3 **changed** |
| GPT-2 | `muon_lr1` vs `muon_lr3` (4/7 failed) | 20% | +0.020 [-0.007, +0.065] +0.5 | +0.012 [+0.000, +0.026] +0.2 **changed** |
| Qwen2.5-0.5B | `sgd_lr1` vs `sgd_lr3` | 10% | +0.004 [-0.002, +0.012] +0.1 | +0.004 [-0.002, +0.012] +0.1 |
| Qwen2.5-0.5B | `sgd_lr1` vs `sgd_lr3` | 20% | +0.011 [+0.004, +0.019] +0.5 **changed** | +0.011 [+0.004, +0.019] +0.5 **changed** |
| Qwen2.5-0.5B | `sgd_lr1` vs `sgd_lr10` | 10% | +0.030 [+0.017, +0.044] +0.7 **changed** | +0.030 [+0.017, +0.044] +0.7 **changed** |
| Qwen2.5-0.5B | `sgd_lr1` vs `sgd_lr10` | 20% | +0.032 [+0.018, +0.049] +1.5 **changed** | +0.032 [+0.018, +0.049] +1.5 **changed** |
| Qwen2.5-0.5B | `sgd_lr3` vs `sgd_lr10` | 10% | +0.011 [+0.000, +0.023] +0.3 **changed** | +0.011 [+0.000, +0.023] +0.3 **changed** |
| Qwen2.5-0.5B | `sgd_lr3` vs `sgd_lr10` | 20% | +0.006 [-0.005, +0.020] +0.3 | +0.006 [-0.005, +0.020] +0.3 |
| Qwen2.5-0.5B | `adam8_lr0.01` vs `adam8_lr0.05` | 10% | +0.073 [+0.061, +0.085] +1.6 **changed** | +0.073 [+0.061, +0.085] +1.6 **changed** |
| Qwen2.5-0.5B | `adam8_lr0.01` vs `adam8_lr0.05` | 20% | +0.109 [+0.097, +0.121] +4.5 **changed** | +0.109 [+0.097, +0.121] +4.5 **changed** |
| Qwen2.5-0.5B | `adam8_lr0.01` vs `adam8_lr0.2` | 10% | +0.063 [+0.048, +0.078] +1.5 **changed** | +0.063 [+0.048, +0.078] +1.5 **changed** |
| Qwen2.5-0.5B | `adam8_lr0.01` vs `adam8_lr0.2` | 20% | +0.100 [+0.084, +0.116] +4.5 **changed** | +0.100 [+0.084, +0.116] +4.5 **changed** |
| Qwen2.5-0.5B | `adam8_lr0.05` vs `adam8_lr0.2` | 10% | +0.013 [+0.004, +0.022] +0.3 **changed** | +0.013 [+0.004, +0.022] +0.3 **changed** |
| Qwen2.5-0.5B | `adam8_lr0.05` vs `adam8_lr0.2` | 20% | +0.018 [+0.011, +0.025] +0.8 **changed** | +0.018 [+0.011, +0.025] +0.8 **changed** |
| Qwen2.5-0.5B | `muon_lr0.3` vs `muon_lr1` | 10% | +0.007 [-0.001, +0.017] +0.2 | +0.007 [-0.001, +0.017] +0.2 |
| Qwen2.5-0.5B | `muon_lr0.3` vs `muon_lr1` | 20% | +0.013 [+0.005, +0.021] +0.6 **changed** | +0.013 [+0.005, +0.021] +0.6 **changed** |
| Qwen2.5-0.5B | `muon_lr0.3` vs `muon_lr3` | 10% | +0.045 [+0.032, +0.057] +1.2 **changed** | +0.045 [+0.032, +0.057] +1.2 **changed** |
| Qwen2.5-0.5B | `muon_lr0.3` vs `muon_lr3` | 20% | +0.036 [+0.023, +0.051] +1.7 **changed** | +0.036 [+0.023, +0.051] +1.7 **changed** |
| Qwen2.5-0.5B | `muon_lr1` vs `muon_lr3` | 10% | +0.017 [+0.006, +0.029] +0.5 **changed** | +0.017 [+0.006, +0.029] +0.5 **changed** |
| Qwen2.5-0.5B | `muon_lr1` vs `muon_lr3` | 20% | +0.005 [-0.004, +0.016] +0.3 | +0.005 [-0.004, +0.016] +0.3 |

### Table 4. Seed-to-seed overlap of each setting (mean Jaccard over its 190 seed pairs)

| Setting | GPT-2 10% | GPT-2 20% | GPT-2 10%, failed left out | Qwen 10% | Qwen 20% |
|---|---|---|---|---|---|
| `sgd_lr1` | 0.88 | 0.96 | 0.88 | 0.79 | 0.85 |
| `sgd_lr3` | 0.79 | 0.86 | 0.86 | 0.72 | 0.77 |
| `sgd_lr10` | 0.62 | 0.70 | 0.79 | 0.64 | 0.72 |
| `adam8_lr0.01` | 0.86 | 0.95 | 0.86 | 0.85 | 0.94 |
| `adam8_lr0.05` | 0.83 | 0.94 | 0.83 | 0.81 | 0.88 |
| `adam8_lr0.2` | 0.83 | 0.88 | 0.83 | 0.69 | 0.75 |
| `adam2_lr0.05` | 0.84 | 0.94 | 0.84 | 0.82 | 0.90 |
| `muon_lr0.3` | 0.86 | 0.91 | 0.86 | 0.76 | 0.85 |
| `muon_lr1` | 0.56 | 0.66 | 0.74 | 0.66 | 0.74 |
| `muon_lr3` | 0.32 | 0.43 | 0.55 | 0.56 | 0.68 |

## Files

- **`circuits.csv`**: the live table at the time of the snapshot, one row per run (407 rows: the
  400 runs, the earlier smoke and rerun copies). Same columns as `reports/optim/pilot/`, plus
  `muon_block` and `eval_examples`.
- **`perf.csv`**: one row per run: setting, seed, CPR, Compactness, faithfulness and accuracy at
  the ten MIB sizes, and `failed`.
- **`compare.csv`**, **`compare_nofail.csv`**: one row per (model, pair of settings, size): the
  pair's kind (`optimizer`, `lr`, `mixed`), the number of runs and failed runs per side, both
  within-setting overlaps, the cross overlap (and the same-seed one, `cross_paired`), the random
  baseline, the gap with its CI, the decision, `extra_swapped` (the gap in components) and both
  settings' CPR and faithfulness at that size. `_nofail` leaves failed runs out.

## Added 2026-12-04 (Yulu): seed variance at the collapse-free base lrs, Adam regime, summary page

Same 400 runs; analysis at `01ead50`. These complete the lr phase's analysis for both seed blocks.

- **`seedvar_<setting>_ioi_<model>_{overlap,overlap_k,freq,traj}.csv`** for `sgd_lr1`, `muon_lr0.3`,
  `adam8_lr0.05`, `adam2_lr0.05` on `gpt2` and `qwen2.5`, 20 seeds each
  (`seed_variance.py --arm <arm> --lr <lr> --model <model> --seeds 42..51 10000..10009 --no-wandb`):
  `overlap` = pairwise Jaccard between seeds at each size with its 90% CI, the random baseline, the
  5-seed subset sd and Spearman rho; `overlap_k` = the same at fixed node counts; `freq` = for each
  component, how many seeds' circuits contain it at each size, its mean rank and (GPT-2) its role in
  the published IOI circuit; `traj` = Jaccard across seeds and to the final circuit at every snapshot.
  Headline: on GPT-2, 12 of the 15 nodes of the 10% circuit are in all 20 seeds under SGD lr 1 and
  Muon lr 0.3 (9–10 under Adam), 8 of them published IOI heads; the optimizers differ in the order
  of the top three (Adam puts a8.h10 first in 20/20 seeds, SGD and Muon put m0 and the input node
  first), not in the set.
- **`regime_pct0.1.csv`** (`regime.py`, rerun with the 8 late SGD runs): per run and snapshot, the
  Jaccard of the 10% circuit with the final one, and for Adam r = sqrt(v)/eps. Adam eps 1e-8 is
  sign-like (median r about 2e6), eps 1e-2 mixed (r about 2); both select the same circuits.
- **`results.html`**: a one-page summary of everything above (performance, optimizer and lr gaps with
  CIs, collapse, consensus circuit, regime), with the figures drawn from these CSVs. Open it in a
  browser. It uses the collapse-free base lrs (SGD 1, Adam 0.05, Muon 0.3) for the optimizer
  comparison and adds the midterm plan's ±0.1 equivalence margin: at those lrs all 50 pairs of
  well-trained settings (GPT-2 20, Qwen 30) have both CI ends inside ±0.1 at 10% and 20%.

Collapsed runs, by seed (GPT-2; `perf.csv` column `failed`): sgd_lr3 10002; sgd_lr10 43, 10002, 10006;
muon_lr1 47, 10001, 10002, 10004; muon_lr3 43, 47, 48, 10002, 10004, 10006, 10009.
