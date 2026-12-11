# Qwen2.5-7B: how much do the seed and 10x longer training move the circuit?

A snapshot, taken on 2026-12-11, of the `big` phase (`scripts/optim/README.md`). It covers IOI on
Qwen2.5-7B (813 scored nodes) with the paper's node recipe, Adam (ε = 1e-8, lr 0.05), 20 seeds, each
trained for 500 and for 5000 steps: 40 runs. Every number below comes from the CSV files in this
directory.

- **Live copies.** `/projectnb/cs599b1/projects/mattr-optim/results/optim/` (`circuits.csv`,
  `analysis/`). The raw run files stay there.
- **Code.** Yuqi's runs ran at `f10eb5f`; Yulu's at `d91e86c` or `f10eb5f`. Between the two commits
  only seed lists, docs and `.gitignore` changed, not `src/`, `scripts/mib/` or the lock file. The
  analysis ran at `f10eb5f`:
  ```bash
  S="--model qwen2.5-7b --seeds $(seq 42 51) $(seq 10000 10009) --no-wandb"
  uv run python scripts/optim/seed_variance.py $S                 # seedvar_adam8_lr0.05_*
  uv run python scripts/optim/seed_variance.py $S --steps 5000    # seedvar_adam8_lr0.05_steps5000_*
  ```
  `steps_500_vs_5000.csv` was written by the snippet at the end of this file, which applies
  `overlap.py compare`'s rule to the two run lengths.

## Setup

- The paper's node recipe: soft top-k, T = 0.5, uniform k, interchange patching (`--mode iso`), input
  node scored, training on the train split.
- 7B is evaluated on the first 1000 validation prompts (`--eval-examples 1000`, batch 4), so its CPR
  is not comparable with GPT-2's and Qwen2.5-0.5B's, which use the whole split. The circuits
  themselves come from the training scores and do not depend on this.
- Seeds 42–51 (Yuqi, job 9197286) and 10000–10009 (Yulu; seed 10000 in job 9152930). All on L40S
  GPUs: about 45 min per 500-step run and 50 min per 5000-step run, 37.8 GB of GPU memory at peak.
- **The 500-step run is the start of the 5000-step run.** For every seed, the score snapshots of the
  two runs are identical at steps 50–500 (difference 0). Comparing a seed's 500- and 5000-step
  circuits therefore isolates the extra 4500 steps.
- `circuits.csv` also has the two 20-step smoke runs (`smoke/tiny_qwen2.5-7b`, seeds 42 and 10000).
- Circuit sizes follow MIB's `int(p * n)`: 8, 16, 40, 81 and 162 nodes at 1, 2, 5, 10 and 20%. The
  `_overlap_k` files use k = 15, 36 and 72, the sizes of GPT-2's 10% circuit and Qwen2.5-0.5B's 10%
  and 20% circuits. Overlap is the Jaccard index, input node included.

## Results

1. **No run fails.** The input node is in every run's 20% circuit: rank 3–26 after 500 steps (median
   12.5), 2–14 after 5000 (median 4). Longer training puts it in the 1% circuit for 17 of 20 seeds
   instead of 6.
2. **5000 steps train a little better, mostly at small sizes** (Table 1): CPR 1.421 → 1.434,
   faithfulness at 5% 0.34 → 0.45, with a third of the spread over seeds.
3. **Seed noise at 7B.** At 10%, two seeds' circuits differ in 7.6 of 81 components after 500 steps
   and 6.8 after 5000 (Table 2). Longer training makes small circuits much less seed-dependent (2%:
   Jaccard 0.49 → 0.78) but not the 20% circuit (0.815 → 0.805).
4. **At the same k, the seed matters more in 7B than in the smaller models** (Table 3). At k = 15,
   7B's seeds agree at 0.47 (500 steps) against GPT-2's 0.83; at k = 36 and 72, 0.74 and 0.83 against
   Qwen2.5-0.5B's 0.81 and 0.88. 5000 steps close most of the gap at 36 and 72, not at 15.
5. **Training 10x longer changes the circuit about as much as a new seed** (Table 4). A seed's
   500- and 5000-step circuits share Jaccard 0.807 at 10%: 8.6 of 81 components differ, more than
   between two seeds at either length (7.6, 6.8). By the report's rule (90% bootstrap CI of the gap
   above 0, cross pairs with different seeds) the two lengths differ at every size, by 1.6–1.9
   components beyond seed noise at 1–10% and 4.4 at 20%.
6. **The circuit is still moving at step 5000** (`_steps5000_traj.csv`). Overlap across seeds stops
   rising after about 1000 steps (0.83–0.86 at 10%), while each run's 10% circuit keeps changing:
   its overlap with the final circuit is 0.85 at step 1000, 0.87 at 3000 and 0.89 at 4500, so about
   5 components still change in the last 500 steps.

Read with care:
- **One setting, one task.** Adam at lr 0.05 on IOI only; the optimizer comparison was not run at 7B.
- **A "changed" is small.** At 10% the 500-vs-5000 gap beyond seed noise is 1.6 of 81 components.
- **Matched k crosses models** with 157, 361 and 813 nodes; k = 15 is 10% of GPT-2 but 1.8% of 7B.
- **Faithfulness and CPR are coarse.** Different circuits often get exactly the same value: seed
  10000's 500- and 5000-step circuits share Jaccard 0.82, 0.77 and 0.63 at 5, 20 and 50%, and their
  faithfulness there is identical to the last digit (`perf.csv`). This fits the model running in
  bfloat16, with the evaluation's means taken in that precision; Qwen2.5-0.5B's values show the
  same steps. So small differences in Table 1 are within rounding. Rankings and overlap are not
  affected.

### Table 1. Performance (20 seeds, mean ± sd, first 1000 validation prompts)

Per run: `perf.csv`, the 40 runs in `summarize.py`'s columns (accuracy included).

| | 500 steps | 5000 steps |
|---|---|---|
| CPR | 1.421 ± 0.008 | 1.434 ± 0.005 |
| Compactness | 0.411 ± 0.017 | 0.430 ± 0.008 |
| Faithfulness at 1% | 0.000 ± 0.001 | 0.008 ± 0.004 |
| at 2% | 0.012 ± 0.011 | 0.031 ± 0.008 |
| at 5% | 0.341 ± 0.106 | 0.449 ± 0.037 |
| at 10% | 1.352 ± 0.025 | 1.384 ± 0.039 |
| at 20% | 1.727 ± 0.010 | 1.736 ± 0.006 |

### Table 2. Overlap across seeds (mean Jaccard over 190 pairs, 90% CI; components that differ)

| Size | k | 500 steps | differ | 5000 steps | differ |
|---|---|---|---|---|---|
| 1% | 8 | 0.442 [0.400, 0.488] | 3.1 | 0.590 [0.507, 0.675] | 2.1 |
| 2% | 16 | 0.488 [0.459, 0.520] | 5.5 | 0.776 [0.746, 0.809] | 2.0 |
| 5% | 40 | 0.725 [0.705, 0.745] | 6.4 | 0.821 [0.802, 0.841] | 3.9 |
| 10% | 81 | 0.829 [0.818, 0.841] | 7.6 | 0.844 [0.834, 0.854] | 6.8 |
| 20% | 162 | 0.815 [0.802, 0.828] | 16.5 | 0.805 [0.789, 0.821] | 17.5 |

Spearman ρ of the full ranking, mean over pairs: 0.808 (500), 0.829 (5000). "Differ" is
k(1 − J)/(1 + J), the components two k-node circuits with Jaccard J do not share.

### Table 3. Overlap across seeds at matched k (Adam ε = 1e-8, lr 0.05, 20 seeds, 500 steps unless noted)

| k | Smaller model (from `reports/optim/lr/`) | its Jaccard | 7B, 500 steps | 7B, 5000 steps |
|---|---|---|---|---|
| 15 | GPT-2, 10% | 0.826 | 0.469 | 0.717 |
| 36 | Qwen2.5-0.5B, 10% | 0.810 | 0.743 | 0.788 |
| 72 | Qwen2.5-0.5B, 20% | 0.883 | 0.834 | 0.848 |

### Table 4. 500 vs 5000 steps (`steps_500_vs_5000.csv`)

| Size | k | within 500 | within 5000 | cross, other seed | same seed | gap [90% CI] | result | extra components | same seed: differ |
|---|---|---|---|---|---|---|---|---|---|
| 1% | 8 | 0.442 | 0.590 | 0.290 | 0.332 | 0.226 [0.143, 0.313] | changed | 1.85 | 4.0 |
| 2% | 16 | 0.488 | 0.776 | 0.503 | 0.537 | 0.130 [0.079, 0.186] | changed | 1.69 | 4.8 |
| 5% | 40 | 0.725 | 0.821 | 0.714 | 0.721 | 0.060 [0.042, 0.079] | changed | 1.57 | 6.5 |
| 10% | 81 | 0.829 | 0.844 | 0.803 | 0.807 | 0.034 [0.026, 0.042] | changed | 1.65 | 8.6 |
| 20% | 162 | 0.815 | 0.805 | 0.766 | 0.780 | 0.043 [0.033, 0.055] | changed | 4.40 | 20.0 |

gap = (within 500 + within 5000) / 2 − cross, bootstrapped over runs (10,000 resamples), as in
`overlap.py compare`. "Extra components" = differ(cross) − differ(mean within).

```python
# run from the repo root with `uv run python`; writes reports/optim/big/steps_500_vs_5000.csv
import csv, sys
sys.path.insert(0, "scripts/optim")
import configs as C
from overlap import bootstrap_gap, decide, load_node_scores, mean_cross, mean_within, swapped, top_set
runs = {st: {s: load_node_scores(f"{C.RESULTS}/node/{d}/s{s}/ioi_qwen2.5-7b_importances.json") for s in C.SEEDS}
        for st, d in ((500, "adam8_lr0.05"), (5000, "adam8_lr0.05_steps5000"))}
with open("reports/optim/big/steps_500_vs_5000.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["pct", "k", "within_500", "within_5000", "cross", "cross_same_seed", "gap", "ci_lo", "ci_hi",
                "result", "extra_swapped", "swapped_same_seed"])
    for p in C.COMPARE_PCTS:
        a, b = ({s: top_set(sc, p) for s, sc in runs[st].items()} for st in (500, 5000))
        k = len(next(iter(a.values())))
        wa, wb, c, cs = mean_within(a), mean_within(b), mean_cross(a, b), mean_cross(a, b, same_seed=True)
        gap, lo, hi = bootstrap_gap(a, b, n_boot=10000, ci=0.9)
        w.writerow([p, k] + [f"{x:.4f}" for x in (wa, wb, c, cs, gap, lo, hi)]
                   + [decide(lo, hi), f"{swapped(c, k) - swapped((wa + wb) / 2, k):.2f}", f"{swapped(cs, k):.2f}"])
```
