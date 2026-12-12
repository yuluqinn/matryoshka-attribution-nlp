# Qwen2.5-7B: optimizers and learning rates, seeds 42–51 (partial)

A snapshot, taken on 2026-12-12, of Yuqi's half of the `biglr` phase (`scripts/optim/README.md`):
IOI on Qwen2.5-7B (813 scored nodes), 10 settings, 10 seeds, 500 steps, 100 runs.

**This is half of the data.** Yulu's seeds (10000–10009) are still running. Whether an optimizer or
a learning rate changes the circuit is not answered here: that needs `overlap.py compare` on all 20
seeds. This page covers performance and the input node's rank only.

- **Files.** `perf.csv`: one row per run, in `summarize.py`'s columns. `circuits.csv`: the same 100
  runs' rows of the shared `results/optim/circuits.csv`, with each run's full ranking.
- **Live copies.** `/projectnb/cs599b1/projects/mattr-optim/results/optim/`. The raw run files stay
  there, in `node/<setting>/s<seed>/`.
- **Code.** The 90 new runs ran at `5a8af7e` (jobs 9217733 and 9217737). The 10 `adam8_lr0.05` runs
  are the 500-step runs of `reports/optim/big/`, at `f10eb5f`; `src/`, `scripts/mib/` and the lock
  file are the same in both commits. Environment `lm`, L40S GPUs, about 45 min per run.
- **To reproduce.** `make_manifest.py biglr --tc 5`, then the `qsub` lines it prints.
- **Four runs were resubmitted** (jobs 9226217–9226220): `muon_lr0.3` s44, `sgd_lr3` s45 and s47,
  `adam8_lr0.2` s46. They had stopped while loading the data, before training, with
  `FileExistsError` on a lock file in the shared dataset cache. Submitting the same line again was
  enough.

## Results

Mean ± sd over 10 seeds, on the first 1000 validation prompts, so not comparable with the smaller
models' numbers. `adam8` is Adam with ε = 1e-8, `adam2` with ε = 1e-2. Input rank is the input
node's place among the 813 nodes.

| Setting | CPR | Faithfulness at 5% | at 10% | at 20% | Input rank: median (range) |
|---|---|---|---|---|---|
| `sgd_lr1` | 1.431 ± 0.006 | 0.411 ± 0.072 | 1.395 ± 0.035 | 1.738 ± 0.009 | 2 (1–3) |
| `sgd_lr3` | 1.423 ± 0.010 | 0.359 ± 0.079 | 1.372 ± 0.048 | 1.726 ± 0.014 | 4 (1–8) |
| `sgd_lr10` | 1.404 ± 0.007 | 0.168 ± 0.045 | 1.332 ± 0.065 | 1.713 ± 0.008 | 17 (1–23) |
| `muon_lr0.3` | 1.426 ± 0.007 | 0.356 ± 0.094 | 1.375 ± 0.036 | 1.735 ± 0.008 | 3.5 (1–6) |
| `muon_lr1` | 1.412 ± 0.009 | 0.255 ± 0.084 | 1.345 ± 0.043 | 1.710 ± 0.027 | 11 (2–20) |
| `muon_lr3` | 1.374 ± 0.018 | 0.054 ± 0.033 | 1.214 ± 0.123 | 1.648 ± 0.040 | 23 (5–57) |
| `adam8_lr0.01` | 1.378 ± 0.005 | 0.066 ± 0.053 | 1.214 ± 0.026 | 1.700 ± 0.011 | 32.5 (20–40) |
| `adam8_lr0.05` | 1.419 ± 0.007 | 0.293 ± 0.091 | 1.352 ± 0.027 | 1.729 ± 0.007 | 13 (3–18) |
| `adam8_lr0.2` | 1.414 ± 0.009 | 0.360 ± 0.102 | 1.314 ± 0.054 | 1.709 ± 0.015 | 11 (5–19) |
| `adam2_lr0.05` | 1.420 ± 0.010 | 0.291 ± 0.108 | 1.351 ± 0.031 | 1.730 ± 0.006 | 13.5 (2–22) |

1. **No run fails.** The input node is in all 100 runs' 20% circuits (162 nodes); its worst rank is
   57. On GPT-2, 15 of the 80 runs with SGD lr ≥ 3 or Muon lr ≥ 1 failed (`reports/optim/lr/`).
2. **CPR depends more on the learning rate than on the optimizer.** At each optimizer's best
   learning rate, mean CPR is 1.419–1.431. Within one optimizer, it moves by 0.03 (SGD), 0.04 (Adam,
   ε = 1e-8) and 0.05 (Muon). The lowest are `muon_lr3` and `adam8_lr0.01`.
3. **SGD at lr 1 and Muon at lr 0.3 rank the input node highest.** For both optimizers, a larger
   learning rate puts it lower. For Adam, the smallest learning rate puts it lowest.

Faithfulness and CPR are coarse at 7B (`reports/optim/big/README.md`), and a CPR
difference of 0.01 is about one seed sd.
