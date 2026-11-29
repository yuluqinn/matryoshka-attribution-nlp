# Optimizer robustness of MAttr's top-k ordering

Course project (Yulu Qin, Yuqi Tu). The question: **when two optimizers give comparably
performing circuits of the same size, do they select the same components?** This directory
holds everything for that study: the run definitions, the SGE launcher, and the analysis.

| Hypothesis | Experiment | Analysis |
|---|---|---|
| (pilot) how much does the seed alone move the circuit? | Adam x 10 seeds + a same-seed rerun, IOI / GPT-2 and IOI / Qwen-2.5 | `seed_variance.py` |
| **H1**: on nodes, small SGD and Adam circuits overlap as much as two seeds of one optimizer | 3 arms (SGD, Adam ε=1e-8, Adam ε=1e-2) x 5 seeds x 6 MIB cells | `overlap.py h1` |
| **H2** (stretch): on neurons, raising Adam's ε from 1e-8 to 1e-2 increases its overlap with SGD | the same 3 arms on Llama-3.1-8B MLP neurons, addition task | `overlap.py h2`, `regime.py` |
| **H3** (extension): Muon's selected heads depend on an arbitrary within-layer head order | Muon x 5 seeds x 7 relabellings, IOI / GPT-2 | `overlap.py h3` |

## What this adds to the codebase

| File | What it does |
|---|---|
| `src/matryoshka_attribution/muon.py` | `BlockMuon`: Muon on the layers x heads block, SGD on everything else; `make_relabel_perm` for the H3 relabellings |
| `src/matryoshka_attribution/trainer.py` | `optimizer="muon"` and an `on_opt_step` hook. Existing calls behave exactly as before |
| `scripts/mib/eval_mib.py` | `--optimizer muon`, `--muon-*`, and `--snapshot-every N`, which saves scores, gradients and Adam's √v̂ every N steps. All of them are off by default |
| `scripts/optim/configs.py` | **The one place the study is defined**: cells, seeds, arms, LR grids, tuned LRs, paths, GPU type, packing |
| `scripts/optim/make_manifest.py` | Writes one job list per (phase, model) and prints the `qsub` lines. `--status` shows progress |
| `scripts/optim/launch/array.qsub` | SGE array runner: each task runs several manifest lines on one GPU, skips lines whose output exists, and logs GPU use |
| `scripts/optim/record_run.py` | Adds a run's row to `results/optim/circuits.csv` (called by `array.qsub`); `--rebuild` rescans everything |
| `scripts/optim/summarize.py` | CPR, Compactness, faithfulness at 1/2/5%; `--pick-lr` |
| `scripts/optim/seed_variance.py` | The pilot: overlap across seeds, per-component selection frequency, training trajectory |
| `scripts/optim/overlap.py` | Jaccard overlap, within- vs cross-optimizer gap, bootstrap CIs, equivalence decision |
| `scripts/optim/regime.py` | Adam's √v̂/ε regime, and how fast each circuit settles |
| `tests/test_optim.py` | CPU tests for all of the above (`uv run python -m pytest tests`) |

Run directories are keyed by arm, lr and seed, not by phase. The pilot's seeds 42–46 and the LR
phase's seed-42 runs at the chosen lr therefore double as runs of `main`.

```
results/optim/       results is a symlink into the team directory (collaborate.md), so both clones share it
  circuits.csv                     ONE ROW PER RUN: config, CPR / Compactness / faithfulness, and the
                                   component set at every k (k01..k50, `;`-joined, rank order) plus the
                                   full ranking. array.qsub adds each run as it finishes;
                                   `record_run.py --rebuild` regenerates it from the run directories.
  node/<arm>_lr<lr>/s<seed>/       eval_mib outputs + <task>_<model>_snapshots.pt
  muon/lr<lr>_<none|shared0|layer1..5>/s<seed>/
  neuron/<arm>_lr<lr>/s<seed>/     eval_sva outputs (H2)
  baselines/{circuits,eval}/       MIB-fork I x G and IG
  smoke/  manifests/  analysis/    analysis/ holds every CSV the scripts write
logs/optim/          also a symlink: SGE task logs, <manifest>/line<NNN>.log per run, GPU samples
```

## Cluster: one GPU type, one run at a time

- **Every job runs on an L40S** (`configs.GPU_TYPE`), so runs never differ by hardware. On
  2026-11-07 it was the largest pool this project can reach: about 110 cards across the shared
  nodes and the 12-hour `*-pub` queues, 48 GB each, which is enough for every model here. V100s
  (`academic-gpu`) also run the cu126 torch that `pyproject.toml` pins, but they are slower, and
  compared runs should share one GPU model.
- **Packing = several runs per task, one after another.** Each SGE array task runs `pack`
  manifest lines on its one GPU (`configs.PACKING`: 4 for GPT-2, 2 for Qwen, 1 for Gemma and
  Llama), so those runs share one queue wait. Runs never share a GPU. For more speed, spread the
  runs over more tasks (`--pack` smaller), and so over more GPUs. The packing test of 2026-11-07
  (IOI / GPT-2) is why:
  - **SCC GPUs are `Exclusive_Process`.** A second process on the same GPU fails immediately
    with "CUDA-capable device(s) is/are busy or unavailable" (7 of 8 runs started side by side
    died this way).
  - **Runs are evaluation-bound.** One GPT-2 run is about 1 min of start-up, 10 s of training
    (500 steps) and about 10 min of MIB evaluation (10 sizes x 10000 validation examples). During
    evaluation the GPU is about 94% busy and the run uses about 5 GB.

  Every task logs `nvidia-smi` samples for its own GPU to
  `logs/optim/<manifest>/task<i>.gpu.csv`, and its log ends with the mean utilisation and peak
  memory. Use them to set `pack` and `h_rt` for the larger models.
- One failing run does not stop the others in its task. Resubmitting the same array reruns only
  the lines whose output is missing.

## Decisions to confirm before Phase 4

These are the defaults in `configs.py` and `overlap.py`. Agree on them, or change them, before
looking at the main results. The pilot (Phase 2) is what they should be calibrated on.

| Decision | Default | Why |
|---|---|---|
| Cells | IOI x {GPT-2, Qwen2.5-0.5B, Gemma-2-2B}, MCQA x {Qwen, Gemma}, ARC-Easy x Gemma | proposal; the MIB node cells without Llama |
| Training recipe | paper headline: soft top-k, uniform k, 500 steps, `--include-input`, train → validation | proposal step (1) |
| Seeds | 42–46 (the pilot uses 42–51) | A seed changes data order and k draws; the scores always start at zero |
| Learning rate | per arm, the grid value with the best mean **validation CPR** over the 6 cells (seed 42). Starting values are the paper's (SGD 3.0, Adam 0.05) | one lr per optimizer, as in the paper |
| Circuit sizes | 1, 2, 5, 10, 20% of nodes, using MIB's rule `int(pct × n_scored)` | see the table below |
| Input node | **excluded** from compared circuits (`--include-input` keeps it) | the input node is the embeddings, not a mechanism component. In the first GPT-2 runs it ranked 5th-7th, so circuits of up to 5 nodes don't contain it; MIB then patches the input too, and faithfulness at 1-2% is exactly 0 |
| Cross-optimizer pairs | **different seeds only** | same-seed runs share data and k draws, which would favour cross pairs. Paired results are reported separately |
| Performance gate | both arms' mean validation faithfulness ≥ 0.5, and differing by ≤ 0.1 at that size | proposal: compare only comparably performing circuits |
| Equivalence | 90% bootstrap CI of the gap inside ±0.1 Jaccard (TOST, α = 0.05); 10k resamples over runs. Set the margin from the pilot's seed-to-seed spread, before running SGD | proposal's "CI within a margin" |

Circuit sizes in nodes, input included (MIB counts it). The compared circuit is one node smaller
when the input is dropped:

| Model | nodes | 1% | 2% | 5% | 10% | 20% |
|---|---|---|---|---|---|---|
| GPT-2 (12 x 12 heads) | 157 | 1 | 3 | 7 | 15 | 31 |
| Qwen2.5-0.5B (24 x 14) | 361 | 3 | 7 | 18 | 36 | 72 |
| Gemma-2-2B (26 x 8) | 235 | 2 | 4 | 11 | 23 | 47 |

The 1% and 2% sizes give only a handful of nodes, so a single swap moves Jaccard a lot. Read the
pooled rows, and treat 5–20% as the main sizes.

## Phases

Run everything from the repo root, in a shell that has sourced the team environment
(`source /projectnb/cs599b1/projects/mattr-optim/env.sh`). Each phase is the same three steps:

```bash
uv run python scripts/optim/make_manifest.py <phase>           # writes manifests, prints qsub lines
<paste the qsub lines>
uv run python scripts/optim/make_manifest.py <phase> --status  # done / total
qstat -u $USER                                                 # SGE queue
```

### Phase 0: one-time setup (each of us)

1. Follow `collaborate.md` → "Setup on SCC": source `env.sh`, link `results` and `logs` into
   the team directory, `cp local.env.example local.env` and set `WANDB_PROJECT` /
   `WANDB_ENTITY` in it, then run `bash scripts/setup.sh`. `array.qsub` loads its clone's
   `local.env` whatever the clone is called.
2. Sync both environments **on a login node**, so that array tasks never run `uv sync` at the
   same time (they run with `--no-sync`):
   ```bash
   uv sync
   UV_PROJECT_ENVIRONMENT=.venv-tl2 uv sync --no-default-groups --group tl2
   uv run python -m pytest tests
   ```
3. Hugging Face: gemma-2-2b and gpt2 are already in the team cache, and Qwen is not gated. H2
   needs access to `meta-llama/Llama-3.1-8B` and a token. Keep the token in your own files;
   never put it in the team directory.
4. H2 only: `git clone https://github.com/goodfire-ai/arithmetic-wild deps/arithmetic-wild`.

### Phase 1: smoke (8 runs)

```bash
uv run python scripts/optim/make_manifest.py smoke
```

Checks:
- [ ] All 8 runs finish. Each task log names the GPU it got. It should be an L40S.
- [ ] Note the wall-clock time per run (task logs) and the GPU use (`task<i>.gpu.csv`).
- [ ] The Muon shared-permutation control matches the plain layout:
      `uv run python scripts/optim/overlap.py rerun` (its Muon line should read 1.00).
- [ ] The Qwen and Gemma runs (20 steps) finish. The Gemma run proves the `tl2` environment works.
- [ ] The I x G baseline writes `baselines/circuits/EAP_patching_node/ioi_gpt2/importances.json`.

### Phase 2: pilot, seed variance (11 runs per cell)

The first real result, and the yardstick for H1: Adam (the paper's headline arm) with 10 seeds,
plus a rerun of seed 42, on each of `PILOT_CELLS`: IOI / GPT-2 (job 8511803, done 2026-11-07)
and IOI / Qwen-2.5 (same seeds and GPU type). SGD is left out on purpose, so that the
equivalence margin can be set from this before any optimizer comparison is seen.

```bash
uv run python scripts/optim/make_manifest.py pilot     # one manifest per model
uv run python scripts/optim/seed_variance.py                   # IOI / GPT-2, after its 11 finish
uv run python scripts/optim/seed_variance.py --model qwen2.5   # IOI / Qwen-2.5
```

`seed_variance.py` also logs the analysis to wandb (`--no-wandb` to skip): one run per cell,
`seedvar-<arm>_lr<lr>-<task>_<model>`, in the same group as the cell's training runs
(`<task>/<model>`, job type `seed-variance`). It holds the numbers below as summary values,
the three analysis CSVs and the cell's `circuits.csv` rows as tables, and charts of overlap by
size, selection frequency and the trajectory. Its run id is fixed, so rerunning the analysis
updates that run instead of adding one.

What `seed_variance.py` reports, and what to do with it:
1. **Determinism.** The same seed run twice. Jaccard 1.00 means reruns are exact. Anything
   lower is a ceiling on every later overlap; report it next to them.
2. **Performance spread.** CPR, Compactness and faithfulness at small sizes, as mean ± sd over
   seeds.
3. **Overlap across seeds** at each size, compared with random circuits of the same size. If it
   is high (say > 0.8 at 5–10%), circuits are seed-robust and H1 can be tested as planned. If it
   is near random, small circuits are not identifiable even within one optimizer. Then H1 has to
   be asked at larger sizes, or about selection frequencies instead of single runs.
4. **Seeds needed.** How much the mean overlap moves when only 5 of the 10 seeds are used. If the
   spread is small, 5 seeds per arm is enough for `main`.
5. **Selection frequency.** For each component, how many seeds' circuits contain it, plus its
   mean rank and the rank's spread, annotated with its role in the published IOI circuit. This
   separates a stable core from swappable fringe components.
6. **Trajectory.** Overlap across seeds over training. If it is still rising at step 500, part
   of the seed variance is under-training; consider more steps before `main`.

Also read the packing numbers here: time per run and mean GPU utilisation. Then adjust
`PACKING` in `configs.py`.

### Phase 3: learning rates (54 runs)

```bash
uv run python scripts/optim/make_manifest.py lr
uv run python scripts/optim/summarize.py --pick-lr     # after all 54 finish
```

Copy each pick into `TUNED_LR` in `configs.py` and record the change in the PR. If a pick is at
the edge of its grid, extend the grid first.

### Phase 4: main runs (90 runs) and baselines (12)

```bash
uv run python scripts/optim/make_manifest.py main
uv run python scripts/optim/make_manifest.py baselines
```

### Phase 5: H1 analysis (CPU, a login node is fine)

```bash
uv run python scripts/optim/summarize.py                   # performance table
uv run python scripts/optim/overlap.py h1                  # primary analysis
uv run python scripts/optim/overlap.py h1 --include-input  # robustness check
uv run python scripts/optim/overlap.py h1 --only heads     # robustness check
uv run python scripts/optim/regime.py                      # is Adam sign-like? when do circuits settle?
uv run python scripts/optim/seed_variance.py --arm sgd --seeds 42 43 44 45 46   # SGD's own seed spread
```

How to read the output:
- `decision = equivalent` at most sizes in the pooled rows supports H1. `cross<within` means
  the circuit depends on the optimizer. `not eligible` means the performance gate failed, so
  that size says nothing either way.
- `random` is the overlap of two random circuits of the same size. Compare `W` and `cross`
  against it, not against 0.
- `J_<arm>_ixg` and `J_<arm>_ig` show how close each optimizer's circuit is to a
  gradient method's. SGD moves scores in proportion to gradient size, so it should sit closer
  to I x G than sign-like Adam does.
- `regime.py` labels each Adam arm `sign-like`, `mixed` or `sgd-like`. If `adam2` is still
  sign-like at node level, ε = 1e-2 does not change Adam's behaviour there, and H2 can only be
  tested on neurons.

### Phase 6: H3, Muon relabelling (4 + 35 runs, GPT-2 only)

```bash
uv run python scripts/optim/make_manifest.py h3lr
uv run python scripts/optim/summarize.py --pick-lr     # -> MUON_TUNED_LR in configs.py
uv run python scripts/optim/make_manifest.py h3
uv run python scripts/optim/overlap.py h3
uv run python scripts/optim/overlap.py h3 --only heads
```

H3 is supported if `J relab` is clearly below 1, and more so if it is close to or below
`J seed`, which means relabelling moves the circuit about as much as reseeding does. The
`shared` column is the control and must be about 1.

### Phase 7: H2, neurons (8 + 15 runs, stretch)

```bash
uv run python scripts/optim/make_manifest.py h2lr      # pick H2_TUNED_LR from the run logs / jsons
uv run python scripts/optim/make_manifest.py h2
uv run python scripts/optim/overlap.py h2
```

The H2 overlap has no performance gate yet; `eval_sva`'s result JSONs have the numbers to
build one. `--log-grad-stats 100` writes |grad| percentiles to the job log, to compare with ε.

### Phase 8: test-split numbers for the report

Everything above is evaluated on validation, which we use for tuning and gating. For the report,
re-evaluate the saved circuits on the test split. `scripts/mib/reeval_mib_accauc.py` does this
from saved circuits without retraining. Check that it accepts our nested run directories before
relying on it.

## Compute budget

Runs, and the SGE tasks they pack into with the default `PACKING` (runs inside a task go one after another). A GPT-2 run takes about 12 min on an L40S, so the GPT-2 part of the pilot is about 3 tasks x 45 min:

| Phase | Runs | GPT-2 | Qwen | Gemma (tl2) | Llama | SGE tasks |
|---|---|---|---|---|---|---|
| smoke | 8 | 6 | 1 | 1 | – | 4 |
| pilot | 22 | 11 | 11 | – | – | 3 + 6 |
| lr | 54 | 9 | 18 | 27 | – | 3 + 9 + 27 |
| main | 90 (64 new after pilot + lr) | 15 | 30 | 45 | – | 4 + 15 + 45 |
| baselines | 12 | 2 | 4 | 6 | – | 1 + 2 + 6 |
| h3lr + h3 | 39 | 39 | – | – | – | 1 + 9 |
| h2lr + h2 | 23 | – | – | – | 23 | 23 |

Half of all H1 runs are Gemma, so Gemma's smoke timing decides the schedule. `make_manifest.py`
submits with `-tc 8` (at most 8 tasks at once); please keep it low on a shared cluster.

## Suggested split

- **Yuqi**: Phases 0–4 (getting runs through SGE, the pilot, LR picks), then H3.
- **Yulu**: baselines, Phase 5 analysis, then H2.
- Each of us reviews the other's PRs (`collaborate.md`). Changes to `configs.py` always go in a PR.

## Pitfalls

- **Gemma-2 must use the `tl2` environment.** `configs.ENV` handles this; don't remove it.
- **Don't change defaults in `eval_mib.py` or `trainer.py`.** Add flags instead, or the paper's
  numbers stop reproducing.
- **GPU nondeterminism.** If the pilot's rerun is not exactly 1.00, every overlap has a ceiling
  below 1. Report that ceiling next to `W`.
- **Muon has only been tested on CPU** (unit tests). The `--snapshot-every` path, wandb logging
  and the SGE request (`-P cs599b1 -l gpus=1 -l gpu_type=L40S`) worked on GPU in the packing
  test. The smoke phase is Muon's first GPU run: check that its log line prints the right
  layers x heads shape.
- **Never run two GPU processes on one GPU on SCC.** The GPUs are `Exclusive_Process`, so the
  second one dies at start. `array.qsub` runs its lines one after another.
