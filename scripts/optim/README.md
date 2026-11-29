# Does the optimizer choose the circuit?

Course project (Yulu Qin, Yuqi Tu). With the model and task fixed, **how much do the top-k
components that MAttr selects depend on the seed, the optimizer and the learning rate?** This
directory holds the run definitions, the SGE launcher and the analysis. It follows the project
plan of the midway report.

| Question | Runs | Analysis |
|---|---|---|
| Seed (done) | 18 Adam seeds, IOI on GPT-2 small and Qwen2.5-0.5B | `seed_variance.py` |
| Optimizer | SGD, Adam ε=1e-8, Adam ε=1e-2, at their base lr; then Muon | `overlap.py compare` |
| Learning rate | SGD {1, 3, 10}, Adam ε=1e-8 {0.01, 0.05, 0.2}, Muon {0.3, 1, 3} | `overlap.py compare` |
| A larger model | Qwen2.5-7B with the recipe, 500 and 5000 steps | `seed_variance.py --model qwen2.5-7b` |

## Conventions

| | |
|---|---|
| Recipe | the paper's headline node recipe: soft top-k, temperature 0.5, uniform k, 500 steps, interchange patching, `--include-input`, train → validation |
| Setting | an (arm, lr) pair, e.g. `sgd_lr3`. Arms, base lrs and grids are in `configs.ARMS` |
| Seeds | 10000–10004 for every setting. A seed changes the data order and the k draws; scores start at zero |
| Circuit | MIB's: the top `int(p * N)` nodes, **input node included**. `--exclude-input` drops it and writes to files ending in `_noinput`, so the two conventions never share a file |
| Sizes | 1, 2, 5, 10, 20% of nodes. **10% and 20% decide** (`PRIMARY_PCTS`) |
| Overlap | Jaccard index, averaged over pairs of runs with different seeds |
| Decision | the circuit changed at p if the 90% bootstrap CI of (within − cross overlap) excludes 0 |

Notes on the decision rule:
- **It is sensitive.** On the 18 Adam seeds, with five per group, it wrongly reports a change in at
  most 2% of random splits of one setting. Swapping one fixed core component in one group (of 15,
  31, 36 or 72) is reported in 90–100% of them. So a "changed" can be a single component: read
  the gap, and `extra_swapped`, which is the gap in components.
- **"Not detected" is not "the same".** The rule has no equivalence margin.
- **Look at performance first.** Each row has both settings' CPR and faithfulness. A learning rate
  that trains badly also changes the circuit.

Muon here sees the whole score vector as one 1 × N row (`--muon-block all`). A row has one singular
value, so Muon becomes momentum with a normalized step: 0.6964 · lr long with the Newton–Schulz
iteration, whatever the gradient's size. `--muon-block heads` keeps the older layers × heads
version with SGD elsewhere.

## Files

| File | What it does |
|---|---|
| `configs.py` | **The one place the study is defined**: cells, seeds, arms, lrs, paths, GPU type, packing |
| `make_manifest.py` | Writes one job list per (phase, model) and prints the `qsub` lines. `--status` shows progress |
| `launch/array.qsub` | SGE array runner: each task runs several manifest lines on one GPU, skips finished ones, and logs GPU use |
| `record_run.py` | Adds a run's row to `results/optim/circuits.csv` (called by `array.qsub`); `--rebuild` rescans everything |
| `summarize.py` | CPR, Compactness and faithfulness per setting |
| `seed_variance.py` | One setting, many seeds: overlap, selection frequency, training trajectory; logs to wandb |
| `overlap.py` | `compare`: within- vs cross-setting overlap, bootstrap CIs, decisions. `rerun`: determinism |
| `regime.py` | Adam's √v̂/ε regime, and when each circuit settles |
| `src/matryoshka_attribution/muon.py` | `BlockMuon` and the two blocks it can act on |
| `scripts/mib/eval_mib.py` | `--optimizer muon`, `--muon-*`, `--snapshot-every`, `--model qwen2.5-7b`. Off by default |
| `tests/test_optim.py` | CPU tests for all of the above |

```
results/optim/       results is a symlink into the team directory (collaborate.md), so both clones share it
  circuits.csv                     ONE ROW PER RUN: config, performance and the component set at every
                                   k (k01..k50, `;`-joined, rank order) plus the full ranking
  node/<arm>_lr<lr>[_steps<n>]/s<seed>/    eval_mib outputs + <task>_<model>_snapshots.pt
  smoke/  manifests/  analysis/    analysis/ holds every CSV the scripts write
logs/optim/          also a symlink: SGE task logs, <manifest>/line<NNN>.log per run, GPU samples
```

`node/adam8_lr0.05/s10000` to `s10007` are symlinks to Yulu's runs in `results/opt/`. They have no
snapshots. `make_manifest.py` refuses to write a manifest whose runs would write through them, and
the 7B model uses seeds 42–46 for the same reason.

## Phases

Run everything from the repo root, in a shell that has sourced the team environment
(`source /projectnb/cs599b1/projects/mattr-optim/env.sh`). Each phase is the same three steps:

```bash
uv run python scripts/optim/make_manifest.py <phase>           # writes manifests, prints qsub lines
<paste the qsub lines>
uv run python scripts/optim/make_manifest.py <phase> --status  # done / total
```

Don't rewrite a manifest while its array is queued: tasks find their lines by number when they
start. Regenerating one from unchanged configs gives the same file and is safe.

| Phase | Runs | New | GPT-2 / Qwen-0.5B / 7B new | GPU time of the new runs |
|---|---|---|---|---|
| `smoke` | 5 | 5 | 3 / 1 / 1 | about 1 h, 7B unknown |
| `optim` | 30 | 20 | 10 / 10 / – | about 6 h |
| `lr` (after `optim`) | 100 | 70 | 35 / 35 / – | about 21 h |
| `big` | 10 | 10 | – / – / 10 | unknown until `smoke` |

Times are for an L40S: 12.5 min per GPT-2 run and 23 min per Qwen2.5-0.5B run, nearly all of it MIB
evaluation. Two of the `smoke` runs (SGD and Muon on GPT-2) are also `optim` / `lr` runs.

1. **`smoke`**, what has never run on a GPU. Check:
   - [ ] the Muon log line says it sees 1x157, with 0 other scores;
   - [ ] `overlap.py rerun` is exact for seed 10000. SEEDS' Adam runs came from another launcher
         (`scripts/mib/launch/seeds_ioi.qsub`). If it isn't exact, rerun those five Adam seeds here;
   - [ ] Qwen2.5-7B loads and evaluates. Set its `h_rt` in `PACKING` from this run. Download the
         weights on a login node first (15 GB).
2. **`optim`**, then `summarize.py` and `overlap.py compare`. This is the first answer.
3. **`lr`**, then `overlap.py compare` again. Its last table asks whether an optimizer effect
   persists across learning rates.
4. **`big`**, then, with `--seeds 42 43 44 45 46`, `seed_variance.py --model qwen2.5-7b` and the same
   with `--steps 5000`. At one p, models have different k (36 of 361 nodes, 81 of 813), so compare
   the `--ks` rows too. 7B is evaluated on 1000 prompts; its CPR is not comparable with the others'.

## Cluster: one GPU type, one run at a time

- **Every job runs on an L40S** (`configs.GPU_TYPE`), so runs never differ by hardware.
- **Packing = several runs per task, one after another.** Each SGE array task runs `pack`
  manifest lines on its one GPU (`configs.PACKING`), so those runs share one queue wait. For more
  speed, spread the runs over more tasks (`--pack` smaller), and so over more GPUs. Runs never share
  a GPU: SCC GPUs are `Exclusive_Process`, so a second process fails at once with "CUDA-capable
  device(s) is/are busy or unavailable" (7 of 8 runs died this way in the 2026-11-07 test).
- Every task logs `nvidia-smi` samples for its own GPU to `logs/optim/<manifest>/task<i>.gpu.csv`,
  and its log ends with the mean utilisation and peak memory.
- One failing run does not stop the others in its task. Resubmitting the same array reruns only
  the lines whose output is missing.
- GPU quotas are per user and shared with your other jobs (`qquota -u $USER`). Keep `-tc` low.

## Pitfalls

- **Don't change defaults in `eval_mib.py` or `trainer.py`.** Add flags instead, or the paper's
  numbers stop reproducing.
- **Same-seed pairs are not independent.** Two settings with one seed share data order and k draws,
  so `overlap.py` leaves those pairs out of the cross overlap and reports them as `cross_paired`.
- **`record_run.py --rebuild` rewrites `commit`, `host` and `recorded_at`** of every row.
- **circuits.csv has two newer columns**, `muon_block` and `eval_examples`. An older clone's
  `record_run.py` drops them from the table when it writes, so both of us should be up to date.
