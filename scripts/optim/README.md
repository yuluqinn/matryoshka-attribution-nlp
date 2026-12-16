# Does the optimizer choose the circuit?

Course project (Yulu Qin, Yuqi Tu). With the model and task fixed, **how much do the top-k
components that MAttr selects depend on the seed, the optimizer and the learning rate?** This
directory holds the run definitions, the SGE launcher and the analysis. All runs are done; the
results are in `reports/optim/`, and the [top-level README](../../README.md) summarizes the findings
and shows how to reproduce them without SGE.

| Question | Runs | Analysis |
|---|---|---|
| Seed | 20 Adam seeds (18 in the pilot), IOI on GPT-2 small and Qwen2.5-0.5B | `seed_variance.py` |
| Optimizer | SGD, Adam ε=1e-8, Adam ε=1e-2, at their base lr; then Muon | `overlap.py compare` |
| Learning rate | SGD {1, 3, 10}, Adam ε=1e-8 {0.01, 0.05, 0.2}, Muon {0.3, 1, 3} | `overlap.py compare` |
| A larger model | Qwen2.5-7B with the recipe, 500 and 5000 steps, the same 20 seeds | `seed_variance.py --model qwen2.5-7b` |
| Optimizer and learning rate on the larger model | the 9 other settings on Qwen2.5-7B, 500 steps, the same 20 seeds | `overlap.py compare --models qwen2.5-7b` (writes `compare_qwen2.5-7b*.csv`) |

## Conventions

| | |
|---|---|
| Recipe | the paper's headline node recipe: soft top-k, temperature 0.5, uniform k, 500 steps, interchange patching, `--include-input`, train → validation |
| Setting | an (arm, lr) pair, e.g. `sgd_lr3`. Arms, base lrs and grids are in `configs.ARMS` |
| Seeds | 42–51 (Yuqi) and 10000–10009 (Yulu), so 20 per setting (`configs.SEED_BLOCKS`). Each of us submits our own block. A seed changes the data order and the k draws; scores start at zero |
| Circuit | MIB's: the top `int(p * N)` nodes, **input node included**. `--exclude-input` drops it and writes to files ending in `_noinput`, so the two conventions never share a file |
| Sizes | 1, 2, 5, 10, 20% of nodes. **10% and 20% decide** (`PRIMARY_PCTS`) |
| Overlap | Jaccard index, averaged over pairs of runs with different seeds |
| Decision | the circuit changed at p if the 90% bootstrap CI of (within − cross overlap) excludes 0 |

Notes on the decision rule:
- **It is sensitive.** On the 18 Adam seeds, with five per group, it wrongly reports a change in at
  most 2% of random splits of one setting. Swapping one fixed core component in one group (of 15,
  31, 36 or 72) is reported in 90–100% of them, and we now run 20 seeds. So a "changed" can be a
  single component: read the gap, and `extra_swapped`, which is the gap in components.
- **"Not detected" is not "the same".** The rule has no equivalence margin.
- **Look at performance first.** Each row has both settings' CPR and faithfulness. A learning rate
  that trains badly also changes the circuit.
- **Failed runs.** Some runs push the input node to the bottom of the ranking, which makes
  faithfulness 0 at every compared size (`overlap.failed`: the input node is outside the 20%
  circuit). On GPT-2 this happened with SGD lr ≥ 3 and Muon lr ≥ 1. Each comparison row counts
  them; `overlap.py compare --drop-failed` leaves them out and writes `compare_nofail.csv`.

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
results/optim/       results is a symlink into the team directory, so both clones share it
  circuits.csv                     ONE ROW PER RUN: config, performance and the component set at every
                                   k (k01..k50, `;`-joined, rank order) plus the full ranking
  node/<arm>_lr<lr>[_steps<n>]/s<seed>/    eval_mib outputs + <task>_<model>_snapshots.pt
  smoke/  manifests/  analysis/    analysis/ holds every CSV the scripts write
logs/optim/          also a symlink: SGE task logs, <manifest>/line<NNN>.log per run, GPU samples
```

`node/adam8_lr0.05/s10000` to `s10009` are Yulu's Adam runs, made by
`scripts/mib/launch/seeds_ioi.qsub`: symlinks into `results/opt/`, without snapshots (10008 and 10009
are linked once they finish). `configs.EXTERNAL` keeps them out of the job lists, and
`make_manifest.py` refuses any other run that would write through a symlink into a directory that
is not yours. Yulu's 500-step 7B runs do go through these links, into her own directories: files are
named by model, so they sit beside the GPT-2 and Qwen2.5-0.5B files and replace nothing.

## Your own files: `local.env`

`configs.py` is shared and names nobody's directories. Each of us keeps a gitignored `local.env` in
the root of our own clone (template: `local.env.example`), and `configs.py` and `array.qsub` point
at it:

| In your `local.env` | What it is | Default |
|---|---|---|
| `MATTR_OPTIM_OWNER` | who you are, a key of `SEED_BLOCKS`; decides your seeds | your SCC username |
| `MATTR_OPTIM_MANIFESTS` | where your job lists go | `results/optim/manifests/<owner>/` |
| `MATTR_OPTIM_LOGS` | where your job logs go | `logs/optim/<owner>/` |
| `MATTR_OPTIM_RESULTS` | the results root. **Leave it unset**: results are shared, so that they can be compared | `results/optim/` |

An environment variable of the same name wins over `local.env`. `make_manifest.py` finds the
`local.env` of the clone it is in, whatever the clone is called, and prints who it took you for.

Why job lists are personal: a list holds absolute paths of the clone that wrote it, and a queued job
reads its line when it starts. If both of us wrote one shared list, the second would replace the
first, and the first person's queued jobs would go to a clone they cannot read.

## Phases

Run everything from the repo root, in a shell that has sourced the team environment
(`source /projectnb/cs599b1/projects/mattr-optim/env.sh`). Each phase is the same three steps:

```bash
uv run python scripts/optim/make_manifest.py <phase>           # writes YOUR runs, prints qsub lines
<paste the mkdir and qsub lines>
uv run python scripts/optim/make_manifest.py <phase> --status  # done / total, both of us
```

`--only` keeps some settings: `lr --only sgd` is SGD at all three lrs, `lr --only sgd_lr3` is one of
them. The list is then called `lr-sgd.<model>.tsv`.

Don't rewrite a list while its array is queued: tasks find their lines by number when they start. In
one clone, with unchanged configs, regenerating gives the same file.

Jobs go to project `cs599b1` (`array.qsub`). Another project you belong to can open other queues:
`qsub -P <project> ...` at submission, or `qalter -P <project> <job>` while it waits. Every job asks
for 4 cores (`PACKING`), because on SCC a 1-core job waits behind every multi-core one. Tasks read
models and datasets offline from the team cache, so download new ones on a login node first.

| Phase | New runs | Yuqi / Yulu | GPU time of the new runs | State (2026-12-16) |
|---|---|---|---|---|
| `smoke` | 8 | 4 / 4 | about 1 h each | done |
| `lr --only sgd` | 120 | 60 / 60 | 35.5 h (17.8 h each) | done |
| `optim` without SGD | 40 | 20 / 20 | 11.8 h | done |
| `lr` without SGD and `optim` | 200 | 100 / 100 | 59.2 h | done; results in `reports/optim/lr/` |
| `big` | 40 | 20 / 20 | about 32 h, 16 h each (45 and 50 min per run, jobs 9152930, 9197286) | done; results in `reports/optim/big/` |
| `biglr` | 180 | 90 / 90 | about 135 h, 68 h each (45 min per run) | done; results in `reports/optim/biglr/` |

Times are for an L40S: 12.5 min per GPT-2 run and 23 min per Qwen2.5-0.5B run, nearly all of it MIB
evaluation. The SGD and Muon runs of `smoke` are also `lr` runs.

1. **`smoke`**, what has never run on a GPU. Check:
   - [ ] the Muon log line says it sees 1x157, with 0 other scores;
   - [ ] `overlap.py rerun` is exact for `rerun_adam8` s10000 (Yulu's Adam runs came from another
         launcher) and for `rerun_adam8_cu126` s42 (GPT-2's Adam runs 42–51 ran on cu130 torch, new
         runs use cu126). If one isn't exact, that block of Adam runs has to be rerun here;
   - [x] Qwen2.5-7B loads and evaluates (job 9018571, evaluation batch 4; the default batch ran out
         of GPU memory). `PACKING` holds what it needs: 2 h and at least 12 cores x 8 GB (it asks
         for 16, see `biglr`). The weights are in the team cache.
2. **`lr --only sgd`**, then `summarize.py` and `overlap.py compare --arms sgd adam8`. This is the
   first answer: SGD at its base lr 3 against Adam, and whether lr 1 and 10 change it.
3. **`optim`** and **`lr`**, for the other settings, then `overlap.py compare` again. Its last table
   asks whether an optimizer effect persists across learning rates.
4. **`big`**, then, with `--seeds $(seq 42 51) $(seq 10000 10009)`, `seed_variance.py --model
   qwen2.5-7b` and the same with `--steps 5000`. At one p, models have different k (36 of 361 nodes, 81 of 813), so compare
   the `--ks` rows too. 7B is evaluated on 1000 prompts; its CPR is not comparable with the others'.
5. **`biglr`**, the optimizer and learning-rate comparison on Qwen2.5-7B: every setting of `lr`
   except Adam at lr 0.05, which `big` made. Generate it with `--tc 5`. Both `big` arrays ran one
   task at a time, 16 h for 20 runs each: a 12-core job fits no `*-pub` queue (they have `omp16`,
   not `omp12`), and the shared `l40s` queue gives one user 16 slots. 7B jobs now ask for 16 cores,
   so one runs in `l40s` and up to four more in a `*-pub` queue that has L40S cards, when one is
   open. Do not count on it: on 2026-12-11 `cds-gpu-pub` was disabled on every node (state `d` in
   `qstat -f -q cds-gpu-pub`, though `qgpus -v` showed its cards as free), `ece-pub`, `csgpu-pub`
   and `cuigpu-pub` had `h_rt` 00:01:00, and only `czcb-buyin-pub` (one node, 2 cards) took tasks,
   so 3 ran at a time (job 9217349). At one at a time, a seed of the 9 settings takes about 7.5 h.
   The list goes seed by seed, so a part of it is still whole seeds of every setting.
   A run on a `czcb-buyin-pub` node with 16 cores gave bit-identical scores and evaluation to the
   12-core `l40s` run of 2026-11-30 (`smoke/tiny_qwen2.5-7b_pub16` against `smoke/tiny_qwen2.5-7b`).
   One of the first 14 tasks died in 45 s with `FileExistsError` on the dataset cache's lock file
   (line 50, SGD lr 3, seed 47): several tasks had started in the same second. `array.qsub` now
   tries that error again, but an array submitted before the fix runs the old copy of the script,
   so when it ends, run `make_manifest.py biglr --status`, and if runs are missing, generate and
   submit again: finished lines are skipped.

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
