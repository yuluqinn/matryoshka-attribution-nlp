# Optimizer robustness of MAttr's top-k ordering

Course project (Yulu Qin, Yuqi Tu). The question: **when two optimizers give comparably
performing circuits of the same size, do they select the same components?** This directory
holds everything for that study: the run definitions, the SGE launcher, and the analysis.

| Hypothesis | Experiment | Analysis |
|---|---|---|
| **H1**: on nodes, small SGD and Adam circuits overlap as much as two seeds of one optimizer | 3 arms (SGD, Adam ε=1e-8, Adam ε=1e-2) x 5 seeds x 6 MIB cells | `overlap.py h1` |
| **H2** (stretch): on neurons, raising Adam's ε from 1e-8 to 1e-2 increases its overlap with SGD | the same 3 arms on Llama-3.1-8B MLP neurons, addition task | `overlap.py h2`, `regime.py` |
| **H3** (extension): Muon's selected heads depend on an arbitrary within-layer head order | Muon x 5 seeds x 7 relabellings, IOI / GPT-2 | `overlap.py h3` |

## What this adds to the codebase

| File | What it does |
|---|---|
| `src/matryoshka_attribution/muon.py` | `BlockMuon`: Muon on the layers x heads block, SGD on everything else; `make_relabel_perm` for the H3 relabellings |
| `src/matryoshka_attribution/trainer.py` | `optimizer="muon"` and an `on_opt_step` hook. Existing calls behave exactly as before |
| `scripts/mib/eval_mib.py` | `--optimizer muon`, `--muon-*`, and `--snapshot-every N`, which saves scores, gradients and Adam's √v̂ every N steps. All of them are off by default |
| `scripts/optim/configs.py` | **The one place the study is defined**: cells, seeds, arms, LR grids, tuned LRs, paths, GPU requests |
| `scripts/optim/make_manifest.py` | Writes one job list per (phase, model) and prints the `qsub` lines. `--status` shows progress |
| `scripts/optim/launch/array.qsub` | SGE array runner: task *i* runs line *i*, and skips it if its output exists |
| `scripts/optim/summarize.py` | CPR, Compactness, faithfulness at 1/2/5%; `--pick-lr` |
| `scripts/optim/overlap.py` | Jaccard overlap, within- vs cross-optimizer gap, bootstrap CIs, equivalence decision |
| `scripts/optim/regime.py` | Adam's √v̂/ε regime, and how fast each circuit settles |
| `tests/test_optim.py` | CPU tests for all of the above (`uv run python -m pytest tests`) |

Run directories are keyed by arm, lr and seed, not by phase. The LR phase's seed-42 run at the
chosen lr is therefore also the seed-42 run of `main`.

```
results/optim/                     (gitignored; $MATTR_OPTIM_RESULTS overrides the location)
  node/<arm>_lr<lr>/s<seed>/       eval_mib outputs + <task>_<model>_snapshots.pt
  muon/lr<lr>_<none|shared0|layer1..5>/s<seed>/
  neuron/<arm>_lr<lr>/s<seed>/     eval_sva outputs (H2)
  baselines/{circuits,eval}/       MIB-fork I x G and IG
  smoke/  manifests/  analysis/    analysis/ holds every CSV the scripts write
```

## Decisions to confirm before Phase 3

These are the defaults in `configs.py` and `overlap.py`. Agree on them, or change them, before
looking at the main results.

| Decision | Default | Why |
|---|---|---|
| Cells | IOI x {GPT-2, Qwen2.5-0.5B, Gemma-2-2B}, MCQA x {Qwen, Gemma}, ARC-Easy x Gemma | proposal; the MIB node cells without Llama |
| Training recipe | paper headline: soft top-k, uniform k, 500 steps, `--include-input`, train → validation | proposal step (1) |
| Seeds | 42–46 | A seed changes data order and k draws; the scores always start at zero |
| Learning rate | per arm, the grid value with the best mean **validation CPR** over the 6 cells (seed 42). Starting values are the paper's (SGD 3.0, Adam 0.05) | one lr per optimizer, as in the paper |
| Circuit sizes | 1, 2, 5, 10, 20% of nodes, using MIB's rule `int(pct × n_scored)` | see the table below |
| Input node | **excluded** from compared circuits (`--include-input` keeps it) | it is in nearly every circuit, and GPT-2's 1% circuit is the input node alone |
| Cross-optimizer pairs | **different seeds only** | same-seed runs share data and k draws, which would favour cross pairs. Paired results are reported separately |
| Performance gate | both arms' mean validation faithfulness ≥ 0.5, and differing by ≤ 0.1 at that size | proposal: compare only comparably performing circuits |
| Equivalence | 90% bootstrap CI of the gap inside ±0.1 Jaccard (TOST, α = 0.05); 10k resamples over runs | proposal's "CI within a margin" |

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

Run everything from the repo root. Each phase is the same three steps: generate the manifest,
submit the `qsub` lines it prints, then check progress.

```bash
uv run python scripts/optim/make_manifest.py <phase>           # writes manifests, prints qsub lines
mkdir -p logs/optim && <paste the qsub lines>
uv run python scripts/optim/make_manifest.py <phase> --status  # done / total
qstat -u $USER                                                 # SGE queue
```

Resubmitting the same manifest reruns only the lines whose output is missing.

### Phase 0: one-time setup (each of us)

1. Follow `collaborate.md` → "Setup on SCC" (uv, caches on projectnb, `bash scripts/setup.sh`).
2. Hugging Face: request access to `google/gemma-2-2b` (needed for H1) and
   `meta-llama/Llama-3.1-8B` (H2 only), then `export HF_TOKEN=...` in `~/.bashrc`.
3. Sync both environments **on a login node**, so that array tasks never run `uv sync` at the
   same time:
   ```bash
   uv sync
   UV_PROJECT_ENVIRONMENT=.venv-tl2 uv sync --no-default-groups --group tl2
   uv run python -m pytest tests
   ```
4. H2 only: `git clone https://github.com/goodfire-ai/arithmetic-wild deps/arithmetic-wild`.
5. **Shared results.** Our student directories are not readable by each other. Use one
   directory under the course's shared space and point both checkouts at it:
   ```bash
   mkdir -p /projectnb/cs599b1/projects/mattr-optim/optim     # once, by one of us
   ln -s /projectnb/cs599b1/projects/mattr-optim/optim results/optim   # in each checkout
   ```

### Phase 1: smoke (8 jobs)

```bash
uv run python scripts/optim/make_manifest.py smoke
```

Checks:
- [ ] All 8 jobs finish. Copy the wall-clock times from `logs/optim/` into `RESOURCES` in
      `configs.py` (h_rt), and adjust `gpu_memory` if anything ran out of memory.
- [ ] The first job's log shows `-P cs599b1`, the GPU request and `uv` all working.
- [ ] `uv run python scripts/optim/overlap.py rerun`: the Adam rerun and the Muon shared-permutation
      control should both show Jaccard 1.00. Anything lower is the GPU-nondeterminism floor for
      every later comparison. Write it down.
- [ ] The Qwen and Gemma runs (20 steps) finish. The Gemma run proves the `tl2` environment works.
- [ ] The I x G baseline writes `baselines/circuits/EAP_patching_node/ioi_gpt2/importances.json`.

### Phase 2: learning rates (54 jobs)

```bash
uv run python scripts/optim/make_manifest.py lr
uv run python scripts/optim/summarize.py --pick-lr     # after all 54 finish
```

Copy each pick into `TUNED_LR` in `configs.py` and record the change in the PR. If a pick is at
the edge of its grid, extend the grid first.

### Phase 3: main runs (90 jobs, 72 new) and baselines (12)

```bash
uv run python scripts/optim/make_manifest.py main
uv run python scripts/optim/make_manifest.py baselines
```

### Phase 4: H1 analysis (CPU, a login node is fine)

```bash
uv run python scripts/optim/summarize.py                   # performance table
uv run python scripts/optim/overlap.py h1                  # primary analysis
uv run python scripts/optim/overlap.py h1 --include-input  # robustness check
uv run python scripts/optim/overlap.py h1 --only heads     # robustness check
uv run python scripts/optim/regime.py                      # is Adam sign-like? when do circuits settle?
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

### Phase 5: H3, Muon relabelling (4 + 35 jobs, GPT-2 only)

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

### Phase 6: H2, neurons (8 + 15 jobs, 48 GB GPU, stretch)

```bash
uv run python scripts/optim/make_manifest.py h2lr      # pick H2_TUNED_LR from the run logs / jsons
uv run python scripts/optim/make_manifest.py h2
uv run python scripts/optim/overlap.py h2
```

The H2 overlap has no performance gate yet; `eval_sva`'s result JSONs have the numbers to
build one. `--log-grad-stats 100` writes |grad| percentiles to the job log, to compare with ε.

### Phase 7: test-split numbers for the report

Everything above is evaluated on validation, which we use for tuning and gating. For the report,
re-evaluate the saved circuits on the test split. `scripts/mib/reeval_mib_accauc.py` does this
from saved circuits without retraining. Check that it accepts our nested run directories before
relying on it.

## Compute budget

| Phase | Jobs | GPT-2 | Qwen | Gemma (tl2) | Llama |
|---|---|---|---|---|---|
| smoke | 8 | 6 | 1 | 1 | – |
| lr | 54 | 9 | 18 | 27 | – |
| main | 90 (72 new) | 15 | 30 | 45 | – |
| baselines | 12 | 2 | 4 | 6 | – |
| h3lr + h3 | 39 | 39 | – | – | – |
| h2lr + h2 | 23 | – | – | – | 23 |

Half of all H1 jobs are Gemma, so Gemma's smoke timing decides the schedule. `make_manifest.py`
submits with `-tc 8` (at most 8 tasks at once); please keep it low on a shared cluster.

## Suggested split

- **Yuqi**: Phases 0–3 (getting runs through SGE, LR picks), then H3.
- **Yulu**: baselines, Phase 4 analysis, then H2.
- Each of us reviews the other's PRs (`collaborate.md`). Changes to `configs.py` always go in a PR.

## Pitfalls

- **Gemma-2 must use the `tl2` environment.** `configs.ENV` handles this; don't remove it.
- **Don't change defaults in `eval_mib.py` or `trainer.py`.** Add flags instead, or the paper's
  numbers stop reproducing.
- **GPU nondeterminism.** If the smoke rerun is not exactly 1.00, every overlap has a ceiling
  below 1. Report that ceiling next to `W`.
- **The eval_mib additions have only been tested on CPU so far** (unit tests and syntax). The
  smoke phase is their first real run. Check that the snapshot files appear and that the Muon
  log line prints the right layers x heads shape.
- The SGE resource names (`-P cs599b1`, `gpus`, `gpu_c`, `gpu_memory`) follow SCC's documentation
  but have not been tried on this project yet. Watch the first smoke submission.
