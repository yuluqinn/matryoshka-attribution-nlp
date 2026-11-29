# Collaborating on this repo

How we work together on our CS599 project built on **MAttr** (Matryoshka Attribution,
[arXiv:2609.25518](https://arxiv.org/abs/2609.25518)). The upstream code and its history come from
the paper's authors ([`aryamanarora/matryoshka-attribution`](https://github.com/aryamanarora/matryoshka-attribution));
everything after commit `af82b2e` is ours. `README.md` explains the method and the original
experiments; this file covers how we work together.

## Team

| GitHub | Owns |
|---|---|
| `yuluqinn` | repo owner — *fill in* |
| `Yu7iTu` | *fill in* |

Add yourself in your first PR. "Owns" means you review PRs that touch that area, not that
nobody else may edit it.

## Setup on SCC

All of us run on BU SCC (project `cs599b1`). Two kinds of directories:

| Directory | What lives there | Who can access it |
|---|---|---|
| `/projectnb/cs599b1/projects/mattr-optim/` | **Team directory**: shared model cache, every run's results and logs, `env.sh` | both of us (read-write), the rest of the class read-only |
| `/projectnb/cs599b1/students/$USER/` | Your own clone of this repo with its `.venv*/` and `deps/` | only you and the TA (its group is `cs599b1-ta`), so nothing shared goes here |

Your home directory has a 10 GB quota. Nothing from this project (uv cache, HF models, wandb)
should land there; `env.sh` below redirects all of it.

### The team directory

```
/projectnb/cs599b1/projects/mattr-optim/
├── env.sh       source this: modules, cache paths, umask (contents below)
├── hf_cache/    HF_HOME -- model weights and datasets; gemma-2-2b and gpt2 are already in it
├── uv_cache/    UV_CACHE_DIR
├── uv_python/   UV_PYTHON_INSTALL_DIR (only used if uv has to download a Python)
├── results/     every run writes here; your clone's results/ is a symlink to it
├── logs/        qsub logs; same, a symlink
└── wandb/       WANDB_DIR, offline mode
```

`env.sh` is the one place these paths are defined:

```bash
module load uv/0.7.3 cuda/12.8          # must succeed; qsub scripts source this under set -e
module load python3/3.12.4 2>/dev/null || true   # only needed to build .venv; conflicts with miniconda
export MATTR_TEAM=/projectnb/cs599b1/projects/mattr-optim
export HF_HOME=$MATTR_TEAM/hf_cache
export HF_HUB_CACHE=$HF_HOME/hub            # HF_HUB_CACHE overrides HF_HOME/hub, so set all three
export HF_DATASETS_CACHE=$HF_HOME/datasets
export UV_CACHE_DIR=$MATTR_TEAM/uv_cache
export UV_PYTHON_INSTALL_DIR=$MATTR_TEAM/uv_python
export WANDB_DIR=$MATTR_TEAM/wandb
# ... then sources <your clone>/local.env (per-person settings, see below)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
umask 002
```

Permissions are POSIX ACLs, not plain group bits (`getfacl <path>` shows them): `yuluqin` and
`yuqitu` have rwx on the whole tree, new files inherit that through the default ACL, everyone else
in `cs599b1` is read-only. **Do not `chmod` anything in there** -- it clobbers the ACL mask and
silently turns the other person's access read-only. If one of us gets "permission denied", fix it with

```bash
setfacl -R -m m::rwx /projectnb/cs599b1/projects/mattr-optim
```

### Per-person setup

1. **Load `env.sh` in every shell.** Add to the *end* of `~/.bashrc`:
   ```bash
   source /projectnb/cs599b1/projects/mattr-optim/env.sh
   ```
   If your `.bashrc` already sets `HF_HOME` / `UV_CACHE_DIR` for another project, don't source it
   there; use an alias and run `mattr` when you start working on this project:
   ```bash
   alias mattr='source /projectnb/cs599b1/projects/mattr-optim/env.sh && cd /projectnb/cs599b1/students/$USER/matryoshka-attribution-nlp'
   ```
   Check with `echo $HF_HOME`: it must print the team directory.
2. **Clone over SSH** (HTTPS fails on SCC: `could not read Username`; add an SSH key to GitHub first),
   then point `results/` and `logs/` at the team directory:
   ```bash
   cd /projectnb/cs599b1/students/$USER
   git clone git@github.com:yuluqinn/matryoshka-attribution-nlp.git
   cd matryoshka-attribution-nlp
   ln -sfn $MATTR_TEAM/results results
   ln -sfn $MATTR_TEAM/logs logs
   ```
   Every script writes to `results/` relative to the repo root, so with the symlink both clones
   write into, and read from, the same tree.
3. **Set up the repo:** `bash scripts/setup.sh`. It clones the pinned MIB fork into `deps/`, runs
   `uv sync` into `.venv/` and does a no-model smoke check. `uv` and Python 3.12 are SCC modules
   (`uv/0.7.3`, `python3/3.12.4`); `env.sh` loads them, nothing to install.
4. **Per-person settings:** `cp local.env.example local.env` and fill in your wandb project /
   entity and `HF_TOKEN`. `local.env` is gitignored and `env.sh` sources it last, in shells and in
   qsub jobs alike, so launchers can pass `--wandb-project $WANDB_PROJECT`. Never put tokens in
   `env.sh` (the class can read it). The gemma-2-2b weights are already in the shared cache, so
   loading them needs no token; you still need HF access to `google/gemma-2*` for anything not cached.
   `env.sh` looks for `local.env` in `/projectnb/cs599b1/students/$USER/matryoshka-attribution-nlp/`.
   If your clone has another name, `export MATTR_LOCAL_ENV=<your clone>/local.env` before sourcing
   it. `scripts/optim/launch/array.qsub` does this for its own clone automatically.
5. **Check it works:** `uv run python -m pytest tests`.
6. **Check the GPU**, once, from a GPU node (`qrsh -P cs599b1 -l gpus=1 -l gpu_type=L40S -l h_rt=00:30:00`),
   in both environments:
   ```bash
   uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   UV_PROJECT_ENVIRONMENT=.venv-tl2 uv run --no-default-groups --group tl2 python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   ```
   The second command also builds `.venv-tl2` the first time.

The three `uv` environments (`lm`, `tl2`, `vit`) and when to use each are listed in `README.md`.
One rule matters for results: **gemma2 numbers must come from the `tl2` environment.** The
default environment gives wrong Gemma-2 outputs.

## Running GPU jobs

Login nodes have no GPU, so run anything that loads a model as a batch job. SCC uses **SGE
(`qsub`)**. The `*.sbatch` and `submit_*_sc.sh` launchers in `scripts/*/launch/` were written for
the authors' SLURM clusters and **do not run here**. Copy the `uv run python ...` line out of the
launcher you need and wrap it in an SGE script like this:

```bash
#!/bin/bash -l
#$ -P cs599b1
#$ -N mattr_gpt2_ioi
#$ -l h_rt=04:00:00
#$ -pe omp 4
#$ -l gpus=1
#$ -l gpu_type=L40S        # one GPU model for every run; see "Which GPU" below
#$ -j y
#$ -o logs/$JOB_NAME.$JOB_ID.log
#$ -cwd                    # submit from the repo root
set -euo pipefail
source /projectnb/cs599b1/projects/mattr-optim/env.sh   # modules + cache paths + your local.env; never rely on ~/.bashrc in a job
uv run python scripts/mib/eval_mib.py --model gpt2 --task ioi \
  --steps 500 --k-schedule uniform --masking topk --mode iso --lr 0.05 \
  --split validation --train-split train --include-input \
  --wandb-project "$WANDB_PROJECT" ${WANDB_ENTITY:+--wandb-entity "$WANDB_ENTITY"} \
  --output results/mib_node_topk_uniform_lr05
```

`qsub <script>` (logs go to the shared `logs/` through the symlink). Check with `qstat -u $USER`. Save SGE scripts you want to
keep as `scripts/<group>/launch/*.qsub` so they don't get mixed up with the SLURM ones.
Before submitting, `qsub -w v <same options> <script>` checks that some queue can take the
request, without submitting anything.

### Which GPU

**Request one GPU model for every run: `-l gpu_type=L40S`.** If runs we compare land on
different GPU models, their numbers can differ slightly for reasons that have nothing to do with
the experiment. We use the L40S because:

- **It is the easiest to get.** It is the largest pool `cs599b1` can reach: about 110 cards on
  the shared nodes plus other groups' `*-pub` queues (checked with `qgpus -v` on 2026-11-07;
  `qgpus` alone shows what is free right now).
- **It has 48 GB**, enough for every model we use, Llama-3.1-8B included.
- **V100s work but are slow.** Since d1877d5 the `lm` torch is the cu126 build (the PyPI cu130
  build is not compiled for the V100's compute capability 7.0), verified on `scc-203`. Still
  request the L40S so compared runs share one GPU model; fall back to V100 only when the L40S
  queue is full and the run is not one we compare.
- **`*-pub` queues cap a job at 12 hours** (`h_rt` ≤ `12:00:00`), and some allow only a minute.
  Give a realistic `h_rt` and SGE picks a queue that fits.

### One GPU process at a time; several runs per job, in sequence

**Never start two GPU processes on the same GPU.** SCC GPUs are in `Exclusive_Process` compute
mode (`nvidia-smi --query-gpu=compute_mode --format=csv`). Only one process can hold a GPU. A
second one fails at once with `CUDA error: CUDA-capable device(s) is/are busy or unavailable`. In
our packing test (2026-11-07, IOI / GPT-2 on an L40S), 7 of 8 runs started side by side died
this way.

There would be little to gain anyway. A GPT-2 node run is about 1 min of start-up, 10 s of
training (500 steps) and about 10 min of MIB evaluation (10 sizes x 10000 validation examples).
During evaluation the GPU is about 94% busy, and the run uses about 5 GB.

What we do instead, in `scripts/optim/launch/array.qsub` (`scripts/optim/README.md` explains it):

- **One job, several runs, one after another.** A job runs a few runs in sequence (`PACKING` in
  `scripts/optim/configs.py`: 4 for GPT-2, 2 for Qwen, 1 for Gemma and Llama), so they share one
  queue wait. For speed, spread runs over several jobs, and so over several GPUs (`qsub -t`).
- **Set `h_rt` for the whole job** (all of its runs), and keep it ≤ 12 h.
- **One log file per run**, plus a GPU-use log for the job's own GPU. `nvidia-smi` lists every
  GPU on the node, so select yours with `-i $CUDA_VISIBLE_DEVICES`.
- **A failed run must not stop the others**, and resubmitting must skip finished runs.
- **Prepare on a login node first**: sync the environments (`uv sync`, and the `tl2` one), and
  download the models and datasets, so that jobs starting together don't sync or download the
  same files at once.

## Branches and pull requests

- **Don't push to `main`.** All changes, docs included, go in through a pull request.
- Name branches `<github-handle>/<topic>`, e.g. `yu7itu/sva-sae-sweep`, `yuluqinn/fix-edge-eval`.
- Keep PRs small and about one thing. Rebase your branch on `main` before asking for review:
  `git fetch origin && git rebase origin/main`.
- Each PR needs **one approving review** from a teammate, ideally the owner of the area it
  touches. The author merges after approval.
- Rewriting history is fine on your own branch, but never force-push `main` or someone
  else's branch.
- Delete your branch after it is merged.

### Commit messages

Follow the style the repo already uses: `<area>: <what changed>`, lower case, present tense,
with the reason after a semicolon or in the body when it isn't obvious.

```
trainer: clip mask logits before sigmoid top-k
scripts/sva: SGE launcher for the SAE substrate sweep
plot_mib_curves: --split test draws the held-out curves
```

## Where code goes

Follow `scripts/README.md`:

| What | Where |
|---|---|
| Reusable library code (masks, losses, model adapters) | `src/matryoshka_attribution/` |
| A new experiment's entry points and analysis | `scripts/<group>/` (new group directory if it's a new substrate or task) |
| Job scripts for it | `scripts/<group>/launch/` |
| A figure | `plots/plot_<name>.py`, reading `results/` |
| A table | `scripts/<group>/make_<name>_table.py` |
| Unit tests | `tests/` |

Run every script from the repo root. Keep paths relative to the repo root, not to your home or
student directory.

**Don't change upstream behaviour silently.** If you change a default in `trainer.py`, `masks.py`,
`losses.py` or an existing `eval_*.py`, the original paper results stop reproducing. Add a flag
whose default keeps the old behaviour, or say clearly in the PR that the default changes.
The same applies to the MIB pin (`MIB_SHA` in `src/matryoshka_attribution/deps.py`).

## What never gets committed

Most of this is already in `.gitignore`. Check `git status` before you commit anyway.

- `results`, `logs` (symlinks into the team directory), `logs_*/`, `wandb/`, `*.log`: run outputs
- `*.png` and other rendered figures: commit the `plots/plot_*.py` that makes them instead
- `.venv*/`, `deps/`, `data/vw/`: rebuilt by `uv` and `scripts/setup.sh`
- `paper/`
- Personal AI-assistant files: `agent.md`, `CLAUDE.md`, `.claude/`
- Tokens and keys (`HF_TOKEN`, `WANDB_API_KEY`), and absolute paths to your own directories

## Reproducibility

`results/` is not in git. Any number that goes into our report must be reproducible from the
repo. For each result, the PR (or the experiment log we keep) records:

1. the **commit hash** it was produced from,
2. the **exact command** (or the `.qsub` script path),
3. the **results directory** it wrote (always under `/projectnb/cs599b1/projects/mattr-optim/results/`),
4. the environment group (`lm` / `tl2` / `vit`) and the seed.

wandb logging is on by default in `eval_mib*.py` and `eval_sva.py`. Each of us logs to our own
project, set in `local.env`; the scripts default to a per-dataset project name, so every launcher
passes `--wandb-project "$WANDB_PROJECT" ${WANDB_ENTITY:+--wandb-entity "$WANDB_ENTITY"}`.
Log in once with `uv run wandb login`. Use `--no-wandb` for quick tests.

## Before you open a PR

- [ ] `uv run python -m pytest tests` passes
- [ ] Any experiment you changed still runs end to end on one small cell (e.g. `gpt2` / `ioi`)
- [ ] No files from the "never committed" list are staged
- [ ] The PR description says what changed, why, and how to reproduce any numbers it reports

## AI coding assistants

Using Claude Code, Copilot, Cursor and similar tools is fine. Keep your assistant's instructions
in a local `agent.md` (or `CLAUDE.md`), which is gitignored, so everyone can have their own. Point
it at this file so it follows the same rules. You are responsible for anything an assistant
writes: review it like your own code before committing.

## Pulling in upstream changes

To pick up later fixes from the paper's repo:

```bash
git remote add upstream git@github.com:aryamanarora/matryoshka-attribution.git   # once
git fetch upstream
git switch -c <handle>/sync-upstream origin/main
git merge upstream/main          # resolve conflicts, then open a PR as usual
```
