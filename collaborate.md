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

All of us run on BU SCC (project `cs599b1`).

1. **Clone over SSH.** HTTPS fails on SCC (`could not read Username`). Add an SSH key to GitHub first.
   ```bash
   cd /projectnb/cs599b1/students/$USER
   git clone git@github.com:yuluqinn/matryoshka-attribution-nlp.git MAttr
   ```
2. **Install `uv`** (it is not on SCC) and keep its caches off your small home quota. Add the
   exports to `~/.bashrc`:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   export UV_CACHE_DIR=/projectnb/cs599b1/students/$USER/.cache/uv
   export UV_PYTHON_INSTALL_DIR=/projectnb/cs599b1/students/$USER/.local/uv-python
   export HF_HOME=/projectnb/cs599b1/students/$USER/hf_cache   # or an existing cache of yours
   ```
3. **Set up the repo:** `bash scripts/setup.sh`. It clones the pinned MIB fork into `deps/`,
   syncs the environment and runs a smoke check.
4. **Gated models:** set `HF_TOKEN` and request access to `meta-llama/*` and `google/gemma-2*` on
   Hugging Face.
5. **Check it works:** `uv run python -m pytest tests`.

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
#$ -l gpu_c=7.0            # minimum GPU compute capability; raise for bigger models
#$ -j y
#$ -o logs/$JOB_NAME.$JOB_ID.log
#$ -cwd                    # submit from the repo root
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
uv run python scripts/mib/eval_mib.py --model gpt2 --task ioi \
  --steps 500 --k-schedule uniform --masking topk --mode iso --lr 0.05 \
  --split validation --train-split train --include-input \
  --output results/mib_node_topk_uniform_lr05
```

`mkdir -p logs`, then `qsub <script>`. Check with `qstat -u $USER`. Save SGE scripts you want to
keep as `scripts/<group>/launch/*.qsub` so they don't get mixed up with the SLURM ones.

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

- `results/`, `logs*/`, `wandb/`, `*.log`: run outputs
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
3. the **results directory** it wrote, and where on SCC that directory lives,
4. the environment group (`lm` / `tl2` / `vit`) and the seed.

wandb logging is on by default in `eval_mib*.py` and `eval_sva.py`. Without a key it falls back
to offline mode. Use `--no-wandb` for quick tests. If we set up a team wandb entity, pass it with
`--wandb-entity`.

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
