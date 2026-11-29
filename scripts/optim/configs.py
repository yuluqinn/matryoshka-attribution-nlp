"""The single definition of the optimizer study: cells, seeds, settings, sizes, paths.

Every script in scripts/optim/ imports this file. To change the experiment, edit it here,
regenerate the manifests (make_manifest.py) and say what changed in the PR. README.md explains
the plan, which is the project plan of the midway report.

Run directories are keyed by (arm, lr, steps, seed), not by phase, so a run that two phases need
is run once.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Absolute, because manifest jobs may run from other working directories. To share runs between
# teammates, point this at a shared directory or make results/optim a symlink to one.
RESULTS = Path(os.environ.get("MATTR_OPTIM_RESULTS", ROOT / "results" / "optim")).absolute()
ANALYSIS = RESULTS / "analysis"

# --- What is compared ---------------------------------------------------------------------------
CELLS = [("ioi", "gpt2"), ("ioi", "qwen2.5")]
BIG_CELL = ("ioi", "qwen2.5-7b")
# The pilot: 18 Adam seeds per cell. 42-51 are Yuqi's. 10000-10007 are Yulu's, made with
# scripts/mib/launch/seeds_ioi.qsub: their run directories are symlinks into results/opt/ and they
# have no snapshots.
PILOT_SEEDS = list(range(42, 52)) + list(range(10000, 10008))
# Five seeds per setting. These ones because their Adam runs exist for both cells and ran on the
# cu126 torch that new runs use too (GPT-2's 42-51 ran on cu130).
SEEDS = list(range(10000, 10005))
# The 7B model does not reuse SEEDS: node/adam8_lr0.05/s10000 is a symlink into Yulu's directory.
BIG_SEEDS = list(range(42, 47))
BIG_STEPS = (500, 5000)
BIG_EVAL_EXAMPLES = 1000              # MIB evaluation is most of a run; J needs only the scores

# MIB's evaluation grid (fraction of scored nodes) and the sizes at which circuits are compared.
# A circuit is MIB's: the top int(pct * n_scored) nodes, INPUT NODE INCLUDED.
MIB_PCTS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
COMPARE_PCTS = (0.01, 0.02, 0.05, 0.1, 0.2)
PRIMARY_PCTS = (0.1, 0.2)             # where an optimizer effect is decided; the rest is context
COMPARE_KS = (15, 36, 72)             # absolute sizes, to compare models with different N
SNAPSHOT_EVERY = 50
STEPS = 500

# wandb, following collaborate.md: each person's project and entity come from their own
# local.env (WANDB_PROJECT, WANDB_ENTITY). These words go into each manifest command unquoted, so
# the job's shell expands them after env.sh has loaded local.env. The run directory stays the
# record of results; wandb is for watching runs and browsing them.
WANDB_ARGS = '--wandb-project "$WANDB_PROJECT" ${WANDB_ENTITY:+--wandb-entity "$WANDB_ENTITY"}'

# The paper's headline node recipe (README.md): soft top-k forward, uniform k, train on train,
# evaluate on validation. --steps is added per run.
NODE_COMMON = ["--k-schedule", "uniform", "--masking", "topk", "--mode", "iso",
               "--include-input", "--train-split", "train", "--split", "validation",
               "--snapshot-every", str(SNAPSHOT_EVERY)]

# A setting is an (arm, lr) pair. `base_lr` is the lr of the optimizer comparison: the paper's for
# SGD and Adam, the middle of the grid for Muon. `lrs` is the learning-rate sweep, base included.
ARMS = {
    "sgd":   {"flags": ["--optimizer", "sgd"], "base_lr": 3.0, "lrs": [1.0, 3.0, 10.0]},
    "adam8": {"flags": ["--optimizer", "adam", "--adam-eps", "1e-8"], "base_lr": 0.05, "lrs": [0.01, 0.05, 0.2]},
    "adam2": {"flags": ["--optimizer", "adam", "--adam-eps", "1e-2"], "base_lr": 0.05, "lrs": [0.05]},
    # Muon on the whole score vector as a 1 x N matrix: normalized momentum (muon.py).
    "muon":  {"flags": ["--optimizer", "muon", "--muon-block", "all"], "base_lr": 1.0, "lrs": [0.3, 1.0, 3.0]},
}
OPTIM_ARMS = ["sgd", "adam8", "adam2"]   # the `optim` phase; `lr` adds Muon and the other lrs
PILOT_ARM = "adam8"
RERUN_SEEDS = (42, 10000)                # seeds that are run twice (rerun_dir)

# --- Cluster ---------------------------------------------------------------------------------
ENV = {"gpt2": "lm", "qwen2.5": "lm", "qwen2.5-7b": "lm"}
# Every job asks for the same GPU model, so runs never differ by hardware. L40S is the largest
# pool this project can reach on SCC (about 110 cards across the shared nodes and the 12 h *-pub
# queues; checked with `qgpus -v` on 2026-11-07). It has 48 GB and compute capability 8.9, so every
# model here fits.
GPU_TYPE = "L40S"
# Packing: one SGE array task runs `pack` manifest lines on its one GPU, ONE AFTER ANOTHER, so
# those runs share one queue wait. Runs never share a GPU. The 2026-11-07 packing test (jobs
# 8511761 / 8511762, IOI / GPT-2 on L40S) found:
#   - SCC GPUs are in Exclusive_Process compute mode. Only one process can hold a GPU, and a
#     second one fails at once with "CUDA-capable device(s) is/are busy or unavailable".
#   - A GPT-2 run is evaluation-bound anyway: about 1 min of start-up, 10 s of training (500 steps
#     at 52 steps/s), then about 10 min of MIB evaluation (10 sizes x 10000 validation examples).
#     During evaluation the GPU is about 94% busy and the run uses about 5 GB.
# For speed, spread runs over more tasks (a smaller pack), which means more GPUs at once.
#
# h_rt covers the whole task (all of its lines) and must stay <= 12 h (the *-pub queue limit).
# Measured on L40S: GPT-2 about 12.5 min per run (job 8511803); Qwen-2.5-0.5B about 22-24 min per
# run, 77% GPU use, 7.3 GB peak (job 8527236). Qwen2.5-7B has NOT been timed: set its h_rt from
# the smoke run. `qsub` holds extra qsub flags; 7B is loaded twice through host memory (15 GB of
# bf16 weights), so it asks for 4 cores and 48 GB.
PACKING = {"gpt2":       {"pack": 4, "h_rt": "02:00:00"},
           "qwen2.5":    {"pack": 2, "h_rt": "02:00:00"},
           "qwen2.5-7b": {"pack": 1, "h_rt": "12:00:00", "qsub": "-pe omp 4 -l mem_per_core=12G"}}


def fmt(x):
    return f"{x:g}"


def base_lr(arm):
    return ARMS[arm]["base_lr"]


def settings(arms=None):
    """Every (arm, lr) of the sweep, in configs order."""
    return [(arm, lr) for arm in (arms or ARMS) for lr in ARMS[arm]["lrs"]]


def setting_name(arm, lr, steps=STEPS):
    return f"{arm}_lr{fmt(lr)}" + ("" if steps == STEPS else f"_steps{steps}")


def node_dir(arm, lr, seed, steps=STEPS):
    return RESULTS / "node" / setting_name(arm, lr, steps) / f"s{seed}"


def rerun_dir(seed):
    """A second copy of node_dir(PILOT_ARM, its base lr, seed)."""
    return RESULTS / "smoke" / f"rerun_{PILOT_ARM}" / f"s{seed}"
