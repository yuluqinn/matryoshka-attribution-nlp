"""The single definition of the optimizer study: cells, seeds, settings, sizes, paths.

Every script in scripts/optim/ imports this file. To change the experiment, edit it here,
regenerate the manifests (make_manifest.py) and say what changed in the PR. README.md explains
the plan, which is the project plan of the midway report.

Run directories are keyed by (arm, lr, steps, seed), not by phase, so a run that two phases need
is run once.
"""
import getpass
import os
import re
import shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# --- Whose run is it, and where do their own files go -------------------------------------------
# This file is shared and names nobody's directories. Each of us keeps a gitignored local.env in
# the root of our own clone (template: local.env.example), and this file points at it:
#   MATTR_OPTIM_OWNER      who you are, a key of SEED_BLOCKS            default: your SCC username
#   MATTR_OPTIM_MANIFESTS  where your job lists go                      default: <results>/manifests/<owner>
#   MATTR_OPTIM_LOGS       where your job logs go                       default: <clone>/logs/optim/<owner>
#   MATTR_OPTIM_RESULTS    the results root; leave it unset to use the shared one
# Job lists hold the submitter's paths and each job reads them when it STARTS, so a list another
# person's clone rewrote would send queued jobs to paths they cannot read.


def local_settings(path):
    """{name: value} of the MATTR_OPTIM_* assignments in a local.env. Reads them as text: the file
    also holds tokens, and this must neither run it nor export anything else from it."""
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            m = re.match(r"\s*(?:export\s+)?(MATTR_OPTIM_\w+)=(.*)$", line)
            if m:
                words = shlex.split(m.group(2), comments=True)
                out[m.group(1)] = os.path.expandvars(words[0]) if words else ""
    return out


LOCAL_ENV = Path(os.environ.get("MATTR_LOCAL_ENV") or ROOT / "local.env")
_LOCAL = local_settings(LOCAL_ENV)


def local(key, default):
    """A per-person setting: the environment if it is set there, else local.env, else the default."""
    return os.environ.get(key) or _LOCAL.get(key) or default


OWNER = local("MATTR_OPTIM_OWNER", getpass.getuser())
# Absolute, because manifest jobs may run from other working directories.
RESULTS = Path(local("MATTR_OPTIM_RESULTS", ROOT / "results" / "optim")).absolute()
MANIFESTS = Path(local("MATTR_OPTIM_MANIFESTS", RESULTS / "manifests" / OWNER)).absolute()
LOGS = Path(local("MATTR_OPTIM_LOGS", ROOT / "logs" / "optim" / OWNER)).absolute()
ANALYSIS = RESULTS / "analysis"

# --- What is compared ---------------------------------------------------------------------------
CELLS = [("ioi", "gpt2"), ("ioi", "qwen2.5")]
BIG_CELL = ("ioi", "qwen2.5-7b")
# Who runs which seeds (keys: SCC usernames). make_manifest.py writes a person's own block only, so
# each setting gets 20 seeds and no run is submitted twice. Twenty are compared together.
SEED_BLOCKS = {"yuqitu": list(range(42, 52)), "yuluqin": list(range(10000, 10010))}
SEEDS = [s for block in SEED_BLOCKS.values() for s in block]
# Runs another launcher makes, so manifests leave them out: (arm, lr) -> seeds. Yulu's Adam runs come
# from scripts/mib/launch/seeds_ioi.qsub and live in results/opt/. node/adam8_lr0.05/s<seed> is a
# symlink to each; they have no snapshots. 10008 and 10009 are to be linked when they finish.
EXTERNAL = {("adam8", 0.05): SEED_BLOCKS["yuluqin"]}
# The pilot of the midway report: the 18 Adam seeds per cell that existed then.
PILOT_SEEDS = list(range(42, 52)) + list(range(10000, 10008))
# The 7B model runs every seed too, each of us our own block. Yulu's 500-step runs go through her
# own EXTERNAL symlinks into results/opt/ (files are named by model, so nothing is replaced);
# make_manifest.foreign() lets a link's owner through and refuses everyone else.
BIG_SEEDS = SEEDS
BIG_STEPS = (500, 5000)
BIG_EVAL_EXAMPLES = 1000              # MIB evaluation is most of a run; J needs only the scores
# Evaluation batch for 7B: the default 20 runs out of GPU memory in MIB's evaluation (2026-11-29).
BIG_EVAL_BATCH = 4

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
# Adam runs that are run a second time, to check that reruns and torch builds agree: (seed, tag) ->
# models. rerun_dir(seed, tag) holds the copy. s42 ran on cu130 for GPT-2 and is repeated on cu126,
# which every new run uses. s10000 came from another launcher.
RERUNS = {(42, "rerun_adam8"): ["gpt2", "qwen2.5"],
          (42, "rerun_adam8_cu126"): ["gpt2"],
          (10000, "rerun_adam8"): ["gpt2", "qwen2.5"]}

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
# run, 77% GPU use, 7.3 GB peak (job 8527236). Qwen2.5-7B (smoke job 9018571, 20 steps, 50 prompts):
# 34 GB of GPU memory at evaluation batch 4, about 95 GB of host memory, training about 12
# steps/s, and 127 s of evaluation per 50 prompts. Full runs on 1000 prompts (job 9152930, s10000):
# 45 min for 500 steps and 50 min for 5000, 37.8 GB of GPU memory at the peak.
#
# `qsub` holds extra qsub flags. Cores raise a job's priority on SCC: in the 2026-11-29 queue a
# 1-core job sat behind every multi-core job for a day, so every job asks for 4. 7B holds 90 GB of
# host memory (ru_maxrss of job 9164179), and an L40S node has 8 GB per core (mem_per_core cannot
# go above 8G), so it needs at least 12 cores. It asks for 16, to run more than one at a time:
#   - with 12 cores both `big` arrays ran one task at a time. The 12 h *-pub queues have no 12-core
#     environment (their pe_list has omp8 and omp16, not omp12), so every task went to the shared
#     `l40s` queue, where one user gets 16 slots (`qconf -srqs shared_gpu_queue_limits_2`);
#   - 16 cores still fit that limit (one task at a time there) and can also start in a *-pub queue
#     with L40S cards, where the limit is 4 GPUs per user (`pub_gpu_queue_limits`), when one is
#     open. On 2026-12-11 one node with 2 cards was (scripts/optim/README.md, `biglr`).
PACKING = {"gpt2":       {"pack": 4, "h_rt": "02:00:00", "qsub": "-pe omp 4"},
           "qwen2.5":    {"pack": 2, "h_rt": "02:00:00", "qsub": "-pe omp 4"},
           "qwen2.5-7b": {"pack": 1, "h_rt": "02:00:00", "qsub": "-pe omp 16 -l mem_per_core=8G"}}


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


def rerun_dir(seed, tag="rerun_adam8"):
    """A second copy of node_dir(PILOT_ARM, its base lr, seed)."""
    return RESULTS / "smoke" / tag / f"s{seed}"


def owner_seeds(owner=None):
    """The seed block of a person (default: you). local.env's MATTR_OPTIM_OWNER says who you are."""
    owner = owner or OWNER
    if owner not in SEED_BLOCKS:
        raise SystemExit(f"{owner!r} has no seeds in configs.SEED_BLOCKS ({', '.join(SEED_BLOCKS)}). "
                         f"Set MATTR_OPTIM_OWNER in {LOCAL_ENV}.")
    return SEED_BLOCKS[owner]
