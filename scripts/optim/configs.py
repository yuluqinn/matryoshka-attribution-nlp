"""The single definition of the optimizer-robustness study: cells, seeds, optimizer arms, paths.

Every script in scripts/optim/ imports this file. To change the experiment, edit it here,
regenerate the manifests (make_manifest.py) and say what changed in the PR. README.md explains
each phase.

Run directories are keyed by (arm, lr, seed), not by phase. The seed-42 runs from the LR phase
therefore already count as the seed-42 runs of `main`, and resubmitting a manifest skips them.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MIB_DIR = ROOT / "deps" / "MIB-circuit-track"
# Absolute, because manifest jobs run from different working directories (the MIB fork for
# baselines). To share runs between teammates, point this at a shared directory or make
# results/optim a symlink to one (README.md, "Shared results").
RESULTS = Path(os.environ.get("MATTR_OPTIM_RESULTS", ROOT / "results" / "optim")).absolute()
ANALYSIS = RESULTS / "analysis"

# --- H1: the six MIB node-level task/model pairs without Llama (proposal section 3) ------------
CELLS = [
    ("ioi", "gpt2"),
    ("ioi", "qwen2.5"),
    ("ioi", "gemma2"),
    ("mcqa", "qwen2.5"),
    ("mcqa", "gemma2"),
    ("arc_easy", "gemma2"),
]
SEEDS = [42, 43, 44, 45, 46]          # 42 is the paper's seed
SEED_TUNE = 42                        # the one seed used for learning-rate tuning

# MIB's evaluation grid (fraction of scored nodes) and the sizes at which circuits are compared.
# MIB keeps the top int(pct * n_scored) nodes, input included; overlap.py uses the same rule.
MIB_PCTS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
COMPARE_PCTS = (0.01, 0.02, 0.05, 0.1, 0.2)
SNAPSHOT_EVERY = 50

# wandb: every run logs to this project, under the submitting user's default entity (set
# WANDB_ENTITY to use a shared team instead). launch/array.qsub switches WANDB_MODE to online
# when the account has credentials (~/.netrc or WANDB_API_KEY). Otherwise runs log offline into
# $WANDB_DIR, to upload later with `wandb sync`. The run directory stays the record of results;
# wandb is for watching runs and browsing them.
WANDB_PROJECT = "MAttr-opt"           # yuqi-tu-boston-universiry/MAttr-opt for Yuqi's default entity

# The paper's headline node recipe (README.md): soft top-k forward, uniform k, 500 steps,
# train on train, evaluate on validation.
NODE_COMMON = ["--steps", "500", "--k-schedule", "uniform", "--masking", "topk", "--mode", "iso",
               "--include-input", "--train-split", "train", "--split", "validation",
               "--wandb-project", WANDB_PROJECT, "--snapshot-every", str(SNAPSHOT_EVERY)]

ARMS = {
    "sgd":   {"flags": ["--optimizer", "sgd"],                        "lr_grid": [1.0, 3.0, 10.0]},
    "adam8": {"flags": ["--optimizer", "adam", "--adam-eps", "1e-8"], "lr_grid": [0.01, 0.05, 0.2]},
    "adam2": {"flags": ["--optimizer", "adam", "--adam-eps", "1e-2"], "lr_grid": [0.01, 0.05, 0.2]},
}
# The lr each arm uses in `main`. Starts at the paper's tuned values (scripts/mib/make_mib_table.py
# OUR_METHODS, soft forward + uniform k: SGD 3.0, Adam 0.05; the paper's eps=1e-2 node run also
# used 0.05). After the `lr` phase, set these to summarize.py's pick and note it in the PR.
TUNED_LR = {"sgd": 3.0, "adam8": 0.05, "adam2": 0.05}

# --- H3: Muon on the layers x heads block, SGD at TUNED_LR["sgd"] elsewhere -------------------
H3_CELL = ("ioi", "gpt2")
MUON_LR_GRID = [0.03, 0.1, 0.3, 1.0]
MUON_TUNED_LR = 0.1                   # replace with the h3lr pick
# (relabel kind, relabel seed): the plain layout, the shared-permutation control, and five
# independent per-layer relabellings. Seven runs per training seed.
RELABELS = [("none", 0), ("shared", 0)] + [("layer", r) for r in range(1, 6)]

# --- Gradient baselines through the MIB fork ---------------------------------------------------
# I x G is the fork's `EAP` node method; IG is `EAP-IG-inputs` with 10 steps.
BASELINES = {"ixg": ("EAP", 1), "ig": ("EAP-IG-inputs", 10)}
# (--num-examples, --batch-size) per cell, copied from the fork's run_variants.sh CELLS.
BASELINE_CELL = {
    ("ioi", "gpt2"): (1000, 20), ("ioi", "qwen2.5"): (1000, 10), ("mcqa", "qwen2.5"): ("full", 10),
    ("ioi", "gemma2"): (1000, 10), ("mcqa", "gemma2"): ("full", 10), ("arc_easy", "gemma2"): (100, 1),
}

# --- H2 (stretch): Llama-3.1-8B MLP neurons, arithmetic-wild addition, via eval_sva.py ---------
# The paper's eps study (scripts/sva/launch/submit_adam_eps_followup.sh) used log k. We use
# uniform k to match H1, so the learning rates are re-checked in h2lr.
H2_COMMON = ["--model", "llama3", "--dataset", "arith", "--task", "addition", "--nodes", "mlp",
             "--method", "mattr", "--variant", "topk", "--k-schedule", "uniform", "--mode", "iso",
             "--loss", "logit_diff", "--train-batch-size", "1", "--steps", "2000",
             "--eval-examples", "100", "--log-grad-stats", "100", "--wandb-project", WANDB_PROJECT]
H2_ARMS = {
    "sgd":   {"flags": ["--optimizer", "sgd"],                        "lr_grid": [0.3, 1.0, 3.0]},
    "adam8": {"flags": ["--optimizer", "adam", "--adam-eps", "1e-8"], "lr_grid": [0.05, 0.5]},
    "adam2": {"flags": ["--optimizer", "adam", "--adam-eps", "1e-2"], "lr_grid": [0.01, 0.05, 0.5]},
}
H2_TUNED_LR = {"sgd": 1.0, "adam8": 0.05, "adam2": 0.05}   # replace with the h2lr pick
H2_KS = (100, 1000, 10000, 100000)    # neuron-circuit sizes compared (of 2,293,760)

# --- Pilot: seed variance of one arm on the cheapest cell (README, Phase 2) --------------------
PILOT_CELL = ("ioi", "gpt2")
PILOT_ARM = "adam8"                    # the paper's headline optimizer, at TUNED_LR
PILOT_SEEDS = list(range(42, 52))      # 10 seeds; 42-46 double as the main runs' seeds

# --- Cluster ---------------------------------------------------------------------------------
# Gemma-2 must run under TransformerLens 2.15.4 (the tl2 dependency group): the default env's
# Gemma-2 forward is wrong (README.md).
ENV = {"gpt2": "lm", "qwen2.5": "lm", "gemma2": "tl2", "llama3": "lm"}
# Every job asks for the same GPU model, so runs never differ by hardware. L40S is the largest
# pool this project can reach on SCC (about 110 cards across the shared nodes and the 12 h *-pub
# queues; checked with `qgpus -v` on 2026-11-07). It has 48 GB and compute capability 8.9, so every
# model here fits. Avoid V100: the lm env's torch is built for CUDA 13, which dropped Volta.
GPU_TYPE = "L40S"
# Packing: one SGE array task runs `pack` manifest lines on its one GPU, one after another
# (`par` = 1), so the runs share one queue wait instead of each waiting on its own.
#
# Why not several at once. The 2026-11-07 packing test (jobs 8511761 / 8511762, IOI / GPT-2 on
# L40S) found two things:
#   - SCC GPUs are in Exclusive_Process compute mode. Only one process can hold the GPU, and a
#     second one fails at once with "CUDA-capable device(s) is/are busy or unavailable".
#   - A GPT-2 run is evaluation-bound anyway: about 1 min of start-up, 10 s of training (500 steps
#     at 52 steps/s), then about 10 min of MIB evaluation (10 sizes x 10000 validation examples).
#     During evaluation the GPU is about 94% busy and the run uses about 5 GB.
# Concurrency would need NVIDIA MPS (nvidia-cuda-mps-control is on the nodes) and would gain
# little while evaluation fills the GPU. array.qsub forces par = 1 when the GPU is
# Exclusive_Process, so a larger par here cannot fail.
#
# h_rt covers the whole task (all of its lines) and must stay <= 12 h (the *-pub queue limit).
# GPT-2 is measured at about 12 min per run. The other models are guesses: update them from
# their first task logs.
PACKING = {"gpt2":    {"pack": 4, "par": 1, "h_rt": "02:00:00"},
           "qwen2.5": {"pack": 2, "par": 1, "h_rt": "04:00:00"},
           "gemma2":  {"pack": 1, "par": 1, "h_rt": "06:00:00"},
           "llama3":  {"pack": 1, "par": 1, "h_rt": "06:00:00"}}


def fmt(x):
    return f"{x:g}"


def node_dir(arm, lr, seed):
    return RESULTS / "node" / f"{arm}_lr{fmt(lr)}" / f"s{seed}"


def muon_dir(lr, relabel, r, seed):
    tag = "none" if relabel == "none" else f"{relabel}{r}"
    return RESULTS / "muon" / f"lr{fmt(lr)}_{tag}" / f"s{seed}"


def neuron_dir(arm, lr, seed):
    return RESULTS / "neuron" / f"{arm}_lr{fmt(lr)}" / f"s{seed}"


def baseline_circuit_dir():
    return RESULTS / "baselines" / "circuits"


def baseline_eval_dir():
    return RESULTS / "baselines" / "eval"


def baseline_importances(name, task, model):
    method, _ = BASELINES[name]
    return (baseline_circuit_dir() / f"{method}_patching_node"
            / f"{task.replace('_', '-')}_{model}" / "importances.json")


def rerun_dir():
    """Smoke phase: a second copy of node_dir("adam8", TUNED_LR["adam8"], SEED_TUNE)."""
    return RESULTS / "smoke" / "rerun_adam8" / f"s{SEED_TUNE}"
