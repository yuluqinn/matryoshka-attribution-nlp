"""Write the job list for one phase of the optimizer-robustness study and print its qsub lines.

    python scripts/optim/make_manifest.py smoke            # write + print submit commands
    python scripts/optim/make_manifest.py main --status    # done / total per manifest, no writing

One manifest per (phase, model), because SGE array tasks share one resource request and the
packing differs by model. They are written to $MATTR_OPTIM_RESULTS/manifests/<phase>.<model>.tsv.
Each line is ``env <TAB> cwd <TAB> done-glob <TAB> command``. launch/array.qsub packs
configs.PACKING[model]["pack"] lines into each array task and runs them one after another on one
GPU of type configs.GPU_TYPE. It skips lines whose done-glob already matches, so resubmitting a
whole array only reruns what is missing. Commands end with configs.WANDB_ARGS, which the job's
shell expands from the submitter's local.env. This script never submits anything itself.

Phases (scripts/optim/README.md has the reasoning and order):
  smoke      pipeline + timing + determinism checks on small cells
  pilot      seed variance: PILOT_ARM on each of PILOT_CELLS, ten seeds, plus a same-seed rerun
  lr         each H1 arm over its LR grid, seed 42, all six cells
  main       each H1 arm at TUNED_LR, five seeds, all six cells (seed 42 is reused from lr)
  baselines  I x G (MIB `EAP`) and IG (`EAP-IG-inputs`, 10 steps) on all six cells
  h3lr       Muon LR grid on IOI/GPT-2, seed 42, no relabelling
  h3         Muon at MUON_TUNED_LR, five seeds x seven relabellings
  h2lr       neuron-level LR grid (addition / Llama-3.1-8B MLP), seed 42
  h2         neuron-level arms at H2_TUNED_LR, five seeds
"""
import argparse
import glob
import math
import shlex
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import configs as C  # noqa: E402

PHASES = ["smoke", "pilot", "lr", "main", "baselines", "h3lr", "h3", "h2lr", "h2"]


def q(xs):
    return " ".join(shlex.quote(str(x)) for x in xs)


def wandb_name(out, task, model):
    """e.g. node-adam8_lr0.05-ioi_gpt2-s42 or muon-lr0.1_layer3-ioi_gpt2-s43: the run directory
    in one string, so a wandb run maps straight back to its files."""
    out = Path(out)
    return f"{out.parent.parent.name}-{out.parent.name}-{task}_{model}-{out.name}"


def node_job(task, model, arm_flags, lr, seed, out, extra=()):
    cmd = ("$PY scripts/mib/eval_mib.py "
           + q(["--model", model, "--task", task, *arm_flags, "--lr", C.fmt(lr), "--seed", seed,
                *C.NODE_COMMON, *extra, "--wandb-name", wandb_name(out, task, model),
                "--output", out])
           + " " + C.WANDB_ARGS)                  # unquoted on purpose: expanded in the job
    return model, (C.ENV[model], str(C.ROOT), f"{out}/{task}_{model}_validation.pkl", cmd)


def arm_job(task, model, arm, lr, seed):
    return node_job(task, model, C.ARMS[arm]["flags"], lr, seed, C.node_dir(arm, lr, seed))


def muon_job(lr, relabel, r, seed):
    task, model = C.H3_CELL
    flags = ["--optimizer", "muon", "--muon-rest-lr", C.fmt(C.TUNED_LR["sgd"]),
             "--muon-relabel", relabel, "--muon-relabel-seed", r]
    return node_job(task, model, flags, lr, seed, C.muon_dir(lr, relabel, r, seed))


def neuron_job(arm, lr, seed):
    out = C.neuron_dir(arm, lr, seed)
    cmd = ("$PY scripts/sva/eval_sva.py "
           + q([*C.H2_COMMON, *C.H2_ARMS[arm]["flags"], "--lr", C.fmt(lr), "--seed", seed,
                "--output", out])
           + " " + C.WANDB_ARGS)
    return "llama3", (C.ENV["llama3"], str(C.ROOT), f"{out}/addition_llama3_mlp_*.json", cmd)


def baseline_job(name, task, model):
    method, ig_steps = C.BASELINES[name]
    nex, bs = C.BASELINE_CELL[(task, model)]
    cdir, edir = C.baseline_circuit_dir(), C.baseline_eval_dir()
    common = ["--models", model, "--tasks", task, "--method", method, "--level", "node",
              "--ablation", "patching", "--batch-size", bs, "--circuit-dir", cdir]
    nex_flag = [] if nex == "full" else ["--num-examples", nex]
    attr = q(["--ig-steps", ig_steps, "--split", "train", *nex_flag])
    pp = "PYTHONPATH=EAP-IG/src:."            # how the fork's own scripts find `eap`
    cmd = (f"{pp} $PY run_attribution.py {q(common)} {attr} && "
           f"{pp} $PY run_evaluation.py {q(common)} {q(['--split', 'validation', '--output-dir', edir])}")
    done = f"{edir}/{method}_patching_node/{task.replace('_', '-')}_{model}_validation_abs-*.pkl"
    return model, (C.ENV[model], str(C.MIB_DIR), done, cmd)


def jobs_for(phase):
    J = []
    if phase == "smoke":
        task, model = "ioi", "gpt2"
        J.append(arm_job(task, model, "adam8", C.TUNED_LR["adam8"], C.SEED_TUNE))
        J.append(arm_job(task, model, "sgd", C.TUNED_LR["sgd"], C.SEED_TUNE))
        # Determinism: the same config and seed again, written elsewhere. overlap.py --rerun
        # compares the two copies. Jaccard below 1 here is the floor set by GPU nondeterminism.
        J.append(node_job(task, model, C.ARMS["adam8"]["flags"], C.TUNED_LR["adam8"], C.SEED_TUNE,
                          C.RESULTS / "smoke" / "rerun_adam8" / f"s{C.SEED_TUNE}"))
        # Muon "shared" relabelling must match "none" (muon.py). Checked on GPU here.
        J.append(muon_job(C.MUON_TUNED_LR, "none", 0, C.SEED_TUNE))
        J.append(muon_job(C.MUON_TUNED_LR, "shared", 1, C.SEED_TUNE))
        J.append(baseline_job("ixg", task, model))
        # Environment checks for the bigger models: 20 steps, 50 eval examples.
        for t, m in [("ioi", "qwen2.5"), ("ioi", "gemma2")]:
            J.append(node_job(t, m, C.ARMS["adam8"]["flags"], C.TUNED_LR["adam8"], C.SEED_TUNE,
                              C.RESULTS / "smoke" / f"tiny_{m}" / f"s{C.SEED_TUNE}",
                              extra=["--steps", "20", "--eval-examples", "50"]))
    elif phase == "pilot":
        lr = C.TUNED_LR[C.PILOT_ARM]
        for task, model in C.PILOT_CELLS:
            for seed in C.PILOT_SEEDS:
                J.append(arm_job(task, model, C.PILOT_ARM, lr, seed))
            # Same config and seed as the first pilot run, written elsewhere. It runs in the same
            # job setup as the other pilot runs, so it measures the nondeterminism floor there.
            J.append(node_job(task, model, C.ARMS[C.PILOT_ARM]["flags"], lr, C.SEED_TUNE,
                              C.rerun_dir()))
    elif phase == "lr":
        for arm, spec in C.ARMS.items():
            for lr in spec["lr_grid"]:
                for task, model in C.CELLS:
                    J.append(arm_job(task, model, arm, lr, C.SEED_TUNE))
    elif phase == "main":
        for arm in C.ARMS:
            for seed in C.SEEDS:
                for task, model in C.CELLS:
                    J.append(arm_job(task, model, arm, C.TUNED_LR[arm], seed))
    elif phase == "baselines":
        for name in C.BASELINES:
            for task, model in C.CELLS:
                J.append(baseline_job(name, task, model))
    elif phase == "h3lr":
        for lr in C.MUON_LR_GRID:
            J.append(muon_job(lr, "none", 0, C.SEED_TUNE))
    elif phase == "h3":
        for seed in C.SEEDS:
            for relabel, r in C.RELABELS:
                J.append(muon_job(C.MUON_TUNED_LR, relabel, r, seed))
    elif phase == "h2lr":
        for arm, spec in C.H2_ARMS.items():
            for lr in spec["lr_grid"]:
                J.append(neuron_job(arm, lr, C.SEED_TUNE))
    elif phase == "h2":
        for arm in C.H2_ARMS:
            for seed in C.SEEDS:
                J.append(neuron_job(arm, C.H2_TUNED_LR[arm], seed))
    by_model = defaultdict(list)
    for model, line in J:
        if line not in by_model[model]:
            by_model[model].append(line)
    return by_model


def is_done(done_glob):
    return bool(glob.glob(done_glob))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=PHASES)
    ap.add_argument("--status", action="store_true", help="report progress only; write nothing")
    ap.add_argument("--tc", type=int, default=8, help="max concurrent array tasks (qsub -tc)")
    ap.add_argument("--pack", type=int, default=None, help="override PACKING[model]['pack']")
    a = ap.parse_args()

    mdir = C.RESULTS / "manifests"
    by_model = jobs_for(a.phase)
    if not a.status:
        mdir.mkdir(parents=True, exist_ok=True)
        print(f"# results root: {C.RESULTS}")
        print("mkdir -p logs/optim")
    for model, lines in by_model.items():
        path = mdir / f"{a.phase}.{model}.tsv"
        n_done = sum(is_done(l[2]) for l in lines)
        if a.status:
            print(f"{a.phase}.{model}: {n_done}/{len(lines)} done")
            continue
        path.write_text("".join("\t".join(l) + "\n" for l in lines))
        pk = C.PACKING[model]
        pack = a.pack or pk["pack"]
        n_tasks = math.ceil(len(lines) / pack)
        print(f"# {path.name}: {len(lines)} runs in {n_tasks} task(s) of up to {pack} "
              f"(one after another); {n_done} already done")
        if a.pack and a.pack > pk["pack"]:
            print(f"# --pack {a.pack} > PACKING's {pk['pack']}: raise -l h_rt below to fit {a.pack} runs")
        print(f"qsub -N optim-{a.phase}-{model} -t 1-{n_tasks} -tc {a.tc} "
              f"-l gpu_type={C.GPU_TYPE} -l h_rt={pk['h_rt']} -v PACK={pack} "
              f"scripts/optim/launch/array.qsub {path}")


if __name__ == "__main__":
    main()
