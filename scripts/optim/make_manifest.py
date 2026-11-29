"""Write the job list for one phase of the optimizer study and print its qsub lines.

    python scripts/optim/make_manifest.py smoke            # write + print submit commands
    python scripts/optim/make_manifest.py lr --status      # done / total per manifest, no writing

One manifest per (phase, model), because SGE array tasks share one resource request and the
packing differs by model. They are written to $MATTR_OPTIM_RESULTS/manifests/<phase>.<model>.tsv.
Each line is ``env <TAB> cwd <TAB> done-glob <TAB> command``. launch/array.qsub packs
configs.PACKING[model]["pack"] lines into each array task and runs them one after another on one
GPU of type configs.GPU_TYPE. It skips lines whose done-glob already matches, so resubmitting a
whole array only reruns what is missing. Commands end with configs.WANDB_ARGS, which the job's
shell expands from the submitter's local.env. This script never submits anything itself.

Phases (README.md has the plan):
  pilot      18 Adam seeds and a same-seed rerun, on each of CELLS (done)
  smoke      what has not run on a GPU yet: Muon's 1 x N block, SGD, a rerun of an existing Adam
             run per cell, and 20 steps of Qwen2.5-7B (its timing sets PACKING)
  optim      OPTIM_ARMS at their base lr, SEEDS, CELLS
  lr         every setting of the lr grids (Muon included), SEEDS, CELLS
  big        the recipe on Qwen2.5-7B, BIG_SEEDS, for each of BIG_STEPS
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

PHASES = ["pilot", "smoke", "optim", "lr", "big"]


def q(xs):
    return " ".join(shlex.quote(str(x)) for x in xs)


def wandb_name(out, task, model):
    """e.g. node-adam8_lr0.05-ioi_gpt2-s10000: the run directory in one string, so a wandb run
    maps straight back to its files."""
    out = Path(out)
    return f"{out.parent.parent.name}-{out.parent.name}-{task}_{model}-{out.name}"


def job(task, model, arm, lr, seed, steps=C.STEPS, out=None, extra=()):
    out = out or C.node_dir(arm, lr, seed, steps)
    cmd = ("$PY scripts/mib/eval_mib.py "
           + q(["--model", model, "--task", task, *C.ARMS[arm]["flags"], "--lr", C.fmt(lr),
                "--seed", seed, "--steps", steps, *C.NODE_COMMON, *extra,
                "--wandb-name", wandb_name(out, task, model), "--output", out])
           + " " + C.WANDB_ARGS)                  # unquoted on purpose: expanded in the job
    return model, (C.ENV[model], str(C.ROOT), f"{out}/{task}_{model}_validation.pkl", cmd)


def jobs_for(phase):
    J = []
    arm0, lr0 = C.PILOT_ARM, C.base_lr(C.PILOT_ARM)
    if phase == "pilot":
        for task, model in C.CELLS:
            for seed in C.PILOT_SEEDS:
                J.append(job(task, model, arm0, lr0, seed))
            J.append(job(task, model, arm0, lr0, C.RERUN_SEEDS[0], out=C.rerun_dir(C.RERUN_SEEDS[0])))
    elif phase == "smoke":
        # The two GPT-2 runs are ordinary `optim` / `lr` runs, so nothing is thrown away.
        for arm in ("sgd", "muon"):
            J.append(job("ioi", "gpt2", arm, C.base_lr(arm), C.SEEDS[0]))
        # SEEDS' Adam runs came from another launcher (PILOT_SEEDS in configs.py). Rerunning one
        # here must give the same scores, or they cannot stand in for this pipeline's runs.
        for task, model in C.CELLS:
            J.append(job(task, model, arm0, lr0, C.RERUN_SEEDS[1], out=C.rerun_dir(C.RERUN_SEEDS[1])))
        task, model = C.BIG_CELL
        J.append(job(task, model, arm0, lr0, C.BIG_SEEDS[0], steps=20, extra=["--eval-examples", "50"],
                     out=C.RESULTS / "smoke" / f"tiny_{model}" / f"s{C.BIG_SEEDS[0]}"))
    elif phase in ("optim", "lr"):
        todo = [(arm, C.base_lr(arm)) for arm in C.OPTIM_ARMS] if phase == "optim" else C.settings()
        for arm, lr in todo:
            for task, model in C.CELLS:
                for seed in C.SEEDS:
                    J.append(job(task, model, arm, lr, seed))
    elif phase == "big":
        task, model = C.BIG_CELL
        for steps in C.BIG_STEPS:
            for seed in C.BIG_SEEDS:
                J.append(job(task, model, arm0, lr0, seed, steps=steps,
                             extra=["--eval-examples", C.BIG_EVAL_EXAMPLES]))
    by_model = defaultdict(list)
    for model, line in J:
        if line not in by_model[model]:
            by_model[model].append(line)
    return by_model


def is_done(done_glob):
    return bool(glob.glob(done_glob))


def foreign(line):
    """The symlink a line's run would write through, or None. A teammate's runs are linked into
    node/ (configs.PILOT_SEEDS), so an unfinished line there would put files in their directory."""
    out = Path(line[2]).parent
    return out if out.is_symlink() and not is_done(line[2]) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=PHASES)
    ap.add_argument("--status", action="store_true", help="report progress only; write nothing")
    ap.add_argument("--tc", type=int, default=8, help="max concurrent array tasks (qsub -tc)")
    ap.add_argument("--pack", type=int, default=None, help="override PACKING[model]['pack']")
    a = ap.parse_args()

    mdir = C.RESULTS / "manifests"
    by_model = jobs_for(a.phase)
    links = [foreign(l) for lines in by_model.values() for l in lines if foreign(l)]
    if links and not a.status:
        sys.exit("not written: these unfinished runs would write through symlinks into a teammate's "
                 "directory (use other seeds):\n  " + "\n  ".join(map(str, links)))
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
        # Line order is fixed. array.qsub finds its lines by number when a task STARTS, so
        # reordering (say, unfinished lines first) would break an array that is still queued.
        path.write_text("".join("\t".join(l) + "\n" for l in lines))
        pk = C.PACKING[model]
        pack = a.pack or pk["pack"]
        n_tasks = math.ceil(len(lines) / pack)
        print(f"# {path.name}: {len(lines)} runs in {n_tasks} task(s) of up to {pack} "
              f"(one after another); {n_done} already done")
        if n_done == len(lines):
            continue
        if a.pack and a.pack > pk["pack"]:
            print(f"# --pack {a.pack} > PACKING's {pk['pack']}: raise -l h_rt below to fit {a.pack} runs")
        extra = f" {pk['qsub']}" if pk.get("qsub") else ""
        print(f"qsub -N optim-{a.phase}-{model} -t 1-{n_tasks} -tc {a.tc} "
              f"-l gpu_type={C.GPU_TYPE} -l h_rt={pk['h_rt']}{extra} -v PACK={pack} "
              f"scripts/optim/launch/array.qsub {path}")


if __name__ == "__main__":
    main()
