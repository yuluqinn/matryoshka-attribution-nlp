"""Write the job list for one phase of the optimizer study and print its qsub lines.

    python scripts/optim/make_manifest.py smoke            # write + print submit commands
    python scripts/optim/make_manifest.py lr --only sgd    # SGD's runs only: an arm, or a setting like sgd_lr3
    python scripts/optim/make_manifest.py lr --status      # done / total, everyone's; no writing

A manifest holds YOUR runs only: the seeds configs.SEED_BLOCKS gives you (MATTR_OPTIM_OWNER in your
local.env says who you are). It is written to configs.MANIFESTS, your own directory: it holds your clone's paths, and each job
reads its line when it starts, so a list rewritten by someone else's clone would break your jobs.

One manifest per (phase, model), because SGE array tasks share one resource request and the
packing differs by model. They are written to <your manifests>/<phase>[-<only>].<model>.tsv.
Each line is ``env <TAB> cwd <TAB> done-glob <TAB> command``. launch/array.qsub packs
configs.PACKING[model]["pack"] lines into each array task and runs them one after another on one
GPU of type configs.GPU_TYPE. It skips lines whose done-glob already matches, so resubmitting a
whole array only reruns what is missing. Runs that another launcher makes (configs.EXTERNAL) are
not listed. Commands end with configs.WANDB_ARGS, which the job's
shell expands from the submitter's local.env. This script never submits anything itself.

Phases (README.md has the plan):
  pilot      18 Adam seeds and a same-seed rerun, on each of CELLS (done)
  smoke      what has not run on a GPU yet, with each person's first seed: Muon's 1 x N block and SGD
             (GPT-2), the RERUNS that are theirs, and 20 steps of Qwen2.5-7B (its timing sets PACKING)
  optim      OPTIM_ARMS at their base lr, SEEDS, CELLS
  lr         every setting of the lr grids (Muon included), SEEDS, CELLS
  big        the recipe on Qwen2.5-7B, BIG_SEEDS (your block of them), for each of BIG_STEPS
  biglr      every other setting of the lr grids on Qwen2.5-7B, 500 steps, BIG_SEEDS (your block)
"""
import argparse
import glob
import math
import os
import shlex
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import configs as C  # noqa: E402

PHASES = ["pilot", "smoke", "optim", "lr", "big", "biglr"]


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


def jobs_for(phase, owner=None, only=None):
    """{model: lines} of one person's runs (owner None: everyone's); only: arms or setting names."""
    mine = set(C.SEEDS if owner is None else C.owner_seeds(owner))
    J = []

    def add(*args, **kw):
        """job(...) if its seed is in the block and its setting is in `only`."""
        arm, lr, seed = args[2:5]
        names = {arm, C.setting_name(arm, lr)}
        if seed in mine and (only is None or names & set(only)):
            J.append(job(*args, **kw))

    arm0, lr0 = C.PILOT_ARM, C.base_lr(C.PILOT_ARM)
    big_extra = ["--eval-examples", C.BIG_EVAL_EXAMPLES, "--batch-size", C.BIG_EVAL_BATCH]
    if phase == "pilot":
        for task, model in C.CELLS:
            for seed in C.PILOT_SEEDS:
                add(task, model, arm0, lr0, seed)
            add(task, model, arm0, lr0, 42, out=C.rerun_dir(42))
    elif phase == "smoke":
        # The two GPT-2 runs are ordinary `optim` / `lr` runs, so nothing is thrown away.
        for block in C.SEED_BLOCKS.values():
            for arm in ("sgd", "muon"):
                add("ioi", "gpt2", arm, C.base_lr(arm), block[0])
        # Reruns of existing Adam runs. They must give the same scores, or those runs cannot stand
        # in for this pipeline's.
        for (seed, tag), models in C.RERUNS.items():
            for task, model in C.CELLS:
                if model in models:
                    add(task, model, arm0, lr0, seed, out=C.rerun_dir(seed, tag))
        task, model = C.BIG_CELL
        for block in C.SEED_BLOCKS.values():
            add(task, model, arm0, lr0, block[0], steps=20,
                extra=["--eval-examples", "50", "--batch-size", C.BIG_EVAL_BATCH],
                out=C.RESULTS / "smoke" / f"tiny_{model}" / f"s{block[0]}")
    elif phase in ("optim", "lr"):
        todo = [(arm, C.base_lr(arm)) for arm in C.OPTIM_ARMS] if phase == "optim" else C.settings()
        for arm, lr in todo:
            for task, model in C.CELLS:
                for seed in C.SEEDS:
                    if seed not in C.EXTERNAL.get((arm, lr), ()):
                        add(task, model, arm, lr, seed)
    elif phase == "big":
        task, model = C.BIG_CELL
        for steps in C.BIG_STEPS:
            for seed in C.BIG_SEEDS:
                add(task, model, arm0, lr0, seed, steps=steps, extra=big_extra)
    elif phase == "biglr":
        # Seeds outermost and each arm's smallest lr first: an array that is cut short still holds
        # whole seeds, and its first tasks try every optimizer. `big` made Adam at its base lr.
        task, model = C.BIG_CELL
        todo = sorted((s for s in C.settings() if s != (arm0, lr0)),
                      key=lambda s: C.ARMS[s[0]]["lrs"].index(s[1]))
        for seed in C.BIG_SEEDS:
            for arm, lr in todo:
                add(task, model, arm, lr, seed, extra=big_extra)
    by_model = defaultdict(list)
    for model, line in J:
        if line not in by_model[model]:
            by_model[model].append(line)
    return by_model


def is_done(done_glob):
    return bool(glob.glob(done_glob))


def foreign(line):
    """The symlink a line's run would write through into someone else's directory, or None. A
    teammate's runs are linked into node/ (configs.EXTERNAL), so an unfinished line there would put
    files in their directory. A link to your own directory is yours to write through."""
    out = Path(line[2]).parent
    if not out.is_symlink() or is_done(line[2]):
        return None
    return None if out.exists() and out.stat().st_uid == os.getuid() else out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=PHASES)
    ap.add_argument("--status", action="store_true", help="report progress only, for everyone; write nothing")
    ap.add_argument("--only", nargs="+", metavar="ARM|SETTING", help="keep these: an arm (sgd) or a setting (sgd_lr3)")
    ap.add_argument("--tc", type=int, default=8, help="max concurrent array tasks (qsub -tc)")
    ap.add_argument("--pack", type=int, default=None, help="override PACKING[model]['pack']")
    a = ap.parse_args()

    if a.status:
        for owner in C.SEED_BLOCKS:
            for model, lines in jobs_for(a.phase, owner, a.only).items():
                print(f"{a.phase}.{model} {owner}: {sum(is_done(l[2]) for l in lines)}/{len(lines)} done")
        return
    valid = {x for arm, lr in C.settings() for x in (arm, C.setting_name(arm, lr))}
    if a.only and set(a.only) - valid:
        ap.error(f"--only {' '.join(sorted(set(a.only) - valid))}: not one of {' '.join(sorted(valid))}")
    mdir = C.MANIFESTS
    by_model = jobs_for(a.phase, C.OWNER, a.only)
    links = [foreign(l) for lines in by_model.values() for l in lines if foreign(l)]
    if links:
        sys.exit("not written: these unfinished runs would write through symlinks into a teammate's "
                 "directory (use other seeds):\n  " + "\n  ".join(map(str, links)))
    mdir.mkdir(parents=True, exist_ok=True)
    print(f"# {C.OWNER}: seeds {C.owner_seeds()[0]}-{C.owner_seeds()[-1]}; results root: {C.RESULTS}")
    if not by_model:
        print("# no runs of yours in this phase")
    print(f"mkdir -p {C.LOGS}")
    tag = f"{a.phase}-{'+'.join(a.only)}" if a.only else a.phase
    for model, lines in by_model.items():
        path = mdir / f"{tag}.{model}.tsv"
        n_done = sum(is_done(l[2]) for l in lines)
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
        print(f"qsub -N optim-{tag}-{model} -t 1-{n_tasks} -tc {a.tc} -o {C.LOGS}/ "
              f"-l gpu_type={C.GPU_TYPE} -l h_rt={pk['h_rt']}{extra} -v PACK={pack} "
              f"scripts/optim/launch/array.qsub {path}")


if __name__ == "__main__":
    main()
