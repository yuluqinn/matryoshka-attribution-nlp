"""Performance of every run: CPR, Compactness, faithfulness and accuracy. CPU.

    python scripts/optim/summarize.py

One line per setting and cell: mean +- sd over seeds (n = number of seeds found), on the split the
runs were evaluated on (validation), CPR's coefficient of variation, and how many runs failed
(overlap.failed: the input node is outside the 20% circuit, so faithfulness is 0 at every compared size). Writes analysis/perf.csv
with one row per run. Qwen2.5-7B is evaluated on BIG_EVAL_EXAMPLES prompts, so its numbers are not
comparable with the other models'.
"""
import argparse
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import configs as C  # noqa: E402
from overlap import failed, load_node_scores, load_perf, write_csv  # noqa: E402

SHOW = (0.05, 0.1, 0.2)


def collect():
    """[(setting, seed, task, model, perf)] for every finished run under RESULTS/node."""
    out = []
    for cfg in sorted((C.RESULTS / "node").glob("*")):
        for sd in sorted(cfg.glob("s*")):
            for task, model in [*C.CELLS, C.BIG_CELL]:
                pf = load_perf(sd, task, model)
                imp = sd / f"{task}_{model}_importances.json"
                if pf is not None:
                    pf["failed"] = failed(load_node_scores(imp)) if imp.exists() else None
                    out.append((cfg.name, int(sd.name[1:]), task, model, pf))
    return out


def ms(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    if not xs:
        return "   --       "
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return f"{statistics.mean(xs):6.3f}+-{sd:5.3f}"


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    runs = collect()
    if not runs:
        print(f"no finished runs under {C.RESULTS}")
        return
    rows, groups = [], {}
    for setting, seed, task, model, pf in runs:
        groups.setdefault((task, model, setting), []).append(pf)
        rows.append({"setting": setting, "seed": seed, "task": task, "model": model,
                     "cpr": pf["cpr"], "compactness": pf["compactness"], "failed": pf["failed"],
                     **{f"faith_{q}": pf["faith"][q] for q in C.MIB_PCTS},
                     **{f"acc_{q}": pf["acc"][q] for q in C.MIB_PCTS}})
    print(f"{'cell':18s}{'setting':24s}{'n':>3s}{'failed':>7s}  {'CPR':15s}{'CV':>7s}  {'Compactness':15s}"
          + "".join(f"{'faith@' + format(p, '.0%'):15s}" for p in SHOW))
    for (task, model, setting), pfs in sorted(groups.items()):
        cpr = [p["cpr"] for p in pfs]
        cv = f"{statistics.stdev(cpr) / statistics.mean(cpr):6.2%}" if len(cpr) > 1 else "    --"
        nf = sum(bool(p["failed"]) for p in pfs)
        print(f"{task + '/' + model:18s}{setting:24s}{len(pfs):3d}{nf:7d}  {ms(cpr):15s}{cv:>7s}  "
              f"{ms([p['compactness'] for p in pfs]):15s}"
              + "".join(f"{ms([p['faith'][q] for p in pfs]):15s}" for q in SHOW))
    write_csv(rows, "perf.csv")


if __name__ == "__main__":
    main()
