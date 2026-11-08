"""Performance of every run: CPR, Compactness, and faithfulness / accuracy at small sizes. CPU.

    python scripts/optim/summarize.py              # every node and Muon config on disk
    python scripts/optim/summarize.py --pick-lr    # also: the lr each arm should use in `main`

Values are mean +- sd over seeds (n = number of seeds found), on the split the runs were
evaluated on (validation). --pick-lr ranks each arm's LR grid by the seed-42 metric averaged over
the six cells. It only considers an lr when all six cells have finished, and it never edits
configs.py: copy the pick into TUNED_LR / MUON_TUNED_LR yourself and say so in the PR.
"""
import argparse
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import configs as C  # noqa: E402
from overlap import load_perf, write_csv  # noqa: E402

SMALL = (0.01, 0.02, 0.05)


def collect():
    """[(kind, config, seed, task, model, perf)] for every finished run under RESULTS."""
    out = []
    for kind, cells in (("node", C.CELLS), ("muon", [C.H3_CELL])):
        for cfg in sorted((C.RESULTS / kind).glob("*")):
            for sd in sorted(cfg.glob("s*")):
                for task, model in cells:
                    pf = load_perf(sd, task, model)
                    if pf is not None:
                        out.append((kind, cfg.name, int(sd.name[1:]), task, model, pf))
    return out


def ms(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    if not xs:
        return "   --       "
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return f"{statistics.mean(xs):6.3f}+-{sd:5.3f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pick-lr", action="store_true")
    ap.add_argument("--metric", default="cpr", choices=["cpr", "compactness"])
    a = ap.parse_args()
    runs = collect()
    if not runs:
        print(f"no finished runs under {C.RESULTS}")
        return

    rows = []
    groups = {}
    for kind, cfg, seed, task, model, pf in runs:
        groups.setdefault((kind, cfg, task, model), []).append((seed, pf))
    print(f"{'config':28s}{'cell':18s}{'n':>3s}  {'CPR':14s}{'Compactness':14s}"
          + "".join(f"{'faith@' + format(p, '.0%'):14s}" for p in SMALL))
    for (kind, cfg, task, model), xs in sorted(groups.items()):
        pfs = [pf for _, pf in xs]
        print(f"{kind + '/' + cfg:28s}{task + '/' + model:18s}{len(xs):3d}  "
              f"{ms([p['cpr'] for p in pfs]):14s}{ms([p['compactness'] for p in pfs]):14s}"
              + "".join(f"{ms([p['faith'][q] for p in pfs]):14s}" for q in SMALL))
        for seed, pf in xs:
            rows.append({"kind": kind, "config": cfg, "seed": seed, "task": task, "model": model,
                         "cpr": pf["cpr"], "compactness": pf["compactness"],
                         **{f"faith_{q}": pf["faith"][q] for q in C.MIB_PCTS},
                         **{f"acc_{q}": pf["acc"][q] for q in C.MIB_PCTS}})
    write_csv(rows, "perf.csv")

    if a.pick_lr:
        print(f"\n=== LR pick: seed {C.SEED_TUNE}, mean {a.metric} over cells (higher is better) ===")
        perf = {(cfg, task, model): pf[a.metric] for kind, cfg, seed, task, model, pf in runs
                if seed == C.SEED_TUNE}
        for arm, spec in C.ARMS.items():
            scored = []
            for lr in spec["lr_grid"]:
                vals = [perf.get((f"{arm}_lr{C.fmt(lr)}", t, m)) for t, m in C.CELLS]
                done = [v for v in vals if v is not None]
                if len(done) == len(C.CELLS):
                    scored.append((statistics.mean(done), lr))
                print(f"  {arm:6s} lr={C.fmt(lr):6s} cells done {len(done)}/{len(C.CELLS)}"
                      + (f"  mean {statistics.mean(done):.3f}" if done else ""))
            if scored:
                best = max(scored)[1]
                edge = " (at the edge of the grid: extend it)" if best in (min(spec["lr_grid"]), max(spec["lr_grid"])) else ""
                print(f"  -> {arm}: pick lr={C.fmt(best)} (TUNED_LR now {C.fmt(C.TUNED_LR[arm])}){edge}")
        t, m = C.H3_CELL
        mu = [(perf[(f"lr{C.fmt(lr)}_none", t, m)], lr) for lr in C.MUON_LR_GRID
              if (f"lr{C.fmt(lr)}_none", t, m) in perf]
        if mu:
            print(f"  muon on {t}/{m}: " + ", ".join(f"lr={C.fmt(lr)}: {v:.3f}" for v, lr in sorted(mu, key=lambda x: x[1]))
                  + f"  -> pick lr={C.fmt(max(mu)[1])} (MUON_TUNED_LR now {C.fmt(C.MUON_TUNED_LR)})")


if __name__ == "__main__":
    main()
