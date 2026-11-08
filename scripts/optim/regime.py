"""Which regime is Adam in, and when does each circuit stop changing? From score snapshots. CPU.

    python scripts/optim/regime.py [--pct 0.05]

Reads <task>_<model>_snapshots.pt (eval_mib.py --snapshot-every) for every H1 arm at TUNED_LR.

Adam regime. r = sqrt(v_hat) / eps per node. r >> 1 is the sign-like regime, where the update
is about lr * m_hat / sqrt(v_hat) and gradient size divides out. r << 1 is SGD with momentum at
lr / eps. Reported per snapshot: the 10/50/90% quantiles of r over all nodes, the fraction of
nodes with r > 1, and the median over the final circuit's nodes. The label at the last snapshot
uses the circuit median: > 10 sign-like, < 0.1 sgd-like, otherwise mixed. If adam2 (eps 1e-2)
is still sign-like at node level, raising eps cannot make it behave like SGD there.

Stability. The Jaccard index between the circuit (top pct, input excluded) at each snapshot and
the final circuit. It shows whether 500 steps is enough for each optimizer to settle.
"""
import argparse
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import configs as C  # noqa: E402
from overlap import f3, jaccard, top_set, write_csv  # noqa: E402


def label(r_median):
    if r_median != r_median:
        return "--"
    return "sign-like" if r_median > 10 else ("sgd-like" if r_median < 0.1 else "mixed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pct", type=float, default=0.05)
    a = ap.parse_args()
    rows = []
    for arm in C.ARMS:
        for task, model in C.CELLS:
            for seed in C.SEEDS:
                p = C.node_dir(arm, C.TUNED_LR[arm], seed) / f"{task}_{model}_snapshots.pt"
                if not p.exists():
                    continue
                S = torch.load(p, map_location="cpu", weights_only=False)
                names, steps, sc = S["names"], S["step"], S["scores"]
                final = top_set(dict(zip(names, sc[-1].tolist())), a.pct, exclude_input=True)
                cidx = torch.tensor([names.index(n) for n in final], dtype=torch.long)
                for t, step in enumerate(steps):
                    cur = top_set(dict(zip(names, sc[t].tolist())), a.pct, exclude_input=True)
                    row = {"arm": arm, "task": task, "model": model, "seed": seed, "step": step,
                           "stability": jaccard(cur, final)}
                    if S.get("sqrt_vhat") is not None and S.get("adam_eps"):
                        r = S["sqrt_vhat"][t].double() / S["adam_eps"]
                        q = torch.quantile(r, torch.tensor([0.1, 0.5, 0.9], dtype=torch.double))
                        row.update({"r_p10": float(q[0]), "r_p50": float(q[1]), "r_p90": float(q[2]),
                                    "frac_r_gt1": float((r > 1).double().mean()),
                                    "r_circuit_p50": float(r[cidx].median()) if len(cidx) else float("nan")})
                    rows.append(row)
    if not rows:
        print(f"no snapshots under {C.RESULTS / 'node'}")
        return

    last = {}
    for r in rows:
        k = (r["arm"], r["task"], r["model"], r["seed"])
        if k not in last or r["step"] > last[k]["step"]:
            last[k] = r
    print(f"=== Adam regime at the last snapshot (median over seeds; circuit = top {a.pct:.0%}) ===")
    print(f"{'arm':7s}{'cell':18s}{'r p50':>9s}{'r>1':>7s}{'circ p50':>10s}  regime")
    keys = sorted({(arm, t, m) for arm, t, m, _ in last})
    for arm, t, m in keys:
        xs = [v for (a_, t_, m_, _), v in last.items() if (a_, t_, m_) == (arm, t, m) and "r_p50" in v]
        if not xs:
            continue
        med = lambda f: statistics.median(x[f] for x in xs)   # noqa: E731
        print(f"{arm:7s}{t + '/' + m:18s}{med('r_p50'):9.3g}{med('frac_r_gt1'):7.2f}"
              f"{med('r_circuit_p50'):10.3g}  {label(med('r_circuit_p50'))}")
    print(f"\n=== Stability: Jaccard(circuit at step, final circuit), mean over seeds ===")
    steps = sorted({r["step"] for r in rows})
    show = [s for s in steps if s in (50, 100, 200, 300, 400)] or steps[:5]
    print(f"{'arm':7s}{'cell':18s}" + "".join(f"{'@' + str(s):>8s}" for s in show))
    for arm, t, m in keys:
        vals = []
        for s in show:
            xs = [r["stability"] for r in rows if (r["arm"], r["task"], r["model"], r["step"]) == (arm, t, m, s)]
            vals.append(statistics.mean(xs) if xs else float("nan"))
        print(f"{arm:7s}{t + '/' + m:18s}" + "".join(f"{f3(v):>8s}" for v in vals))
    write_csv(rows, f"regime_pct{a.pct:g}.csv")


if __name__ == "__main__":
    main()
