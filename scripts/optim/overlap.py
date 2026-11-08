"""Do different optimizers (or relabellings, or reruns) select the same circuit? CPU only.

    python scripts/optim/overlap.py h1      [--pcts 0.01 0.02 0.05] [--include-input] [--margin 0.1]
    python scripts/optim/overlap.py h3      [--only heads]
    python scripts/optim/overlap.py h2      [--ks 100 1000 10000]
    python scripts/optim/overlap.py rerun                       # smoke: GPU determinism floor

Circuits follow MIB's rule exactly: the top int(pct * n_scored) nodes by signed score
(absolute=False, as in eval_mib.py), with the input node counted. Then, by default, the input
node is removed before comparing (it is in nearly every circuit; --include-input keeps it).
Overlap is the Jaccard index of two such circuits.

h1. For each cell, size and pair of arms (G, H):
  W_G      mean Jaccard over pairs of G's runs (all pairs have different seeds)
  C_GH     mean Jaccard over (G run, H run) pairs with DIFFERENT seeds. Same-seed pairs share
           data order and k draws (configs.py), so including them would favour the cross pairs.
           They are reported separately as `cross_paired`.
  gap      (W_G + W_H) / 2 - C_GH. A positive gap means the two optimizers agree less with each
           other than with themselves.
  CI       bootstrap over runs: each arm's runs are resampled with replacement, independently.
H1 counts as supported at a size when the CI (90% by default, i.e. TOST at alpha = 0.05) lies
inside [-margin, margin], and only at sizes where both arms pass the validation performance
gate: mean faithfulness >= --perf-min for both, and |difference| <= --perf-tol. The pooled row
averages the gap over the eligible cells, resampling each cell independently.

h3. Muon on IOI / GPT-2: the overlap between relabellings at a fixed seed (the identity
layout plus the per-layer relabellings), against the overlap between seeds at the identity
layout. The shared-permutation control should overlap the identity layout completely.

h2. The h1 statistics on neuron score vectors (eval_sva .scores.pt), at absolute sizes --ks.
There is no performance gate yet.

Writes CSVs to $MATTR_OPTIM_RESULTS/analysis/ and prints a summary.
"""
import argparse
import csv
import glob
import itertools
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import configs as C  # noqa: E402

# --- circuits and overlap (unit-tested in tests/test_optim.py) --------------------------------


def circuit_size(pct, n_scored):
    """MIB's evaluate_area_under_curve: curr_num_items = int(pct * n_scored_items)."""
    return int(pct * n_scored)


def top_set(scores, pct=None, exclude_input=False, k=None):
    """The top-n names of a {name: score} dict (n = circuit_size(pct, len(scores)), or k).

    Ties are broken by name so the result is deterministic. exclude_input drops the input node
    after selection, which is the circuit MIB evaluates minus the node that is nearly always in it.
    """
    n = k if k is not None else circuit_size(pct, len(scores))
    top = sorted(scores, key=lambda name: (-scores[name], str(name)))[:n]
    s = frozenset(top)
    return s - {"input"} if exclude_input else s


def jaccard(a, b):
    union = len(a | b)
    return len(a & b) / union if union else float("nan")


def expected_random_jaccard(N, n):
    """E[J] for two independent uniformly random n-subsets of N items (exact, hypergeometric)."""
    if n <= 0 or N <= 0:
        return float("nan")
    from scipy.stats import hypergeom
    i = np.arange(max(0, 2 * n - N), n + 1)
    pmf = hypergeom.pmf(i, N, n, n)
    return float(np.sum(pmf * i / (2 * n - i)))


def _items(runs):
    """{seed: set} or [(seed, set), ...] -> list of (seed, set)."""
    return list(runs.items()) if isinstance(runs, dict) else list(runs)


def _jmat(xs, ys):
    return np.array([[jaccard(a, b) for _, b in ys] for _, a in xs], dtype=float)


def _seeds(xs):
    return np.array([s for s, _ in xs])


def _mean_within(J, seeds, idx):
    """Mean over pairs i < j of the resampled runs idx whose seeds differ (same seed = same run)."""
    s = seeds[idx]
    sub = J[np.ix_(idx, idx)]
    mask = np.triu(s[:, None] != s[None, :], k=1)
    return float(sub[mask].mean()) if mask.any() else float("nan")


def _mean_cross(J, sa, sb, ia, ib, same_seed=False):
    a, b = sa[ia], sb[ib]
    sub = J[np.ix_(ia, ib)]
    mask = (a[:, None] == b[None, :]) if same_seed else (a[:, None] != b[None, :])
    return float(sub[mask].mean()) if mask.any() else float("nan")


def mean_within(runs):
    xs = _items(runs)
    return _mean_within(_jmat(xs, xs), _seeds(xs), np.arange(len(xs)))


def mean_cross(a, b, same_seed=False):
    xa, xb = _items(a), _items(b)
    return _mean_cross(_jmat(xa, xb), _seeds(xa), _seeds(xb),
                       np.arange(len(xa)), np.arange(len(xb)), same_seed)


class GapCell:
    """Pairwise Jaccard matrices for two arms in one (cell, size), computed once."""

    def __init__(self, a, b):
        xa, xb = _items(a), _items(b)
        self.sa, self.sb = _seeds(xa), _seeds(xb)
        self.JA, self.JB, self.JAB = _jmat(xa, xa), _jmat(xb, xb), _jmat(xa, xb)
        self.na, self.nb = len(xa), len(xb)

    def gap(self, ia=None, ib=None):
        ia = np.arange(self.na) if ia is None else ia
        ib = np.arange(self.nb) if ib is None else ib
        wa = _mean_within(self.JA, self.sa, ia)
        wb = _mean_within(self.JB, self.sb, ib)
        c = _mean_cross(self.JAB, self.sa, self.sb, ia, ib)
        return (wa + wb) / 2 - c

    def resample(self, rng):
        return self.gap(rng.integers(0, self.na, self.na), rng.integers(0, self.nb, self.nb))


def _ci(est, reps, ci):
    reps = np.asarray(reps, float)
    reps = reps[np.isfinite(reps)]
    if not reps.size:
        return est, float("nan"), float("nan")
    lo, hi = np.percentile(reps, [50 * (1 - ci), 50 * (1 + ci)])
    return est, float(lo), float(hi)


def bootstrap_gap(a, b, n_boot=10000, ci=0.9, seed=0):
    """(gap, lo, hi): the within-minus-cross gap for two arms and its bootstrap CI."""
    cell = GapCell(a, b)
    rng = np.random.default_rng(seed)
    return _ci(cell.gap(), [cell.resample(rng) for _ in range(n_boot)], ci)


def bootstrap_gap_pooled(cells, n_boot=10000, ci=0.9, seed=0):
    """Mean gap over GapCells; each replicate resamples every cell independently."""
    if not cells:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    est = float(np.mean([c.gap() for c in cells]))
    reps = [np.mean([c.resample(rng) for c in cells]) for _ in range(n_boot)]
    return _ci(est, reps, ci)


def decide(lo, hi, margin):
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return "n/a"
    if -margin <= lo and hi <= margin:
        return "equivalent"
    if lo > 0:
        return "cross<within"
    return "inconclusive"


# --- loading runs ---------------------------------------------------------------------------


def load_node_scores(path):
    """{node name: score} from an importances.json (eval_mib or the MIB fork), logits dropped."""
    nodes = json.load(open(path))["nodes"]
    return {k: float(v["score"]) for k, v in nodes.items()
            if k != "logits" and isinstance(v, dict) and v.get("score") is not None}


def load_perf(run_dir, task, model, split="validation"):
    p = Path(run_dir) / f"{task}_{model}_{split}.pkl"
    if not p.exists():
        return None
    r = pickle.load(open(p, "rb"))
    acc = r.get("accuracies")
    acc = [float("nan")] * len(C.MIB_PCTS) if acc is None else acc
    num = lambda x: float("nan") if x is None else float(x)   # noqa: E731
    return {"faith": {p_: float(v) for p_, v in zip(C.MIB_PCTS, r["faithfulnesses"])},
            "acc": {p_: float(v) for p_, v in zip(C.MIB_PCTS, acc)},
            "cpr": num(r.get("area_under")), "compactness": num(r.get("acc_auc"))}


def node_runs(dir_of_seed, task, model, seeds=None):
    """[(seed, scores, perf)] for every seed whose importances.json exists."""
    out = []
    for seed in seeds or C.SEEDS:
        d = Path(dir_of_seed(seed))
        p = d / f"{task}_{model}_importances.json"
        if p.exists():
            out.append((seed, load_node_scores(p), load_perf(d, task, model)))
    return out


def restrict(scores, only):
    if only == "heads":
        return {k: v for k, v in scores.items() if k.startswith("a")}
    if only == "mlps":
        return {k: v for k, v in scores.items() if k.startswith("m")}
    return scores


def spearman_mean(xs, ys, cross):
    from scipy.stats import spearmanr
    vals = []
    for (sa, a), (sb, b) in (itertools.product(xs, ys) if cross else itertools.combinations(xs, 2)):
        if cross and sa == sb:
            continue
        keys = sorted(set(a) & set(b))
        vals.append(spearmanr([a[k] for k in keys], [b[k] for k in keys]).statistic)
    return float(np.mean(vals)) if vals else float("nan")


def write_csv(rows, name):
    if not rows:
        print(f"(no rows for {name})")
        return
    C.ANALYSIS.mkdir(parents=True, exist_ok=True)
    path = C.ANALYSIS / name
    fields = list(dict.fromkeys(k for r in rows for k in r))   # union, first-seen order
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


def f3(x):
    return "  --  " if x is None or not math.isfinite(x) else f"{x:6.3f}"


# --- modes -----------------------------------------------------------------------------------


def run_h1(a):
    arms = {arm: (lambda s, arm=arm: C.node_dir(arm, C.TUNED_LR[arm], s)) for arm in a.arms}
    rows, pooled = [], {}
    for task, model in C.CELLS:
        runs = {arm: [(s, restrict(sc, a.only), pf) for s, sc, pf in node_runs(f, task, model)]
                for arm, f in arms.items()}
        have = {arm: len(r) for arm, r in runs.items()}
        if min(have.values()) < 2:
            print(f"{task}/{model}: skipped, runs per arm {have}")
            continue
        base = {}
        for b in C.BASELINES:
            p = C.baseline_importances(b, task, model)
            if p.exists():
                base[b] = restrict(load_node_scores(p), a.only)
        n_scored = len(next(iter(runs.values()))[0][1])
        for ga, gb in itertools.combinations(a.arms, 2):
            sp_w = (spearman_mean([(s, x) for s, x, _ in runs[ga]], None, False)
                    + spearman_mean([(s, x) for s, x, _ in runs[gb]], None, False)) / 2
            sp_c = spearman_mean([(s, x) for s, x, _ in runs[ga]], [(s, x) for s, x, _ in runs[gb]], True)
            for pct in a.pcts:
                sets = {g: {s: top_set(x, pct, a.exclude_input) for s, x, _ in runs[g]} for g in (ga, gb)}
                n = len(next(iter(sets[ga].values())))
                if n == 0:
                    continue
                cell = GapCell(sets[ga], sets[gb])
                est, lo, hi = bootstrap_gap(sets[ga], sets[gb], a.n_boot, a.ci, a.boot_seed)
                fa = [pf["faith"][pct] for _, _, pf in runs[ga] if pf and pct in pf["faith"]]
                fb = [pf["faith"][pct] for _, _, pf in runs[gb] if pf and pct in pf["faith"]]
                ma = float(np.mean(fa)) if fa else float("nan")
                mb = float(np.mean(fb)) if fb else float("nan")
                eligible = (a.no_gate or (min(ma, mb) >= a.perf_min and abs(ma - mb) <= a.perf_tol))
                row = {"task": task, "model": model, "arm_a": ga, "arm_b": gb, "pct": pct, "n": n,
                       "runs_a": have[ga], "runs_b": have[gb],
                       "within_a": mean_within(sets[ga]), "within_b": mean_within(sets[gb]),
                       "cross": mean_cross(sets[ga], sets[gb]),
                       "cross_paired": mean_cross(sets[ga], sets[gb], same_seed=True),
                       "random": expected_random_jaccard(n_scored - (1 if a.exclude_input else 0),
                                                         n - (0 if a.exclude_input else 0)),
                       "gap": est, "gap_lo": lo, "gap_hi": hi,
                       "faith_a": ma, "faith_b": mb, "eligible": eligible,
                       "decision": decide(lo, hi, a.margin) if eligible else "not eligible",
                       "spearman_within": sp_w, "spearman_cross": sp_c}
                for b, sc in base.items():
                    bs = top_set(sc, pct, a.exclude_input)
                    for g in (ga, gb):
                        row[f"J_{g}_{b}"] = float(np.mean([jaccard(x, bs) for x in sets[g].values()]))
                rows.append(row)
                if eligible:
                    pooled.setdefault((ga, gb, pct), []).append(cell)
    print(f"\n=== H1: within- vs cross-optimizer overlap (Jaccard; {int(a.ci * 100)}% CI; margin {a.margin}) ===")
    print(f"{'cell':18s}{'pair':14s}{'size':>6s}{'n':>4s}{'W_a':>7s}{'W_b':>7s}{'cross':>7s}"
          f"{'rand':>7s}{'gap':>7s}{'  CI':>16s}  decision")
    for r in rows:
        print(f"{r['task'] + '/' + r['model']:18s}{r['arm_a'] + '-' + r['arm_b']:14s}{r['pct']:6.0%}{r['n']:4d}"
              f"{f3(r['within_a'])}{f3(r['within_b'])}{f3(r['cross'])}{f3(r['random'])}{f3(r['gap'])}"
              f"  [{f3(r['gap_lo'])},{f3(r['gap_hi'])}]  {r['decision']}")
    print("\npooled over eligible cells:")
    prow = []
    for (ga, gb, pct), cells in sorted(pooled.items()):
        est, lo, hi = bootstrap_gap_pooled(cells, a.n_boot, a.ci, a.boot_seed)
        d = decide(lo, hi, a.margin)
        prow.append({"arm_a": ga, "arm_b": gb, "pct": pct, "cells": len(cells), "gap": est,
                     "gap_lo": lo, "gap_hi": hi, "decision": d})
        print(f"  {ga + '-' + gb:14s}{pct:6.0%}  cells={len(cells)}  gap={f3(est)}  [{f3(lo)},{f3(hi)}]  {d}")
    sfx = ("" if a.exclude_input else "_withinput") + ("" if a.only == "all" else f"_{a.only}")
    write_csv(rows, f"h1_overlap{sfx}.csv")
    write_csv(prow, f"h1_pooled{sfx}.csv")


def run_h3(a):
    task, model = C.H3_CELL
    lr = C.MUON_TUNED_LR
    by = {}
    for relabel, r in C.RELABELS:
        for s, sc, _ in node_runs(lambda s: C.muon_dir(lr, relabel, r, s), task, model):
            by[(relabel, r, s)] = restrict(sc, a.only)
    if not by:
        print("no Muon runs found")
        return
    rows = []
    rng = np.random.default_rng(a.boot_seed)
    seeds = sorted({s for _, _, s in by})
    for pct in a.pcts:
        sets = {k: top_set(v, pct, a.exclude_input) for k, v in by.items()}
        relab = {}       # seed -> mean J over pairs of {identity, layer relabellings}
        for s in seeds:
            group = [sets[k] for k in sets if k[2] == s and k[0] in ("none", "layer")]
            if len(group) >= 2:
                relab[s] = float(np.mean([jaccard(x, y) for x, y in itertools.combinations(group, 2)]))
        ident = {s: sets[("none", 0, s)] for s in seeds if ("none", 0, s) in sets}
        shared = [jaccard(sets[("none", 0, s)], sets[k]) for k in sets if k[0] == "shared"
                  for s in [k[2]] if ("none", 0, s) in sets]
        j_relab = float(np.mean(list(relab.values()))) if relab else float("nan")
        j_seed = mean_within(ident) if len(ident) >= 2 else float("nan")
        reps = []
        for _ in range(a.n_boot):           # resample training seeds
            pick = rng.choice(seeds, len(seeds))
            jr = np.mean([relab[s] for s in pick if s in relab]) if relab else np.nan
            xs = [(s, ident[s]) for s in pick if s in ident]
            reps.append(mean_within(xs) - jr if len(xs) >= 2 else np.nan)
        est, lo, hi = _ci(j_seed - j_relab, reps, a.ci)
        rows.append({"pct": pct, "n": len(next(iter(sets.values()))), "J_across_relabel": j_relab,
                     "J_across_seed": j_seed, "seed_minus_relabel": est, "lo": lo, "hi": hi,
                     "J_shared_control": float(np.mean(shared)) if shared else float("nan"),
                     "seeds": len(seeds)})
    print(f"\n=== H3: Muon on {task}/{model}, lr {lr} (only={a.only}) ===")
    print(f"{'size':>6s}{'n':>4s}{'J relab':>9s}{'J seed':>8s}{'seed-relab':>12s}{'  CI':>16s}{'shared':>8s}")
    for r in rows:
        print(f"{r['pct']:6.0%}{r['n']:4d}{f3(r['J_across_relabel']):>9s}{f3(r['J_across_seed']):>8s}"
              f"{f3(r['seed_minus_relabel']):>12s}  [{f3(r['lo'])},{f3(r['hi'])}]{f3(r['J_shared_control']):>8s}")
    print("J relab < 1 means the arbitrary head order changes Muon's circuit (H3). seed-relab near or"
          " below 0 means relabelling moves it as much as reseeding does. The shared control should be 1.")
    write_csv(rows, f"h3_overlap{'' if a.only == 'all' else '_' + a.only}.csv")


def run_h2(a):
    import torch
    runs = {}
    for arm in a.arms:
        for s in C.SEEDS:
            g = sorted(glob.glob(str(C.neuron_dir(arm, C.H2_TUNED_LR[arm], s) / "addition_llama3_mlp_*.scores.pt")))
            if g:
                runs.setdefault(arm, []).append((s, torch.load(g[0], map_location="cpu").float()))
    rows = []
    for ga, gb in itertools.combinations(a.arms, 2):
        if len(runs.get(ga, [])) < 2 or len(runs.get(gb, [])) < 2:
            print(f"{ga}-{gb}: not enough neuron runs ({len(runs.get(ga, []))}, {len(runs.get(gb, []))})")
            continue
        N = runs[ga][0][1].numel()
        for k in a.ks:
            sets = {g: {s: frozenset(v.topk(k).indices.tolist()) for s, v in runs[g]} for g in (ga, gb)}
            est, lo, hi = bootstrap_gap(sets[ga], sets[gb], a.n_boot, a.ci, a.boot_seed)
            rows.append({"arm_a": ga, "arm_b": gb, "k": k, "within_a": mean_within(sets[ga]),
                         "within_b": mean_within(sets[gb]), "cross": mean_cross(sets[ga], sets[gb]),
                         "random": expected_random_jaccard(N, k), "gap": est, "gap_lo": lo, "gap_hi": hi,
                         "decision": decide(lo, hi, a.margin)})
    print("\n=== H2: neuron-level overlap (addition / Llama-3.1-8B MLP; no performance gate) ===")
    for r in rows:
        print(f"  {r['arm_a'] + '-' + r['arm_b']:14s}k={r['k']:<7d}W_a={f3(r['within_a'])} W_b={f3(r['within_b'])} "
              f"cross={f3(r['cross'])} gap={f3(r['gap'])} [{f3(r['gap_lo'])},{f3(r['gap_hi'])}] {r['decision']}")
    print("H2 predicts the adam2-sgd cross overlap is larger than the adam8-sgd one.")
    write_csv(rows, "h2_overlap.csv")


def run_rerun(a):
    import torch
    task, model = C.H3_CELL
    pairs = [("adam8 rerun", C.node_dir("adam8", C.TUNED_LR["adam8"], C.SEED_TUNE), C.rerun_dir()),
             ("muon none vs shared1", C.muon_dir(C.MUON_TUNED_LR, "none", 0, C.SEED_TUNE),
              C.muon_dir(C.MUON_TUNED_LR, "shared", 1, C.SEED_TUNE))]
    for label, d1, d2 in pairs:
        p1, p2 = d1 / f"{task}_{model}_importances.json", d2 / f"{task}_{model}_importances.json"
        if not (p1.exists() and p2.exists()):
            print(f"{label}: missing {p1 if not p1.exists() else p2}")
            continue
        s1, s2 = load_node_scores(p1), load_node_scores(p2)
        diff = max(abs(s1[k] - s2[k]) for k in s1)
        js = "  ".join(f"{p:.0%}:{jaccard(top_set(s1, p), top_set(s2, p)):.2f}" for p in a.pcts)
        print(f"{label:24s} max|score diff|={diff:.3g}  Jaccard {js}")
        t1, t2 = d1 / f"{task}_{model}_snapshots.pt", d2 / f"{task}_{model}_snapshots.pt"
        if t1.exists() and t2.exists():
            x = torch.load(t1, map_location="cpu", weights_only=False)["scores"]
            y = torch.load(t2, map_location="cpu", weights_only=False)["scores"]
            print(f"{'':24s} max|snapshot diff| per snapshot: "
                  + " ".join(f"{float((u - v).abs().max()):.1e}" for u, v in zip(x, y)))
    print("Both should be ~1.0. A rerun Jaccard below 1 is the floor GPU nondeterminism sets for every"
          " other comparison.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["h1", "h2", "h3", "rerun"])
    ap.add_argument("--arms", nargs="+", default=list(C.ARMS))
    ap.add_argument("--pcts", nargs="+", type=float, default=list(C.COMPARE_PCTS))
    ap.add_argument("--ks", nargs="+", type=int, default=list(C.H2_KS))
    ap.add_argument("--include-input", action="store_true",
                    help="keep the input node in the compared circuits. By default it is dropped "
                         "after selection: it is in nearly every circuit, so it inflates overlap, "
                         "and at GPT-2's 1%% size (1 node) it is the whole circuit")
    ap.add_argument("--only", default="all", choices=["all", "heads", "mlps"],
                    help="rank only heads (or MLPs); circuit sizes are then fractions of that set")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--ci", type=float, default=0.90)
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--margin", type=float, default=0.1, help="equivalence margin on the Jaccard gap")
    ap.add_argument("--perf-min", type=float, default=0.5,
                    help="gate: both arms' mean validation faithfulness at the size must reach this")
    ap.add_argument("--perf-tol", type=float, default=0.1,
                    help="gate: and differ by at most this")
    ap.add_argument("--no-gate", action="store_true", help="compare at every size (exploration only)")
    a = ap.parse_args()
    a.exclude_input = not a.include_input
    if a.mode == "h2" and a.arms == list(C.ARMS):
        a.arms = list(C.H2_ARMS)
    {"h1": run_h1, "h2": run_h2, "h3": run_h3, "rerun": run_rerun}[a.mode](a)


if __name__ == "__main__":
    main()
