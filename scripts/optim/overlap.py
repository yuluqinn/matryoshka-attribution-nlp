"""Do different optimizers, or learning rates, select the same circuit? CPU only.

    python scripts/optim/overlap.py compare [--pcts 0.1 0.2] [--arms sgd adam8] [--exclude-input]
    python scripts/optim/overlap.py compare --models qwen2.5-7b # the biglr runs; files end in _qwen2.5-7b
    python scripts/optim/overlap.py rerun                       # is the same seed, run twice, exact?

Circuits follow MIB's rule exactly: the top int(pct * n_scored) nodes by signed score
(absolute=False, as in eval_mib.py), input node included. --exclude-input drops the input node
after selection and writes to files ending in _noinput. Overlap is the Jaccard index.

compare. A setting is an (arm, lr). For each cell, size and pair of settings (G, H):
  W_G      mean Jaccard over pairs of G's runs (all pairs have different seeds)
  C_GH     mean Jaccard over (G run, H run) pairs with DIFFERENT seeds. Same-seed pairs share
           data order and k draws (configs.py), so including them would favour the cross pairs.
           They are reported separately as `cross_paired`.
  gap      (W_G + W_H) / 2 - C_GH. A positive gap means the two settings agree less with each
           other than with themselves.
  CI       bootstrap over runs: each setting's runs are resampled with replacement, independently.
  result   `changed` if the CI (90% by default) lies above 0, `negative` if below, else
           `not detected`. With five seeds this detects one systematically swapped component
           (README.md), so read the size of the gap too. `not detected` is not evidence that the
           settings agree.
  extra_swapped   the gap as components of the k-node circuit: how many more differ between two
           runs of G and H than between two runs of one setting.
Each row also has both settings' CPR and faithfulness. A setting that trained badly selects
different components for a dull reason, so compare only settings that perform alike.

Failed runs. Some runs push the input node to the bottom of the ranking. A circuit without the
input node has faithfulness exactly 0 (README.md), so such a run is useless at every compared
size. `failed` = the input node is not in the run's largest compared circuit (top max(--pcts)).
Each row counts them (failed_a, failed_b); --drop-failed leaves them out and writes to files
ending in _nofail.

Pair kinds: `optimizer` (two arms, each at its base lr), `lr` (one arm, two lrs) and `mixed` (two
arms, other lrs). The last summary asks whether an optimizer effect persists across lrs.

Writes analysis/compare.csv and prints the PRIMARY_PCTS rows.
"""
import argparse
import csv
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

    def gaps(self, ia, ib):
        """gap() for many resamples at once: ia and ib are (B, n) index arrays."""
        def within(J, seeds, idx):
            sd = seeds[idx]
            ok = np.triu(np.ones((idx.shape[1],) * 2, bool), 1) & (sd[:, :, None] != sd[:, None, :])
            return _masked_mean(J[idx[:, :, None], idx[:, None, :]], ok)
        sa, sb = self.sa[ia], self.sb[ib]
        cross = _masked_mean(self.JAB[ia[:, :, None], ib[:, None, :]], sa[:, :, None] != sb[:, None, :])
        return (within(self.JA, self.sa, ia) + within(self.JB, self.sb, ib)) / 2 - cross


def _masked_mean(X, ok):
    """Mean of X over ok in each (B, n, m) slice; NaN where ok is empty."""
    n = ok.sum((1, 2))
    return np.where(n > 0, (X * ok).sum((1, 2)) / np.maximum(n, 1), np.nan)


def bootstrap_gap(a, b, n_boot=10000, ci=0.9, seed=0):
    """(gap, lo, hi): the within-minus-cross gap for two settings and its bootstrap CI."""
    cell = GapCell(a, b)
    rng = np.random.default_rng(seed)
    reps = cell.gaps(rng.integers(0, cell.na, (n_boot, cell.na)), rng.integers(0, cell.nb, (n_boot, cell.nb)))
    est, reps = cell.gap(), reps[np.isfinite(reps)]
    if not reps.size:
        return est, float("nan"), float("nan")
    lo, hi = np.percentile(reps, [50 * (1 - ci), 50 * (1 + ci)])
    return est, float(lo), float(hi)


def decide(lo, hi):
    """The report's rule: the circuit changed if the CI of the gap excludes 0."""
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return "n/a"
    return "changed" if lo > 0 else "negative" if hi < 0 else "not detected"


def swapped(J, k):
    """Components of a k-node circuit that differ between two circuits of Jaccard J."""
    return k * (1 - J) / (1 + J)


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


def suffix(exclude_input, only="all"):
    """File-name suffix of a convention, so tables made under different ones never share a name."""
    return ("_noinput" if exclude_input else "") + ("" if only == "all" else f"_{only}")


ALL_CELLS = [*C.CELLS, C.BIG_CELL]
DEFAULT_MODELS = [m for _, m in C.CELLS]


def cells_of(models):
    """The (task, model) cells of these models, in configs order."""
    return [c for c in ALL_CELLS if c[1] in models]


def model_tag(models):
    """File-name part for a choice of models: empty for the default two, so their files keep their
    names; otherwise the models, so Qwen2.5-7B's table never replaces theirs."""
    ms = [m for _, m in cells_of(models)]
    return "" if ms == DEFAULT_MODELS else "_" + "+".join(ms)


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


def failed(scores, pcts=C.COMPARE_PCTS):
    """True if the input node is not in the run's largest compared circuit: its faithfulness is then
    exactly 0 at every compared size."""
    return "input" not in top_set(scores, max(pcts))


def pair_kind(ga, gb):
    """optimizer | lr | mixed, for two (arm, lr) settings."""
    if ga[0] == gb[0]:
        return "lr"
    return "optimizer" if all(lr == C.base_lr(arm) for arm, lr in (ga, gb)) else "mixed"


def _mean(xs):
    xs = [x for x in xs if math.isfinite(x)]
    return float(np.mean(xs)) if xs else float("nan")


def compare_cell(runs, a, task, model, nfail=None):
    """Rows for every pair of settings in one cell. runs: {(arm, lr): [(seed, scores, perf)]};
    nfail: {(arm, lr): failed runs}, for the record only."""
    rows, nfail = [], nfail or {}
    for ga, gb in itertools.combinations(runs, 2):
        ra, rb = runs[ga], runs[gb]
        n_scored = len(ra[0][1])
        for pct in a.pcts:
            sa, sb = ([(s, top_set(x, pct, a.exclude_input)) for s, x, _ in r] for r in (ra, rb))
            k = circuit_size(pct, n_scored)
            if not all(x for _, x in sa + sb):
                continue
            n = len(sa[0][1])          # k, or k - 1 where the input node was in it and dropped
            est, lo, hi = bootstrap_gap(sa, sb, a.n_boot, a.ci, a.boot_seed)
            wa, wb, cross = mean_within(sa), mean_within(sb), mean_cross(sa, sb)
            perf = {}
            for side, r in (("a", ra), ("b", rb)):
                pfs = [pf for _, _, pf in r if pf]
                perf[f"cpr_{side}"] = _mean([pf["cpr"] for pf in pfs])
                perf[f"faith_{side}"] = _mean([pf["faith"][pct] for pf in pfs if pct in pf["faith"]])
            rows.append({"task": task, "model": model, "kind": pair_kind(ga, gb),
                         "a": C.setting_name(*ga), "b": C.setting_name(*gb), "pct": pct, "k": k,
                         "primary": pct in C.PRIMARY_PCTS, "runs_a": len(ra), "runs_b": len(rb),
                         "failed_a": nfail.get(ga, 0), "failed_b": nfail.get(gb, 0),
                         "within_a": wa, "within_b": wb, "cross": cross,
                         "cross_paired": mean_cross(sa, sb, same_seed=True),
                         "random": expected_random_jaccard(n_scored - a.exclude_input, n),
                         "gap": est, "gap_lo": lo, "gap_hi": hi, "result": decide(lo, hi),
                         "extra_swapped": swapped(cross, n) - swapped((wa + wb) / 2, n), **perf})
    return rows


def run_compare(a):
    rows = []
    for task, model in cells_of(a.models):
        runs, nfail = {}, {}
        for arm, lr in C.settings(a.arms):
            found = node_runs(lambda s: C.node_dir(arm, lr, s), task, model, a.seeds)
            bad = [s for s, sc, _ in found if failed(sc, a.pcts)]
            nfail[(arm, lr)] = len(bad)
            r = [(s, restrict(sc, a.only), pf) for s, sc, pf in found if not (a.drop_failed and s in bad)]
            if len(r) >= 2:
                runs[(arm, lr)] = r
            if len(found) < len(a.seeds) or bad:
                print(f"{task}/{model} {C.setting_name(arm, lr)}: {len(found)} of {len(a.seeds)} seeds"
                      + (f"; failed: {bad}" + (" (left out)" if a.drop_failed else "") if bad else ""))
        rows += compare_cell(runs, a, task, model, nfail)
    if not rows:
        print("no pair of settings has two finished runs each")
        return
    print(f"\n{int(a.ci * 100)}% CI of the gap (within - cross Jaccard); changed = CI above 0; "
          f"input node {'dropped' if a.exclude_input else 'included'}; failed runs "
          f"{'left out' if a.drop_failed else 'kept'}")
    for kind, title in (("optimizer", "Optimizers at their base lr"), ("lr", "Learning rates within one optimizer")):
        print(f"\n=== {title} ===")
        print(f"{'cell':16s}{'a':14s}{'b':14s}{'size':>5s}{'k':>4s}{'W_a':>7s}{'W_b':>7s}{'cross':>7s}{'rand':>7s}"
              f"{'gap':>8s}{'CI':>18s}{'swapped':>9s}{'CPR a':>8s}{'CPR b':>7s}  result")
        for r in rows:
            if r["kind"] == kind and (r["primary"] or not set(a.pcts) & set(C.PRIMARY_PCTS)):
                print(f"{r['task'] + '/' + r['model']:16s}{r['a']:14s}{r['b']:14s}{r['pct']:5.0%}{r['k']:4d}"
                      f"{f3(r['within_a'])} {f3(r['within_b'])} {f3(r['cross'])} {f3(r['random'])}  {f3(r['gap'])}"
                      f"  [{f3(r['gap_lo'])},{f3(r['gap_hi'])}]{r['extra_swapped']:9.1f}"
                      f"  {f3(r['cpr_a'])} {f3(r['cpr_b'])}  {r['result']}")
    print("\n=== Does an optimizer effect persist across learning rates? (all lr combinations of two arms) ===")
    arm_of = {C.setting_name(arm, lr): arm for arm, lr in C.settings()}
    groups = {}
    for r in rows:
        if r["kind"] != "lr" and r["primary"]:
            groups.setdefault((r["task"], r["model"], arm_of[r["a"]], arm_of[r["b"]], r["pct"]), []).append(r)
    for (t, m, x, y, pct), rs in groups.items():
        gaps = sorted(r["gap"] for r in rs)
        print(f"{t + '/' + m:16s}{x + ' - ' + y:16s}{pct:5.0%}  changed in {sum(r['result'] == 'changed' for r in rs)} of "
              f"{len(rs)} lr combinations; gap {f3(gaps[0])} to {f3(gaps[-1])}")
    write_csv(rows, f"compare{model_tag(a.models)}{suffix(a.exclude_input, a.only)}{'_nofail' if a.drop_failed else ''}.csv")


def run_rerun(a):
    for (seed, tag), models in C.RERUNS.items():
        for task, model in C.CELLS:
            if model not in models:
                continue
            d1, d2 = C.node_dir(C.PILOT_ARM, C.base_lr(C.PILOT_ARM), seed), C.rerun_dir(seed, tag)
            p1, p2 = (d / f"{task}_{model}_importances.json" for d in (d1, d2))
            if not (p1.exists() and p2.exists()):
                print(f"{task}/{model} s{seed} {tag}: missing {p1 if not p1.exists() else p2}")
                continue
            s1, s2 = load_node_scores(p1), load_node_scores(p2)
            js = "  ".join(f"{p:.0%}:{jaccard(top_set(s1, p), top_set(s2, p)):.2f}" for p in a.pcts)
            print(f"{task}/{model} s{seed} {tag}: max|score diff| = {max(abs(s1[k] - s2[k]) for k in s1):.3g}  Jaccard {js}")
    print("A rerun that is not exact sets a ceiling on every overlap. rerun_adam8_cu126 compares the two torch "
          "builds; seed 10000 compares this pipeline with the launcher that made Yulu's runs.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["compare", "rerun"])
    ap.add_argument("--arms", nargs="+", default=list(C.ARMS), choices=list(C.ARMS))
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=[m for _, m in ALL_CELLS],
                    help="compare: the cells to read. qwen2.5-7b is the biglr runs (500 steps, CPR from "
                         "BIG_EVAL_EXAMPLES prompts); its files end in _qwen2.5-7b")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(C.SEEDS))
    ap.add_argument("--pcts", nargs="+", type=float, default=list(C.COMPARE_PCTS))
    ap.add_argument("--exclude-input", action="store_true",
                    help="drop the input node from the compared circuits, after selection")
    ap.add_argument("--only", default="all", choices=["all", "heads", "mlps"],
                    help="rank only heads (or MLPs); circuit sizes are then fractions of that set")
    ap.add_argument("--drop-failed", action="store_true",
                    help="leave out failed runs (input node outside the largest compared circuit)")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--ci", type=float, default=0.90)
    ap.add_argument("--boot-seed", type=int, default=0)
    a = ap.parse_args()
    {"compare": run_compare, "rerun": run_rerun}[a.mode](a)


if __name__ == "__main__":
    main()
