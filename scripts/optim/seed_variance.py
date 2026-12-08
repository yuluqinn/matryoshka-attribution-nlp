"""How much does the training seed change which components MAttr selects? CPU only.

    python scripts/optim/seed_variance.py                      # the pilot on IOI / GPT-2, PILOT_SEEDS
    python scripts/optim/seed_variance.py --model qwen2.5
    python scripts/optim/seed_variance.py --arm sgd --lr 3 --seeds $(seq 42 51) $(seq 10000 10009)
    python scripts/optim/seed_variance.py --model qwen2.5-7b --seeds $(seq 42 51) $(seq 10000 10009) --steps 5000

One setting, one cell, many seeds. Circuits include the input node, as MIB evaluates them;
--exclude-input drops it and writes to files ending in _noinput. A seed changes the order of training examples
and the k drawn at each step; the scores always start at zero. Prints the following, and writes
them as CSVs to analysis/:

  1. determinism   the same seed run twice (the rerun copies): the GPU-nondeterminism floor
  2. performance   CPR, Compactness and faithfulness at small sizes: mean, sd and range over seeds
  3. overlap       pairwise Jaccard between seeds at each size, its bootstrap CI over seeds, the
                   random-circuit baseline, and the Spearman rho of the full ranking. Sizes are
                   fractions of the nodes (--pcts) and, to compare models, node counts (--ks)
  4. seeds needed  how much the mean overlap moves when only 5 of the seeds are used
  5. frequency     for each component: how many seeds' circuits contain it, its mean rank and the
                   rank's sd, and (IOI / GPT-2 only) its role in the published IOI circuit
  6. trajectory    overlap across seeds, and with each run's final circuit, at every snapshot:
                   is 500 steps enough?

It also logs all of this to wandb (--no-wandb to skip): one run per (setting, cell), named
seedvar-<setting>-<task>_<model>, in group <task>/<model> next to the training runs, with
job_type seed-variance. The run holds the numbers above as summary values, the three CSVs and
this cell's rows of circuits.csv as tables, and charts of overlap by size, selection frequency
and the trajectory. Its id is fixed, so running the analysis again updates the same run.
Project and entity come from --wandb-project / --wandb-entity, else $WANDB_PROJECT /
$WANDB_ENTITY (local.env).
"""
import argparse
import csv
import itertools
import logging
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import configs as C  # noqa: E402
from matryoshka_attribution import wandb_util  # noqa: E402
from overlap import (_items, _jmat, _mean_within, _seeds, expected_random_jaccard, f3,  # noqa: E402
                     jaccard, load_node_scores, mean_within, node_runs, spearman_mean,
                     suffix, top_set, write_csv)

# The published IOI circuit in GPT-2 small (Wang et al., 2022), copied from CLASSES in
# scripts/mib/make_ioi_head_table.py. Used only to annotate the frequency table.
IOI_ROLES = {}
for role, heads in [
    ("previous token", ["a2.h2", "a4.h11"]),
    ("duplicate token", ["a0.h1", "a3.h0", "a0.h10"]),
    ("induction", ["a5.h5", "a6.h9", "a5.h8", "a5.h9"]),
    ("S-inhibition", ["a7.h3", "a7.h9", "a8.h6", "a8.h10"]),
    ("name mover", ["a9.h9", "a9.h6", "a10.h0"]),
    ("negative name mover", ["a10.h7", "a11.h10"]),
    ("backup name mover", ["a9.h0", "a9.h7", "a10.h1", "a10.h2", "a10.h6", "a10.h10", "a11.h2", "a11.h9"]),
]:
    for h in heads:
        IOI_ROLES[h] = role


def selection_frequency(sets):
    """{component: number of runs whose circuit contains it}."""
    freq = {}
    for s in (sets.values() if isinstance(sets, dict) else sets):
        for x in s:
            freq[x] = freq.get(x, 0) + 1
    return freq


def ranks(scores, exclude_input=False):
    """{component: rank}, 1 = highest score; ties broken by name, as in overlap.top_set."""
    names = [n for n in scores if not (exclude_input and n == "input")]
    return {n: i + 1 for i, n in enumerate(sorted(names, key=lambda n: (-scores[n], n)))}


def subset_spread(sets, size, max_draws=2000, seed=0):
    """Mean pairwise Jaccard computed from only `size` of the runs, over every subset (or
    max_draws random ones): (sd, 5th percentile, 95th percentile). How much a 5-seed study
    could move."""
    xs = _items(sets)
    J, sd, n = _jmat(xs, xs), _seeds(xs), len(xs)
    if size >= n:
        m = _mean_within(J, sd, np.arange(n))
        return 0.0, m, m
    if math.comb(n, size) <= max_draws:
        draws = [np.array(c) for c in itertools.combinations(range(n), size)]
    else:
        rng = np.random.default_rng(seed)
        draws = [rng.choice(n, size, replace=False) for _ in range(max_draws)]
    vals = np.array([_mean_within(J, sd, d) for d in draws])
    return float(vals.std(ddof=1)), float(np.percentile(vals, 5)), float(np.percentile(vals, 95))


def bootstrap_within(sets, n_boot, ci, seed=0):
    """Bootstrap CI of the mean pairwise Jaccard, resampling seeds (pairs of one seed with
    itself are skipped)."""
    xs = _items(sets)
    J, sd, n = _jmat(xs, xs), _seeds(xs), len(xs)
    rng = np.random.default_rng(seed)
    reps = np.array([_mean_within(J, sd, rng.integers(0, n, n)) for _ in range(n_boot)])
    reps = reps[np.isfinite(reps)]
    return tuple(float(x) for x in np.percentile(reps, [50 * (1 - ci), 50 * (1 + ci)]))


def mean_sd(xs):
    """(mean, sd) of the finite values, or None if there are none."""
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    if not xs:
        return None
    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0), min(xs), max(xs)


def ms(xs):
    m = mean_sd(xs)
    return "--" if m is None else f"{m[0]:.3f} +- {m[1]:.3f}  [{m[2]:.3f}, {m[3]:.3f}]"


# --- wandb -------------------------------------------------------------------------------------

def _num(x):
    """A circuits.csv cell as int / float / str / None, so wandb columns sort as numbers."""
    if x is None or x == "":
        return None
    for cast in (int, float):
        try:
            return cast(x)
        except ValueError:
            pass
    return x


def circuit_rows(setting, task, model, seeds):
    """This analysis' runs in circuits.csv (record_run.py): one row per seed, plus the rerun."""
    table = C.RESULTS / "circuits.csv"
    if not table.exists():
        return []
    want = {f"node/{setting}/s{s}" for s in seeds}
    if setting == C.setting_name(C.PILOT_ARM, C.base_lr(C.PILOT_ARM)):
        want |= {str(C.rerun_dir(s, tag).relative_to(C.RESULTS)) for s, tag in C.RERUNS}
    with open(table, newline="") as f:
        return [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(f)
                if r["run"] in want and r["task"] == task and r["model"] == model]


def _commit():
    if os.environ.get("MATTR_COMMIT"):
        return os.environ["MATTR_COMMIT"]
    r = subprocess.run(["git", "-C", str(C.ROOT), "rev-parse", "--short", "HEAD"],
                       capture_output=True, text=True)
    return r.stdout.strip() or None


def log_wandb(a, setting, task, model, n_scored, summary, rows, frows, trows, freq_pct):
    """One wandb run for this analysis (module docstring). Never fatal."""
    name = f"seedvar-{setting}-{task}_{model}{suffix(a.exclude_input)}"
    cfg = {"setting": setting, "task": task, "model": model, "n_scored": n_scored,
           "input_included": not a.exclude_input,
           "seeds": " ".join(map(str, a.seeds)), "pcts": " ".join(f"{p:g}" for p in a.pcts),
           "subset": a.subset, "n_boot": a.n_boot, "ci": a.ci, "traj_pct": a.traj_pct,
           "commit": _commit()}
    kw = dict(project=a.wandb_project or os.environ.get("WANDB_PROJECT") or None,
              entity=a.wandb_entity or os.environ.get("WANDB_ENTITY") or None,
              enabled=a.wandb, group=f"{task}/{model}", job_type="seed-variance", tags=["analysis"])
    run = wandb_util.init("mib", name, cfg, id=name, resume="allow", **kw)
    if run is None and a.wandb:            # e.g. a deleted run's id cannot be reused
        run = wandb_util.init("mib", name, cfg, **kw)
    if run is None:
        return
    try:
        import wandb

        def table(rs):
            cols = list(dict.fromkeys(k for r in rs for k in r))
            return wandb.Table(columns=cols, data=[[r.get(c) for c in cols] for r in rs],
                               allow_mixed_types=True)

        run.summary.update(summary)
        ci = f"{int(a.ci * 100)}% CI"
        payload = {}
        if rows:
            payload["overlap/table"] = table(rows)
            payload["overlap/jaccard_by_size"] = wandb.plot.line_series(
                xs=[r["pct"] for r in rows],
                ys=[[r["mean"] for r in rows], [r["ci_lo"] for r in rows],
                    [r["ci_hi"] for r in rows], [r["random"] for r in rows]],
                keys=["mean over seed pairs", f"{ci} low", f"{ci} high", "random circuits"],
                title=f"Jaccard across seeds by circuit size, {task}/{model}",
                xname="circuit size (fraction of nodes)")
        if frows:
            payload["frequency/table"] = table(frows)
            col = f"freq_{freq_pct:g}" if freq_pct is not None else None
            shown = [r for r in frows if col and r.get(col)]
            if shown:
                payload["frequency/selected_at_size"] = wandb.plot.bar(
                    table([{"component": r["component"], "seeds": r[col]} for r in shown]),
                    "component", "seeds",
                    title=f"Seeds (of {summary.get('seeds_found')}) whose top {freq_pct:.0%} "
                          f"circuit contains each component")
        if trows:
            payload["trajectory/table"] = table(trows)
            payload["trajectory/overlap_by_step"] = wandb.plot.line_series(
                xs=[r["step"] for r in trows],
                ys=[[r["across_seeds"] for r in trows], [r["to_final"] for r in trows]],
                keys=["across seeds", "to the run's final circuit"],
                title=f"Top {a.traj_pct:.0%} circuit during training, {task}/{model}",
                xname="training step")
        circ = circuit_rows(setting, task, model, a.seeds)
        if circ:
            payload["circuits"] = table(circ)
        run.log(payload)
        print(f"wandb: logged {name} ({len(circ)} circuits.csv rows) to {run.url}")
    except Exception as exc:                       # noqa: BLE001 -- logging must never be fatal
        logging.getLogger(__name__).warning("wandb logging failed (%s: %s)", type(exc).__name__, exc)
    finally:
        run.finish()


def overlap_row(sets, a, n_scored):
    """The overlap statistics of one circuit size: {seed: circuit} -> table row."""
    n = len(next(iter(sets.values())))
    pair = [jaccard(x, y) for x, y in itertools.combinations(sets.values(), 2)]
    lo, hi = bootstrap_within(sets, a.n_boot, a.ci)
    sub_sd, sub_lo, sub_hi = subset_spread(sets, a.subset)
    return {"n": n, "seeds": len(sets), "mean": mean_within(sets),
            "sd_pairs": statistics.stdev(pair) if len(pair) > 1 else 0.0, "min_pair": min(pair),
            "ci_lo": lo, "ci_hi": hi, "random": expected_random_jaccard(n_scored - a.exclude_input, n),
            "subset": a.subset, "subset_sd": sub_sd, "subset_p5": sub_lo, "subset_p95": sub_hi}


def overlap_line(r):
    return (f"n={r['n']:<3d} J={f3(r['mean'])}  [{f3(r['ci_lo'])},{f3(r['ci_hi'])}]  pair sd {f3(r['sd_pairs'])}"
            f"  worst pair {f3(r['min_pair'])}  random {f3(r['random'])}   |  {f3(r['subset_sd'])} "
            f"[{f3(r['subset_p5'])},{f3(r['subset_p95'])}]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", default=C.PILOT_ARM, choices=list(C.ARMS))
    ap.add_argument("--lr", type=float, default=None, help="default: the arm's base lr")
    ap.add_argument("--steps", type=int, default=C.STEPS)
    ap.add_argument("--task", default=C.CELLS[0][0])
    ap.add_argument("--model", default=C.CELLS[0][1])
    ap.add_argument("--seeds", nargs="+", type=int, default=C.PILOT_SEEDS)
    ap.add_argument("--pcts", nargs="+", type=float, default=list(C.COMPARE_PCTS))
    ap.add_argument("--ks", nargs="+", type=int, default=list(C.COMPARE_KS),
                    help="also compare circuits of these absolute sizes (models differ in N)")
    ap.add_argument("--exclude-input", action="store_true",
                    help="drop the input node from the compared circuits, after selection; output files "
                         "end in _noinput")
    ap.add_argument("--subset", type=int, default=5, help="seeds-needed check: subset size")
    ap.add_argument("--traj-pct", type=float, default=0.1, help="circuit size for the trajectory")
    ap.add_argument("--freq-pct", type=float, default=0.1,
                    help="frequency table rows: components in any seed's circuit at this size")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--ci", type=float, default=0.90)
    wandb_util.add_args(ap)   # --no-wandb / --wandb-project / --wandb-entity; ON by default
    a = ap.parse_args()
    lr = C.base_lr(a.arm) if a.lr is None else a.lr
    task, model = a.task, a.model
    setting, noinput = C.setting_name(a.arm, lr, a.steps), a.exclude_input
    tag, sfx = f"{setting}_{task}_{model}", suffix(noinput)
    run_dir = lambda s: C.node_dir(a.arm, lr, s, a.steps)   # noqa: E731

    runs = node_runs(run_dir, task, model, seeds=a.seeds)
    print(f"=== Seed variance: {setting} on {task}/{model}: {len(runs)} of {len(a.seeds)} seeds found under "
          f"{C.RESULTS / 'node'}; input node {'dropped' if noinput else 'included'} ===")
    if len(runs) < 2:
        print("need at least two finished runs")
        return
    scores = {s: sc for s, sc, _ in runs}
    perf = {s: pf for s, _, pf in runs if pf}
    n_scored = len(next(iter(scores.values())))
    summary = {"seeds_found": len(runs), "n_scored": n_scored}   # wandb run summary

    # 1. determinism
    print("\n1. Determinism (same seed, run twice)")
    is_pilot = (a.arm, lr, a.steps) == (C.PILOT_ARM, C.base_lr(C.PILOT_ARM), C.STEPS)
    reruns = {(s, tag): C.rerun_dir(s, tag) / f"{task}_{model}_importances.json"
              for s, tag in C.RERUNS if is_pilot and s in scores}
    reruns = {k: p for k, p in reruns.items() if p.exists()}
    for (s, rtag), p in reruns.items():
        s1, s2 = scores[s], load_node_scores(p)
        diff = max(abs(s1[k] - s2[k]) for k in s1)
        jd = {q: jaccard(top_set(s1, q, noinput), top_set(s2, q, noinput)) for q in a.pcts if top_set(s1, q, noinput)}
        print(f"   s{s} {rtag}: max |score difference| = {diff:.3g};  Jaccard "
              + "  ".join(f"{q:.0%}:{f3(j)}" for q, j in jd.items()))
        key = "determinism" if (s, rtag) == (42, "rerun_adam8") else f"determinism_s{s}_{rtag}"
        summary[f"{key}/max_score_diff"] = diff
        summary.update({f"{key}/jaccard@{q:g}": j for q, j in jd.items()})
    print("   1.000 everywhere means reruns are exact. Anything lower is a ceiling on every overlap below."
          if reruns else "   no rerun copy of these runs")

    # 2. performance
    print(f"\n2. Performance on validation over {len(perf)} seeds: mean +- sd [min, max]")
    perf_vals = {"cpr": [p["cpr"] for p in perf.values()],
                 "compactness": [p["compactness"] for p in perf.values()]}
    for key, label in (("cpr", "CPR"), ("compactness", "Compactness")):
        print(f"   {label:14s}{ms(perf_vals[key])}")
    for q in (0.01, 0.02, 0.05, 0.1, 0.2):
        perf_vals[f"faith@{q:g}"] = [p["faith"][q] for p in perf.values()]
        print(f"   {'faith@' + format(q, '.0%'):14s}{ms(perf_vals[f'faith@{q:g}'])}")
    for key, xs in perf_vals.items():
        m = mean_sd(xs)
        if m:
            summary[f"perf/{key}_mean"], summary[f"perf/{key}_sd"] = m[0], m[1]

    # 3 + 4. overlap across seeds and the seeds-needed check
    print(f"\n3. Overlap across seeds ({int(a.ci * 100)}% CI over seeds)    "
          f"4. Mean overlap from {a.subset} of them: sd [5%, 95%]")
    rho = spearman_mean(list(scores.items()), None, False)
    rows = []
    for p in a.pcts:
        sets = {s: top_set(sc, p, noinput) for s, sc in scores.items()}
        if not all(sets.values()):
            print(f"   {p:5.0%}  an empty circuit in some seed; skipped")
            continue
        row = {"pct": p, **overlap_row(sets, a, n_scored), "spearman": rho}
        rows.append(row)
        print(f"   {p:5.0%}  {overlap_line(row)}")
    print(f"   Spearman rho of the full ranking, mean over pairs: {f3(rho)}")
    write_csv(rows, f"seedvar_{tag}_overlap{sfx}.csv")
    krows = []
    for k in a.ks:
        if k <= n_scored:
            row = {"k": k, **overlap_row({s: top_set(sc, exclude_input=noinput, k=k) for s, sc in scores.items()},
                                         a, n_scored)}
            krows.append(row)
            print(f"   k={k:<3d}  {overlap_line(row)}")
    write_csv(krows, f"seedvar_{tag}_overlap_k{sfx}.csv")
    summary["overlap/spearman"] = rho
    for r in rows:
        for k in ("n", "mean", "ci_lo", "ci_hi", "min_pair", "random", "subset_sd"):
            summary[f"overlap/{k}@{r['pct']:g}"] = r[k]

    # 5. frequency
    roles = IOI_ROLES if (task, model) == ("ioi", "gpt2") else {}
    sets_by_p = {p: {s: top_set(sc, p, noinput) for s, sc in scores.items()} for p in a.pcts}
    show_pcts = [p for p in a.pcts if all(sets_by_p[p].values())]
    sets_by_p = {p: sets_by_p[p] for p in show_pcts}
    freq_by_p = {p: selection_frequency(sets_by_p[p]) for p in show_pcts}
    rk = {s: ranks(sc, noinput) for s, sc in scores.items()}
    comps = sorted({c for sc in scores.values() for c in sc if not (noinput and c == "input")},
                   key=lambda c: (statistics.mean(rk[s][c] for s in rk), c))
    frows = []
    for c in comps:
        r = [rk[s][c] for s in rk]
        frows.append({"component": c, "role": roles.get(c, ""), "mean_rank": statistics.mean(r),
                      "rank_sd": statistics.stdev(r) if len(r) > 1 else 0.0, "best_rank": min(r),
                      "worst_rank": max(r), **{f"freq_{p:g}": freq_by_p[p].get(c, 0) for p in show_pcts}})
    write_csv(frows, f"seedvar_{tag}_freq{sfx}.csv")
    S = len(scores)
    fp = a.freq_pct if a.freq_pct in freq_by_p else (show_pcts[-1] if show_pcts else None)
    print(f"\n5. Selection frequency (out of {S} seeds; rows: in any seed's top {fp:.0%} circuit)")
    print(f"   {'component':11s}{'mean rank':>10s}{'sd':>6s}{'range':>9s}"
          + "".join(f"{'@' + format(p, '.0%'):>7s}" for p in show_pcts) + ("  IOI role" if roles else ""))
    for r in frows:
        if fp is None or freq_by_p[fp].get(r["component"], 0) == 0:
            continue
        print(f"   {r['component']:11s}{r['mean_rank']:10.1f}{r['rank_sd']:6.1f}"
              f"{str(r['best_rank']) + '-' + str(r['worst_rank']):>9s}"
              + "".join(f"{r[f'freq_{p:g}']:>7d}" for p in show_pcts) + (f"  {r['role']}" if roles else ""))
    for p in show_pcts:
        core = sorted(c for c, k in freq_by_p[p].items() if k == S)
        some = sorted(c for c, k in freq_by_p[p].items() if k < S)
        line = f"   {p:.0%} (n={len(next(iter(sets_by_p[p].values())))}): {len(core)} in every seed, {len(some)} in some"
        if roles:
            line += f"; published IOI heads among the every-seed ones: {sum(c in roles for c in core)}"
        print(line)

    # 6. trajectory
    print(f"\n6. Trajectory at {a.traj_pct:.0%}")
    import torch
    snaps = {}
    for s in scores:
        p = run_dir(s) / f"{task}_{model}_snapshots.pt"
        if p.exists():
            snaps[s] = torch.load(p, map_location="cpu", weights_only=False)
    trows = []
    if len(snaps) < 2:
        print("   fewer than two runs have snapshots (eval_mib.py --snapshot-every)")
    else:
        trows = trajectory(snaps, a.traj_pct, noinput)
        print(f"   {len(snaps)} of {len(scores)} runs have snapshots")
        print(f"   {'step':>6s}{'across seeds':>14s}{'to final':>10s}")
    for r in trows:
        print(f"   {r['step']:6d}{f3(r['across_seeds']):>14s}{f3(r['to_final']):>10s}")
    if len(trows) >= 3 and trows[-1]["across_seeds"] - trows[-3]["across_seeds"] > 0.05:
        print("   Across-seed overlap is still rising at the end: part of the seed variance may be "
              "under-training. Consider more --steps.")
    if trows:
        write_csv(trows, f"seedvar_{tag}_traj{sfx}.csv")

    log_wandb(a, setting, task, model, n_scored, summary, rows, frows, trows, fp)


def trajectory(snaps, pct, exclude_input=False):
    """Per snapshot step: mean Jaccard across seeds, and of each run with its own final circuit."""
    steps = sorted(set.intersection(*(set(v["step"]) for v in snaps.values())))
    final = {s: top_set(dict(zip(v["names"], v["scores"][-1].tolist())), pct, exclude_input)
             for s, v in snaps.items()}
    trows = []
    for st in steps:
        cur = {s: top_set(dict(zip(v["names"], v["scores"][v["step"].index(st)].tolist())), pct, exclude_input)
               for s, v in snaps.items()}
        trows.append({"step": st, "across_seeds": mean_within(cur),
                      "to_final": statistics.mean(jaccard(cur[s], final[s]) for s in cur)})
    return trows


if __name__ == "__main__":
    main()
