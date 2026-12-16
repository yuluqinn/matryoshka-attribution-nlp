"""Figures, tables and numbers of the final report, from the tables committed under reports/optim/
(lr/ for GPT-2 small and Qwen2.5-0.5B, big/ and biglr/ for Qwen2.5-7B). CPU only, no GPU runs needed.

    uv run python scripts/optim/make_report_figures.py [--out DIR]

Writes DIR/figures/*.pdf (Figures 1-3), DIR/tables/*.tex (the complete tabulars of Tables 1-3) and
DIR/numbers.txt (every number the report cites). DIR defaults to results/optim/analysis/report/.
All comparisons keep every run, collapsed ones included; collapsed runs are only marked in the
input-node figure.
"""
import argparse
import csv
import itertools
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "reports" / "optim"
_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--out", type=Path, default=ROOT / "results" / "optim" / "analysis" / "report")
HERE = _ap.parse_args().out
FIG, TAB = HERE / "figures", HERE / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

# ACL: column 7.7 cm, text 16 cm. Figure text at 8 pt next to 10 pt captions.
COL_IN, TEXT_IN = 3.03, 6.30
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dcdbd6"
# Navy / rose / gold, the poster's optimizer colors (validated: CVD dE >= 9.8, normal >= 21.9). Gold is
# below 3:1 on white, so every figure names the optimizers in text next to the marks.
SGD_C, ADAM_C, MUON_C = "#1f5aa6", "#e8609a", "#d89a1c"
SGD_T, ADAM_T, MUON_T = "#1f5aa6", "#c93a7a", "#a87410"
P10_C, P20_C = "#26364a", "#7fb2dc"
MODEL_C = ["#9cc3e6", "#4f86c0", "#1b3557"]          # models, light to dark by size (ordinal)
plt.rcParams.update({
    "font.family": "Liberation Serif", "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold",
    "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "legend.frameon": False,
    "legend.handletextpad": 0.4, "legend.borderaxespad": 0.2, "legend.labelspacing": 0.3,
    "pdf.fonttype": 42, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})

MODELS = [("gpt2", "GPT-2 small", 157), ("qwen2.5", "Qwen2.5-0.5B", 361), ("qwen2.5-7b", "Qwen2.5-7B", 813)]
ORDER = ["sgd_lr1", "sgd_lr3", "sgd_lr10", "adam8_lr0.01", "adam8_lr0.05", "adam8_lr0.2", "adam2_lr0.05",
         "muon_lr0.3", "muon_lr1", "muon_lr3"]
ARM_OF = {s: s.split("_lr")[0] for s in ORDER}
LR_OF = {s: s.split("_lr")[1] for s in ORDER}
LRTICK = ["1", "3", "10", ".01", ".05", ".2", ".05", ".3", "1", "3"]
COLOR = {"sgd": SGD_C, "adam8": ADAM_C, "adam2": ADAM_C, "muon": MUON_C}
TCOLOR = {"sgd": SGD_T, "adam8": ADAM_T, "adam2": ADAM_T, "muon": MUON_T}
TEXNAME = {"sgd_lr1": "SGD & 1", "sgd_lr3": "& 3$^\\dagger$", "sgd_lr10": "& 10",
           "adam8_lr0.01": "Adam & 0.01", "adam8_lr0.05": "& 0.05$^\\dagger$", "adam8_lr0.2": "& 0.2",
           "adam2_lr0.05": "Adam, $\\epsilon{=}10^{-2}$ & 0.05$^\\dagger$",
           "muon_lr0.3": "Muon & 0.3", "muon_lr1": "& 1$^\\dagger$", "muon_lr3": "& 3"}
BASE = {"sgd": "sgd_lr3", "adam8": "adam8_lr0.05", "adam2": "adam2_lr0.05", "muon": "muon_lr1"}
OPT_PAIRS = [("SGD vs Adam", "sgd_lr3", "adam8_lr0.05"),
             ("SGD vs Adam $\\epsilon$=1e-2", "sgd_lr3", "adam2_lr0.05"),
             ("Muon vs Adam", "muon_lr1", "adam8_lr0.05"),
             ("Muon vs Adam $\\epsilon$=1e-2", "muon_lr1", "adam2_lr0.05"),
             ("SGD vs Muon", "sgd_lr3", "muon_lr1"),
             ("Adam $\\epsilon$=1e-8 vs 1e-2", "adam8_lr0.05", "adam2_lr0.05")]
log = open(HERE / "numbers.txt", "w")


def say(*a):
    print(*a)
    print(*a, file=log)


def write_tabular(name, spec, header, rows):
    """Write a whole tabular, rules included. Recent LaTeX kernels (2020+, e.g. Overleaf) break when
    \\input sits inside a tabular and is followed by \\bottomrule, so the .tex input sits outside it."""
    body = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", *header, "\\midrule", *rows,
            "\\bottomrule", "\\end{tabular}"]
    (TAB / name).write_text("\n".join(body) + "\n")


def read(p):
    return list(csv.DictReader(open(p)))


def swapped(J, k):
    """Components two k-node circuits with Jaccard J do not share."""
    return k * (1 - J) / (1 + J)


def is_failed(v):
    return v in ("1", "True", "true")


perf = read(REPO / "lr/perf.csv") + read(REPO / "biglr/perf.csv")
cmp_ = read(REPO / "lr/compare.csv") + read(REPO / "biglr/compare.csv")       # all runs kept
circ = [r for r in read(REPO / "lr/circuits.csv") + read(REPO / "biglr/circuits.csv") if r["run"].startswith("node/")]
P = defaultdict(list)
for r in perf:
    P[(r["model"], r["setting"])].append(r)


def row(m, a, b, pct):
    for r in cmp_:
        if r["model"] == m and {r["a"], r["b"]} == {a, b} and abs(float(r["pct"]) - pct) < 1e-9:
            return r
    raise KeyError((m, a, b, pct))


def in_components(r):
    """The gap and its CI as extra components that differ (overlap.py's extra_swapped)."""
    W = (float(r["within_a"]) + float(r["within_b"])) / 2
    k = int(r["k"])
    f = lambda g: swapped(W - g, k) - swapped(W, k)   # noqa: E731  monotone in the gap
    return f(float(r["gap"])), f(float(r["gap_lo"])), f(float(r["gap_hi"])), k


WITHIN = {}
for r in cmp_:
    for side in ("a", "b"):
        WITHIN[(r["model"], r[side], float(r["pct"]))] = float(r[f"within_{side}"])

# ------------------------------------------------------------------------------- design ----------------
say("== design")
for m, name, N in MODELS:
    n = [len(P[(m, s)]) for s in ORDER]
    say(f"  {name}: N={N}, runs={sum(n)}, seeds per setting={sorted(set(n))}, "
        f"k at 10%={int(0.1 * N)}, at 20%={int(0.2 * N)}")
say(f"  total runs in comparisons: {len(perf)} (+20 Qwen2.5-7B runs at 5000 steps)")

# ------------------------------------------------------------------- Table 1: CPR ----------------------
say("== Table 1: CPR mean ± sd (validation; 7B on the first 1000 prompts)")
lines = []
for s in ORDER:
    cells = []
    for m, _, _ in MODELS:
        c = [float(r["cpr"]) for r in P[(m, s)]]
        sd = f"{st.stdev(c):.3f}".lstrip("0")              # 0.005 -> .005
        cells.append(f"${st.mean(c):.3f}_{{\\pm {sd}}}$")
        say(f"  {m:11s} {s:13s} {st.mean(c):.3f} ± {st.stdev(c):.3f}  min {min(c):.3f}")
    lines.append(f"{TEXNAME[s]} & " + " & ".join(cells) + " \\\\")
    if s in ("sgd_lr10", "adam2_lr0.05"):
        lines.append("\\midrule")
write_tabular("cpr.tex", "llccc", ["Optimizer & lr & GPT-2 & Qwen-0.5B & Qwen-7B \\\\"], lines)
for m, _, _ in MODELS:
    ok = [s for s in ORDER if s not in ("adam8_lr0.01", "muon_lr3", "sgd_lr10")]
    b = [st.mean(float(r["cpr"]) for r in P[(m, BASE[a])]) for a in BASE]
    say(f"  {m}: base settings CPR range {min(b):.3f}-{max(b):.3f} (spread {max(b) - min(b):.3f})")

# ----------------------------------------------------------- Figure 1: seed overlap vs size -------------
say("== Figure 1: Jaccard between two seeds' top-p circuits (Adam lr 0.05, 20 seeds)")
OV = {"gpt2": REPO / "lr/seedvar_adam8_lr0.05_ioi_gpt2_overlap.csv",
      "qwen2.5": REPO / "lr/seedvar_adam8_lr0.05_ioi_qwen2.5_overlap.csv",
      "qwen2.5-7b": REPO / "big/seedvar_adam8_lr0.05_ioi_qwen2.5-7b_overlap.csv"}
PCTS = [0.02, 0.05, 0.1, 0.2]
fig, ax = plt.subplots(figsize=(COL_IN, 1.65), layout="constrained")
rnd = None
for (m, name, N), c in zip(MODELS, MODEL_C):
    R = {float(r["pct"]): r for r in read(OV[m])}
    y = [float(R[p]["mean"]) for p in PCTS]
    lo = [float(R[p]["ci_lo"]) for p in PCTS]
    hi = [float(R[p]["ci_hi"]) for p in PCTS]
    x = np.arange(len(PCTS))
    ax.fill_between(x, lo, hi, color=c, alpha=0.25, linewidth=0)
    ax.plot(x, y, color=c, lw=1.6, marker="o", ms=4, mec="white", mew=0.6)
    ax.text(x[-1] + 0.08, {"gpt2": 0.97, "qwen2.5": 0.87, "qwen2.5-7b": 0.77}[m], name, va="center", ha="left",
            fontsize=7.5, color=INK)   # label heights spaced apart; lines end at 0.94, 0.88, 0.81
    rnd = [float(R[p]["random"]) for p in PCTS]
    for p in PCTS:
        k = int(R[p]["n"])
        say(f"  {m:11s} {p:4.0%} k={k:3d} J={float(R[p]['mean']):.3f} [{float(R[p]['ci_lo']):.3f}, {float(R[p]['ci_hi']):.3f}]"
            f"  min pair {float(R[p]['min_pair']):.3f}  differ {swapped(float(R[p]['mean']), k):.1f} of {k}"
            f" ({100 * swapped(float(R[p]['mean']), k) / k:.0f}%)  random {float(R[p]['random']):.3f}")
ax.plot(np.arange(len(PCTS)), rnd, color=INK2, lw=1, ls=(0, (3, 2)))
ax.text(len(PCTS) - 1 + 0.08, rnd[-1], "random", va="center", ha="left", fontsize=7.5, color=INK2)
ax.set_xticks(np.arange(len(PCTS)))
ax.set_xticklabels([f"{p:.0%}" for p in PCTS])
ax.set_xlim(-0.15, len(PCTS) - 1 + 0.95)
ax.set_ylim(0, 1)
ax.set_xlabel("circuit size (share of components)")
ax.set_ylabel("Jaccard between two seeds")
ax.grid(axis="x", visible=False)
fig.savefig(FIG / "seed_overlap.pdf")
plt.close(fig)

say("== seed noise of the base and collapse-free settings, in components (within-setting Jaccard)")
for m, _, N in MODELS:
    for s in ("sgd_lr1", "sgd_lr3", "adam8_lr0.05", "adam2_lr0.05", "muon_lr0.3", "muon_lr1"):
        parts = []
        for p in (0.1, 0.2):
            k = int(p * N)
            J = WITHIN[(m, s, p)]
            parts.append(f"{p:.0%}: J {J:.3f} = {swapped(J, k):.1f} of {k} ({100 * swapped(J, k) / k:.0f}%)")
        say(f"  {m:11s} {s:13s} " + "  ".join(parts))

# ------------------------------------------------------ Figure 2: optimizer pairs, base lrs --------------
say("== Figure 2: optimizer pairs at the base lrs, extra components [90% CI] (all runs)")
fig, axes = plt.subplots(1, 3, figsize=(TEXT_IN, 1.6), layout="constrained", sharey=True, sharex=True)
for ax, (m, name, N) in zip(axes, MODELS):
    for i, (pname, a, b) in enumerate(OPT_PAIRS):
        for pct, mk, col, dy in ((0.1, "o", P10_C, -0.16), (0.2, "s", P20_C, 0.16)):
            r = row(m, a, b, pct)
            e, lo, hi, k = in_components(r)
            ch = r["result"] == "changed"
            ax.plot([100 * lo / k, 100 * hi / k], [i + dy] * 2, color=col, lw=1.4, solid_capstyle="round", zorder=2)
            ax.scatter([100 * e / k], [i + dy], marker=mk, s=16, zorder=3, color=col,
                       facecolors=col if ch else "white", linewidths=1)
            say(f"  {m:11s} {pname.replace('$', ''):28s} {pct:.0%} k={k:3d} {e:+.2f} [{lo:+.2f}, {hi:+.2f}] components"
                f" = {100 * e / k:+.1f}% of k  {r['result']}  (runs {r['runs_a']}/{r['runs_b']}, failed {r['failed_a']}/{r['failed_b']})")
    # seed noise of the recipe (Adam lr 0.05) at 10%, as a share of the circuit
    k = int(0.1 * N)
    sn = 100 * swapped(WITHIN[(m, "adam8_lr0.05", 0.1)], k) / k
    ax.axvline(sn, color=ADAM_T, lw=1, ls=(0, (3, 2)), zorder=1)
    ax.text(sn - 0.3, len(OPT_PAIRS) - 0.55, f"two seeds\nof Adam: {sn:.0f}%", ha="right", va="bottom",
            fontsize=7, color=ADAM_T, linespacing=1.0)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_title(f"{name} (N = {N})")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
axes[0].set_yticks(range(len(OPT_PAIRS)))
axes[0].set_yticklabels([p for p, _, _ in OPT_PAIRS])
axes[0].set_ylim(len(OPT_PAIRS) - 0.4, -0.6)
axes[0].set_xlim(-1.5, 12.5)
fig.supxlabel("extra components that differ beyond seed noise, % of circuit size (90% CI)", fontsize=8)
h = [plt.Line2D([], [], marker="o", color=P10_C, mfc=P10_C, ms=4, lw=1.4, label="10% circuit"),
     plt.Line2D([], [], marker="s", color=P20_C, mfc=P20_C, ms=4, lw=1.4, label="20% circuit"),
     plt.Line2D([], [], marker="o", color=INK2, mfc=INK2, ms=4, lw=0, label="CI above 0 (changed)"),
     plt.Line2D([], [], marker="o", color=INK2, mfc="white", ms=4, lw=0, label="CI includes 0")]
fig.legend(handles=h, loc="outside upper center", ncol=4, columnspacing=1.4)
fig.savefig(FIG / "optimizer_gap.pdf")
plt.close(fig)

say("== optimizer pairs at the collapse-free lrs (SGD 1, Muon 0.3), all runs")
for m, _, _ in MODELS:
    for a, b in (("sgd_lr1", "adam8_lr0.05"), ("muon_lr0.3", "adam8_lr0.05"), ("sgd_lr1", "muon_lr0.3"),
                 ("sgd_lr1", "adam2_lr0.05"), ("muon_lr0.3", "adam2_lr0.05")):
        for pct in (0.1, 0.2):
            r = row(m, a, b, pct)
            e, lo, hi, k = in_components(r)
            say(f"  {m:11s} {a:11s} vs {b:13s} {pct:.0%} {e:+.2f} [{lo:+.2f}, {hi:+.2f}]  {r['result']}")

say("== largest optimizer gap at base lrs per model, and as a share of seed noise")
for m, _, N in MODELS:
    for pct in (0.1, 0.2):
        k = int(pct * N)
        es = [(in_components(row(m, a, b, pct))[0], p) for p, a, b in OPT_PAIRS]
        e, p = max(es)
        sn = swapped(WITHIN[(m, "adam8_lr0.05", pct)], k)
        say(f"  {m:11s} {pct:.0%}: max {e:.2f} of {k} ({p.replace('$', '')}); Adam seed noise {sn:.1f} -> ratio {e / sn:.2f}")

say("== all pair kinds: changed / total at 10% and 20%")
for m, _, _ in MODELS:
    for kind in ("optimizer", "lr", "mixed"):
        for pct in (0.1, 0.2):
            rs = [r for r in cmp_ if r["model"] == m and r["kind"] == kind and abs(float(r["pct"]) - pct) < 1e-9]
            ch = sum(r["result"] == "changed" for r in rs)
            mx = max(float(r["extra_swapped"]) for r in rs)
            say(f"  {m:11s} {kind:9s} {pct:.0%}: changed {ch}/{len(rs)}, largest extra {mx:.2f}")

# ------------------------------------------------------- Table 2: within-setting overlap -----------------
say("== Table 2: Jaccard between two seeds of one setting, 10% circuit (all runs)")
lines = []
for s in ORDER:
    cells = [f"{WITHIN[(m, s, 0.1)]:.2f}" for m, _, _ in MODELS]
    lines.append(f"{TEXNAME[s]} & " + " & ".join(cells) + " \\\\")
    say(f"  {s:13s} " + "  ".join(f"{m}: {WITHIN[(m, s, 0.1)]:.3f} (20%: {WITHIN[(m, s, 0.2)]:.3f})" for m, _, _ in MODELS))
    if s in ("sgd_lr10", "adam2_lr0.05"):
        lines.append("\\midrule")
write_tabular("within.tex", "llccc", ["Optimizer & lr & GPT-2 & Qwen-0.5B & Qwen-7B \\\\"], lines)

say("== lr pairs within one optimizer: extra components (all runs), with CPR")
for m, _, _ in MODELS:
    rs = [r for r in cmp_ if r["model"] == m and r["kind"] == "lr" and r["pct"] in ("0.1", "0.2")]
    for r in sorted(rs, key=lambda r: (r["a"], r["b"], r["pct"])):
        e, lo, hi, k = in_components(r)
        say(f"  {m:11s} {r['a']:13s} vs {r['b']:13s} {float(r['pct']):.0%} {e:+.2f} [{lo:+.2f}, {hi:+.2f}] {r['result']:12s}"
            f" CPR {float(r['cpr_a']):.3f}/{float(r['cpr_b']):.3f}")

# --------------------------------------------------------------- Figure 3: input node -------------------
say("== Figure 3: input node rank per run; collapsed = input outside the 20% circuit")
fail = {(r["model"], r["setting"], r["seed"]): is_failed(r["failed"]) for r in perf}
inp = defaultdict(list)
for r in circ:
    key = (r["model"], r["config"], r["seed"])
    if key in fail and r["steps"] == "500":
        inp[(r["model"], r["config"])].append((r["ranking"].split(";").index("input") + 1, fail[key]))
fig, axes = plt.subplots(1, 3, figsize=(TEXT_IN, 1.65), layout="constrained")
for ax, (m, name, N) in zip(axes, MODELS):
    for i, s in enumerate(ORDER):
        x = inp[(m, s)]
        rk = np.array([v[0] for v in x])
        bad = np.array([v[1] for v in x])
        assert len(rk) == 20, (m, s, len(rk))
        jit = np.linspace(-0.27, 0.27, len(rk))
        eps2 = ARM_OF[s] == "adam2"
        ax.scatter(i + jit[~bad], rk[~bad], s=7, marker="D" if eps2 else "o", color=COLOR[ARM_OF[s]],
                   linewidths=0, alpha=0.85, zorder=3)
        if bad.any():
            ax.scatter(i + jit[bad], rk[bad], marker="x", s=14, color=INK, linewidths=0.9, zorder=4)
        say(f"  {m:11s} {s:13s} median {np.median(rk):5.1f} range {rk.min()}-{rk.max()}  collapsed {int(bad.sum())}"
            f"{'  seeds ' + str(sorted(int(r['seed']) for r in P[(m, s)] if is_failed(r['failed']))) if bad.any() else ''}")
    ax.set_yscale("log")
    ticks = [1, 3, 10, 30, 100, N]
    ax.set_yticks(ticks)
    ax.set_yticklabels([str(t) for t in ticks[:-1]] + [f"last ({N})"])
    ax.minorticks_off()
    ax.set_ylim(N * 1.4, 0.8)
    k20 = int(0.2 * N)
    ax.axhline(k20 + 0.5, color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.text(-0.45, k20 * 1.25, "20% cut", ha="left", va="top", fontsize=7, color=INK2)
    for lo, hi, a in ((-0.5, 2.5, "sgd"), (2.5, 6.5, "adam8"), (6.5, 9.5, "muon")):
        ax.text((lo + hi) / 2, 1.0, {"sgd": "SGD", "adam8": "Adam", "muon": "Muon"}[a], transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=7.5, color=TCOLOR[a], fontweight="bold")
        if lo > 0:
            ax.axvline(lo, color=GRID, lw=0.8)
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels(LRTICK)
    ax.set_xlim(-0.6, len(ORDER) - 0.4)
    ax.grid(axis="x", visible=False)
    ax.set_title(f"{name} (N = {N})", pad=12)
    ax.set_xlabel("learning rate")
axes[0].set_ylabel("rank of the input node")
fig.savefig(FIG / "input_rank.pdf")
plt.close(fig)
say("  collapsed runs per model: " + ", ".join(f"{m} {sum(is_failed(r['failed']) for r in perf if r['model'] == m)}"
                                                for m, _, _ in MODELS))
for m, _, _ in MODELS:
    c = [float(r["cpr"]) for r in perf if r["model"] == m and is_failed(r["failed"])]
    if c:
        say(f"  {m}: CPR of collapsed runs {sorted(round(x, 3) for x in c)}")

# -------------------------------------------------------- Table 3: 7B at matched k and 5000 steps --------
say("== Table 3: seed overlap at matched k (Adam lr 0.05, 20 seeds)")
OK = {m: {int(r["k"]): r for r in read(p)} for m, p in (
    ("gpt2", REPO / "lr/seedvar_adam8_lr0.05_ioi_gpt2_overlap_k.csv"),
    ("qwen2.5", REPO / "lr/seedvar_adam8_lr0.05_ioi_qwen2.5_overlap_k.csv"),
    ("7b500", REPO / "big/seedvar_adam8_lr0.05_ioi_qwen2.5-7b_overlap_k.csv"),
    ("7b5000", REPO / "big/seedvar_adam8_lr0.05_steps5000_ioi_qwen2.5-7b_overlap_k.csv"))}
lines = []
for k in (15, 36, 72):
    v = {m: float(OK[m][k]["mean"]) for m in OK}
    lines.append(f"{k} & {v['gpt2']:.2f} & {v['qwen2.5']:.2f} & {v['7b500']:.2f} & {v['7b5000']:.2f} \\\\")
    say(f"  k={k}: GPT-2 {v['gpt2']:.3f}  Qwen-0.5B {v['qwen2.5']:.3f}  7B 500 {v['7b500']:.3f}  7B 5000 {v['7b5000']:.3f}")
write_tabular("matched_k.tex", "ccccc", ["& & & \\multicolumn{2}{c}{Qwen2.5-7B} \\\\", "\\cmidrule(lr){4-5}",
                                        "$k$ & GPT-2 & Qwen-0.5B & 500 steps & 5{,}000 steps \\\\"], lines)
say("== 7B: 500 vs 5000 steps (steps_500_vs_5000.csv, seedvar overlap)")
S5 = read(REPO / "big/steps_500_vs_5000.csv")
for r in S5:
    k = int(r["k"])
    say(f"  {float(r['pct']):4.0%} k={k:3d} within500 {r['within_500']} within5000 {r['within_5000']} same-seed {r['cross_same_seed']}"
        f" -> same seed differs in {swapped(float(r['cross_same_seed']), k):.1f}; seeds differ in "
        f"{swapped(float(r['within_500']), k):.1f} (500) / {swapped(float(r['within_5000']), k):.1f} (5000); {r['result']}")
big_perf = [r for r in read(REPO / "big/perf.csv")]
for steps_tag, rows_ in (("500", [r for r in big_perf if r["setting"] == "adam8_lr0.05"]),
                         ("5000", [r for r in big_perf if r["setting"] == "adam8_lr0.05_steps5000"])):
    if rows_:
        c = [float(r["cpr"]) for r in rows_]
        say(f"  7B {steps_tag} steps: CPR {st.mean(c):.3f} ± {st.stdev(c):.3f} (n={len(c)})")
# ------------------------------------------- Section 5.4: which components differ; the input node ---------
say("== 5.4: rankings of the 600 compared runs (circuits.csv, 500 steps, settings in ORDER)")
RK = {}
for r in circ:
    if r["config"] in ORDER and r["steps"] == "500":
        RK[(r["model"], r["config"], int(r["seed"]))] = r["ranking"].split(";")
NN = {m: n for m, _, n in MODELS}


def runs_of(m, s):
    return {sd: rk for (mm, ss, sd), rk in RK.items() if mm == m and ss == s}


def mean_j(sets_a, sets_b=None):
    if sets_b is None:
        v = [len(a & b) / len(a | b) for a, b in itertools.combinations(sets_a.values(), 2)]
    else:
        v = [len(sets_a[i] & sets_b[j]) / len(sets_a[i] | sets_b[j]) for i in sets_a for j in sets_b if i != j]
    return st.mean(v)


def extra(m, a, b, pct, drop_input):
    k = int(pct * NN[m])
    top = lambda s: {sd: set(rk[:k]) - ({"input"} if drop_input else set()) for sd, rk in runs_of(m, s).items()}  # noqa: E731
    A, B = top(a), top(b)
    return swapped(mean_j(A, B), k) - swapped((mean_j(A) + mean_j(B)) / 2, k)


say(f"  runs: {len(RK)}")
for m, _, n in MODELS:
    k10, k20 = int(0.1 * n), int(0.2 * n)
    out = [(s, sd, rk.index("input") + 1) for (mm, s, sd), rk in RK.items()
           if mm == m and k10 < rk.index("input") + 1 <= k20]
    say(f"  {m}: non-collapsed runs whose input node is outside the 10% circuit: {out}")
say("  optimizer gaps (extra components), input kept -> input dropped after selection:")
worst = 0
for m, _, _ in MODELS:
    for pct in (0.1, 0.2):
        parts = []
        for pname, a, b in OPT_PAIRS:
            e0, e1 = extra(m, a, b, pct, False), extra(m, a, b, pct, True)
            worst = max(worst, abs(e1 - e0))
            parts.append(f"{a}/{b} {e0:.2f}->{e1:.2f}")
        say(f"    {m} {pct:.0%}: " + "; ".join(parts))
say(f"  largest change from dropping the input node: {worst:.3f} components")
say("  components whose 10%-circuit frequency (share of 20 seeds) differs by >= 0.5 from Adam lr 0.05:")
for m, _, n in MODELS:
    k = int(0.1 * n)
    fr = {}
    for s in ("adam8_lr0.05", "sgd_lr3", "muon_lr1"):
        rr = runs_of(m, s)
        fr[s] = defaultdict(float)
        for rk in rr.values():
            for x in rk[:k]:
                fr[s][x] += 1 / len(rr)
    for other in ("sgd_lr3", "muon_lr1"):
        comps = set(fr["adam8_lr0.05"]) | set(fr[other])
        big = sorted((x for x in comps if abs(fr["adam8_lr0.05"][x] - fr[other][x]) >= 0.5 - 1e-9),
                     key=lambda x: -abs(fr["adam8_lr0.05"][x] - fr[other][x]))
        say(f"    {m} Adam vs {other}: {len(big)}: " + ", ".join(
            f"{x} {fr['adam8_lr0.05'][x]:.2f}/{fr[other][x]:.2f}" for x in big))
say("  GPT-2 2% circuit (k=3): runs containing the input node, faithfulness at 2%")
for s in ("sgd_lr1", "muon_lr0.3", "adam8_lr0.05"):
    rr = runs_of("gpt2", s)
    f = {int(r["seed"]): float(r["faith_0.02"]) for r in P[("gpt2", s)]}
    say(f"    {s}: input in top 3 in {sum('input' in rk[:3] for rk in rr.values())}/{len(rr)}; "
        f"faithfulness non-zero {sum(v != 0 for v in f.values())}, positive {sum(v > 0 for v in f.values())}, "
        f"values {sorted(set(round(v, 4) for v in f.values()))}")
say("  faithfulness of compared-size circuits without the input node (1%..50%)")
for m, _, n in MODELS:
    vals = []
    for (mm, s, sd), rk in RK.items():
        if mm != m:
            continue
        pr = next(r for r in P[(m, s)] if int(r["seed"]) == sd)
        for pc in ("0.01", "0.02", "0.05", "0.1", "0.2", "0.5"):
            k = int(float(pc) * n)
            if k and "input" not in rk[:k]:
                vals.append(float(pr["faith_" + pc]))
    say(f"    {m}: {len(vals)} circuits, exactly 0: {sum(v == 0 for v in vals)}, largest |f|: {max(abs(v) for v in vals):.4f}")
say("  Adam lr 0.05 seed overlap by circuit size (from the seedvar overlap files, as Figure 1)")
for m, _, _ in MODELS:
    R_ = {float(r["pct"]): float(r["mean"]) for r in read(OV[m])}
    say(f"    {m}: " + "  ".join(f"{p:.0%} {R_[p]:.2f}" for p in sorted(R_) if p <= 0.2))

log.close()
