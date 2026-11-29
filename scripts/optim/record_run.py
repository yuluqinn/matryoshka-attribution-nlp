"""One row per run in results/optim/circuits.csv: config, performance, and the component set at
every k. CPU only; takes a few seconds.

    python scripts/optim/record_run.py <run dir> [<run dir> ...]   # add these runs, or replace their rows
    python scripts/optim/record_run.py <run dir>/ioi_gpt2_validation.pkl   # only that file's (task, model)
    python scripts/optim/record_run.py --rebuild                   # rescan every run under RESULTS

launch/array.qsub calls the second form after every successful run, so the table fills itself.
Several cells share a run directory (node/adam8_lr0.05/s42 holds every model's seed-42 run), so a
directory records all of its cells and a file records only its own.
--rebuild recreates it from the run directories (use it after runs made without the hook, or
after a run directory was deleted). A run is any directory holding eval_mib.py outputs: the
scores come from <task>_<model>_importances.json, or from the last snapshot of
<task>_<model>_snapshots.pt when the run was --skip-eval. Rows are keyed by
(run, task, model): recording a run again replaces its row. Writes take a lock file and
replace the CSV atomically, so jobs on different nodes can record at the same moment.

Columns
  run, kind, config     run directory relative to RESULTS (node/adam8_lr0.05/s42) and its first two parts
  task ... eval_split   the run's saved arguments (eval_mib.py --help has their meaning)
                        eval_examples blank = the whole split; CPR from a capped split (Qwen2.5-7B)
                        is not comparable with CPR from the whole one
  cpr, compactness      MIB CPR (area_under) and Compactness (acc_auc) on eval_split; blank if not evaluated
  faith_<p>, acc_<p>    faithfulness / accuracy of the circuit at size p (1%, 2%, 5%, 10%, 20%)
  n_nodes               number of scored nodes, input included
  k01 ... k50           the circuit of size k: the top-k nodes by score in rank order, joined by ';'.
                        Exactly the set MIB's evaluator keeps for k nodes; the input node counts
                        like any other. Size p corresponds to k = int(p * n_nodes).
  ranking               every scored node in rank order, for k > 50
  commit, host, recorded_at   where and when the row was written: $MATTR_COMMIT, the node, the time.
                        For rows written by array.qsub that is the run's own commit and node, just
                        after it finished. --rebuild writes its own (and a blank commit outside a job).

Reading it, e.g. in pandas:
    df = pd.read_csv("results/optim/circuits.csv")
    set(df.loc[0, "k07"].split(";"))
"""
import argparse
import csv
import datetime
import fcntl
import os
import socket
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import configs as C  # noqa: E402
from overlap import load_node_scores, load_perf  # noqa: E402

TABLE = C.RESULTS / "circuits.csv"
K_MAX = 50
PERF_PCTS = (0.01, 0.02, 0.05, 0.1, 0.2)
ARG_COLS = ["task", "model", "optimizer", "lr", "adam_eps", "muon_block", "muon_rest_lr", "muon_relabel",
            "muon_relabel_seed", "seed", "steps", "eval_examples", "k_schedule", "masking", "mode", "include_input",
            "train_split", "eval_split"]
PERF_COLS = (["cpr", "compactness"] + [f"faith_{p:.0%}" for p in PERF_PCTS]
             + [f"acc_{p:.0%}" for p in PERF_PCTS])
K_COLS = [f"k{k:02d}" for k in range(1, K_MAX + 1)]
COLUMNS = (["run", "kind", "config"] + ARG_COLS + PERF_COLS + ["n_nodes"] + K_COLS
           + ["ranking", "commit", "host", "recorded_at"])


def ranking(scores):
    """Node names by descending score, ties broken by name (the same order overlap.top_set uses)."""
    return sorted(scores, key=lambda n: (-scores[n], n))


def _load(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def cell_of(path):
    """'ioi_qwen2.5' for .../ioi_qwen2.5_validation.pkl: eval_mib.py names every output
    <task>_<model>_<what>, and <what> has no underscore."""
    return Path(path).name.rsplit("_", 1)[0]


def rows_for_dir(run_dir, cell=None):
    """One row per (task, model) whose eval_mib outputs are in run_dir, or only `cell`
    (e.g. 'ioi_gpt2'). [] if there are none."""
    run_dir = Path(run_dir).absolute()
    cells = sorted({cell_of(p) for pat in ("*_importances.json", "*_snapshots.pt")
                    for p in run_dir.glob(pat)})
    if cell is not None:
        cells = [c for c in cells if c == cell]
    rows = []
    for cell in cells:
        imp, snap, sc_pt = (run_dir / f"{cell}_{x}" for x in ("importances.json", "snapshots.pt", "scores.pt"))
        args = (_load(sc_pt).get("args") if sc_pt.exists() else None) or \
               (_load(snap).get("args") if snap.exists() else None) or {}
        task, model = args.get("task"), args.get("model")
        if not (task and model):
            continue
        if imp.exists():
            scores = load_node_scores(imp)
        else:
            S = _load(snap)
            scores = dict(zip(S["names"], S["scores"][-1].tolist()))
        order = ranking(scores)
        try:
            run = str(run_dir.relative_to(C.RESULTS.absolute()))
        except ValueError:
            run = str(run_dir)
        parts = run.split("/")
        row = {"run": run, "kind": parts[0] if len(parts) > 2 else "", "config": parts[1] if len(parts) > 2 else ""}
        for col in ARG_COLS:
            v = args.get("split" if col == "eval_split" else col)
            if col == "adam_eps" and args.get("optimizer") != "adam":
                v = None
            if col.startswith("muon_") and args.get("optimizer") != "muon":
                v = None
            row[col] = "" if v is None else v
        pf = load_perf(run_dir, task, model, args.get("split", "validation"))
        if pf:
            row["cpr"], row["compactness"] = pf["cpr"], pf["compactness"]
            for p in PERF_PCTS:
                row[f"faith_{p:.0%}"] = pf["faith"].get(p, "")
                row[f"acc_{p:.0%}"] = pf["acc"].get(p, "")
        row["n_nodes"] = len(order)
        for k, col in enumerate(K_COLS, start=1):
            row[col] = ";".join(order[:k]) if k <= len(order) else ""
        row["ranking"] = ";".join(order)
        row["commit"] = os.environ.get("MATTR_COMMIT", "")
        row["host"] = socket.gethostname().split(".")[0]
        row["recorded_at"] = datetime.datetime.now().isoformat(timespec="seconds")
        rows.append(row)
    return rows


def _key(r):
    return (r["run"], r["task"], r["model"])


def write_table(rows, replace_all=False, table=None):
    """Upsert rows (or, with replace_all, replace the whole table) under an exclusive lock."""
    table = Path(table or TABLE)
    table.parent.mkdir(parents=True, exist_ok=True)
    with open(table.with_suffix(".csv.lock"), "a+") as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX)
        old = []
        if table.exists() and not replace_all:
            with open(table, newline="") as f:
                old = list(csv.DictReader(f))
        merged = {_key(r): r for r in old}
        for r in rows:
            merged[_key(r)] = {c: r.get(c, "") for c in COLUMNS}
        fd, tmp = tempfile.mkstemp(dir=table.parent, prefix=".circuits.", suffix=".csv")
        with os.fdopen(fd, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
            w.writeheader()
            for k in sorted(merged):
                w.writerow(merged[k])
        os.chmod(tmp, 0o664)
        os.replace(tmp, table)
    return len(merged)


def all_run_dirs():
    found = set()
    for kind in ("node", "smoke"):
        for pat in ("*/s*/*_importances.json", "*/s*/*_snapshots.pt"):
            found.update(p.parent for p in (C.RESULTS / kind).glob(pat))
    return sorted(found)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*",
                    help="run directories (all their cells), or files inside one (only that file's cell)")
    ap.add_argument("--rebuild", action="store_true", help="rescan every run under RESULTS and rewrite the table")
    a = ap.parse_args()
    if not a.rebuild and not a.runs:
        ap.error("give run directories, or --rebuild")
    targets = ([(d, None) for d in all_run_dirs()] if a.rebuild else
               [(Path(p).parent, cell_of(p)) if Path(p).is_file() else (Path(p), None) for p in a.runs])
    rows = []
    for d, cell in targets:
        rs = rows_for_dir(d, cell)
        if not rs:
            print(f"[record] {d}: no eval_mib outputs, nothing recorded")
        rows += rs
    n = write_table(rows, replace_all=a.rebuild)
    for r in rows:
        print(f"[record] {r['run']} ({r['task']}/{r['model']}) -> {TABLE}")
    print(f"[record] {TABLE} now has {n} rows")


if __name__ == "__main__":
    main()
