"""Optimizer-robustness study (scripts/optim/): Muon block optimizer, relabelling, trainer hooks,
and the overlap statistics. Pure torch / numpy, CPU, no model."""
import itertools
import math
import random
import sys
from pathlib import Path

import pytest
import torch

from matryoshka_attribution import learn_scores
from matryoshka_attribution.muon import BlockMuon, make_relabel_perm, orthogonalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "optim"))
import overlap as OV  # noqa: E402

L, H = 4, 6                      # a small "layers x heads" block
TOTAL = 1 + L * H + L            # input + heads + MLPs, eval_mib's node layout


def toy_problem(seed=0):
    """A fixed linear-plus-quadratic objective over the mask, so training is deterministic."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(TOTAL, generator=g)
    return w, (lambda mask: -(w * mask).sum() + 0.05 * (mask ** 2).sum())


def train(optimizer, seed=0, steps=40, lr=0.05, **kw):
    torch.manual_seed(seed)
    _, loss_fn = toy_problem()
    return learn_scores(TOTAL, loss_fn, steps=steps, lr=lr, optimizer=optimizer, **kw).scores


def muon_kw(perm=None, ortho="ns5"):
    return {"rest_lr": 1.0, "block_offset": 1, "block_shape": (L, H), "perm": perm, "ortho": ortho}


# --- orthogonalisation --------------------------------------------------------------------------

@pytest.mark.parametrize("shape", [(6, 6), (4, 7), (9, 3)])
def test_svd_orthogonalize_is_polar_factor(shape):
    torch.manual_seed(0)
    G = torch.randn(*shape)
    O = orthogonalize(G, "svd")
    sv = torch.linalg.svdvals(O)
    assert torch.allclose(sv, torch.ones_like(sv), atol=1e-5)
    # polar factor: O^T G is symmetric positive semi-definite
    S = O.T @ G if shape[0] >= shape[1] else G @ O.T
    assert torch.allclose(S, S.T, atol=1e-4)


def test_ns5_singular_values_near_one():
    torch.manual_seed(0)
    sv = torch.linalg.svdvals(orthogonalize(torch.randn(12, 12), "ns5"))
    assert sv.min() > 0.5 and sv.max() < 1.3


def test_orthogonalize_zero_matrix_is_zero():
    for m in ("ns5", "svd"):
        assert torch.count_nonzero(orthogonalize(torch.zeros(3, 5), m)) == 0


def test_orthogonalize_column_permutation_equivariant():
    torch.manual_seed(0)
    G, perm = torch.randn(L, H), torch.randperm(H)
    for m in ("ns5", "svd"):
        assert torch.allclose(orthogonalize(G[:, perm], m), orthogonalize(G, m)[:, perm], atol=1e-5)


# --- relabelling ----------------------------------------------------------------------------------

def test_relabel_perm_kinds():
    assert make_relabel_perm(L, H, "none") is None
    shared = make_relabel_perm(L, H, "shared", seed=3)
    assert (shared == shared[0]).all()
    layer = make_relabel_perm(L, H, "layer", seed=3)
    for row in itertools.chain(shared, layer):
        assert sorted(row.tolist()) == list(range(H))
    assert not (layer == layer[0]).all()


def test_relabel_perm_does_not_touch_global_rng():
    torch.manual_seed(123)
    a = torch.rand(3)
    torch.manual_seed(123)
    make_relabel_perm(L, H, "layer", seed=9)
    assert torch.equal(torch.rand(3), a)


# --- BlockMuon inside learn_scores ----------------------------------------------------------------

def test_muon_shared_relabel_matches_identity():
    """A column permutation shared by every layer is a symmetry of Muon: same scores."""
    base = train("muon", muon_kw=muon_kw())
    shared = train("muon", muon_kw=muon_kw(make_relabel_perm(L, H, "shared", seed=1)))
    assert torch.allclose(base, shared, atol=1e-5)


def test_muon_per_layer_relabel_changes_scores():
    base = train("muon", muon_kw=muon_kw())
    layer = train("muon", muon_kw=muon_kw(make_relabel_perm(L, H, "layer", seed=1)))
    assert (base[1:1 + L * H] - layer[1:1 + L * H]).abs().max() > 1e-3


def test_muon_rest_coordinates_follow_sgd():
    """Outside the head block BlockMuon is plain SGD at rest_lr: one step from zero init."""
    torch.manual_seed(0)
    _, loss_fn = toy_problem()
    s_muon = learn_scores(TOTAL, loss_fn, steps=1, lr=0.05, optimizer="muon", muon_kw=muon_kw())
    torch.manual_seed(0)
    s_sgd = learn_scores(TOTAL, loss_fn, steps=1, lr=1.0, optimizer="sgd")
    rest = torch.ones(TOTAL, dtype=torch.bool)
    rest[1:1 + L * H] = False
    assert torch.allclose(s_muon.scores[rest], s_sgd.scores[rest], atol=1e-6)


def test_muon_requires_kwargs():
    with pytest.raises(ValueError):
        train("muon", muon_kw=None)
    with pytest.raises(ValueError):
        BlockMuon([torch.nn.Parameter(torch.zeros(5))], lr=0.1, rest_lr=1.0,
                  block_offset=1, block_shape=(L, H))


@pytest.mark.parametrize("opt", ["sgd", "adam"])
def test_coordinatewise_optimizers_are_relabel_invariant(opt):
    """SGD and Adam act per coordinate, so permuting the heads within a layer permutes the
    learned scores the same way. This is why H3 only needs to test Muon."""
    perm = make_relabel_perm(L, H, "layer", seed=5)
    idx = torch.arange(TOTAL)
    idx[1:1 + L * H] = (1 + torch.arange(L)[:, None] * H + perm).reshape(-1)   # new -> old index
    w, _ = toy_problem()
    wp = w[idx]
    torch.manual_seed(0)
    base = learn_scores(TOTAL, lambda m: -(w * m).sum() + 0.05 * (m ** 2).sum(),
                        steps=40, lr=0.05, optimizer=opt).scores
    torch.manual_seed(0)
    perm_run = learn_scores(TOTAL, lambda m: -(wp * m).sum() + 0.05 * (m ** 2).sum(),
                            steps=40, lr=0.05, optimizer=opt).scores
    assert torch.allclose(perm_run, base[idx], atol=1e-5)


def test_on_opt_step_is_read_only_and_sees_state():
    seen = []

    def hook(step, opt):
        p = opt.param_groups[0]["params"][0]
        seen.append((step, p.grad is not None, "exp_avg_sq" in opt.state[p]))

    with_hook = train("adam", on_opt_step=hook)
    without = train("adam")
    assert torch.equal(with_hook, without)
    assert len(seen) == 40 and all(g and v for _, g, v in seen)


def test_unknown_optimizer_rejected():
    with pytest.raises(ValueError):
        train("adamw")


# --- overlap statistics ---------------------------------------------------------------------------

def test_topn_matches_mib_rule():
    scores = {f"n{i}": float(i) for i in range(157)}
    scores["input"] = 1e9
    assert OV.circuit_size(0.01, 158) == int(0.01 * 158)
    top = OV.top_set(scores, 0.05)
    assert len(top) == int(0.05 * 158) and "input" in top
    assert "input" not in OV.top_set(scores, 0.05, exclude_input=True)


def test_jaccard_basic():
    assert OV.jaccard({1, 2}, {2, 3}) == pytest.approx(1 / 3)
    assert OV.jaccard({1}, {1}) == 1.0
    assert math.isnan(OV.jaccard(set(), set()))


def test_expected_random_jaccard_matches_simulation():
    N, n = 40, 6
    rng = random.Random(0)
    sims = [OV.jaccard(set(rng.sample(range(N), n)), set(rng.sample(range(N), n)))
            for _ in range(20000)]
    assert OV.expected_random_jaccard(N, n) == pytest.approx(sum(sims) / len(sims), abs=0.005)


def test_bootstrap_gap_centred_when_groups_identical():
    """Two optimizers drawing circuits from the same distribution -> gap CI covers 0."""
    rng = random.Random(0)
    names = [f"n{i}" for i in range(60)]
    core = names[:6]

    def run():
        return set(core[:4]) | set(rng.sample(names[4:], 4))

    a = {s: run() for s in range(5)}
    b = {s: run() for s in range(5)}
    est, lo, hi = OV.bootstrap_gap(a, b, n_boot=2000, ci=0.9, seed=0)
    assert lo <= 0 <= hi


def test_cross_pairs_exclude_same_seed():
    a = {1: {"x"}, 2: {"y"}}
    b = {1: {"x"}, 2: {"y"}}
    # same-seed pairs agree perfectly; different-seed pairs never do
    assert OV.mean_cross(a, b) == 0.0
    assert OV.mean_cross(a, b, same_seed=True) == 1.0


# --- seed variance (scripts/optim/seed_variance.py) -----------------------------------------------

import seed_variance as SV  # noqa: E402


def test_selection_frequency_counts_runs():
    freq = SV.selection_frequency({1: {"a", "b"}, 2: {"a"}, 3: {"a", "c"}})
    assert freq == {"a": 3, "b": 1, "c": 1}


def test_ranks_skip_input_and_break_ties_by_name():
    r = SV.ranks({"input": 9.0, "x": 1.0, "w": 1.0, "z": 2.0})
    assert r == {"z": 1, "w": 2, "x": 3}


def test_subset_spread_is_zero_when_every_run_agrees():
    sets = {s: {"a", "b", "c"} for s in range(10)}
    sd, lo, hi = SV.subset_spread(sets, 5)
    assert sd == pytest.approx(0.0) and lo == hi == pytest.approx(1.0)
    assert SV.subset_spread(sets, 10) == (0.0, 1.0, 1.0)      # subset = all runs


def _fake_run(d, seed, scores, cpr=1.5, model="gpt2"):
    """An eval_mib-style run directory: importances.json, scores.pt (with args), validation.pkl."""
    import json
    import pickle
    d.mkdir(parents=True, exist_ok=True)
    nodes = {n: {"score": s} for n, s in scores.items()}
    nodes["logits"] = {"in_graph": True}
    json.dump({"nodes": nodes}, open(d / f"ioi_{model}_importances.json", "w"))
    args = {"task": "ioi", "model": model, "optimizer": "adam", "lr": 0.05, "adam_eps": 1e-8,
            "muon_rest_lr": None, "seed": seed, "steps": 500, "split": "validation"}
    torch.save({"args": args, "scores": torch.tensor(list(scores.values()))}, d / f"ioi_{model}_scores.pt")
    faith = [0.0, 0.0, 0.0, 0.1, 0.2, 0.5, 0.9, 1.1, 1.0, 1.0]
    pickle.dump({"faithfulnesses": faith, "accuracies": faith, "area_under": cpr, "acc_auc": 0.4},
                open(d / f"ioi_{model}_validation.pkl", "wb"))


def test_record_run_row_has_config_perf_and_nested_k_sets(tmp_path, monkeypatch):
    import record_run as RR
    monkeypatch.setattr(RR.C, "RESULTS", tmp_path)
    scores = {"input": 0.5, "a8.h10": 3.0, "a7.h9": 2.0, "m0": 1.0, "a0.h1": -1.0}
    run = tmp_path / "node" / "adam8_lr0.05" / "s42"
    _fake_run(run, 42, scores)
    (row,) = RR.rows_for_dir(run)
    assert (row["run"], row["kind"], row["config"]) == ("node/adam8_lr0.05/s42", "node", "adam8_lr0.05")
    assert (row["task"], row["model"], row["optimizer"], row["seed"]) == ("ioi", "gpt2", "adam", 42)
    assert row["muon_rest_lr"] == "" and row["cpr"] == 1.5 and row["faith_5%"] == 0.5
    assert row["n_nodes"] == 5
    assert row["k01"] == "a8.h10" and row["k03"] == "a8.h10;a7.h9;m0"
    assert row["k05"] == "a8.h10;a7.h9;m0;input;a0.h1" and row["k06"] == ""   # beyond n_nodes
    assert row["ranking"] == row["k05"]
    for k in range(1, 5):                                                     # nested
        assert set(row[f"k{k:02d}"].split(";")) <= set(row[f"k{k + 1:02d}"].split(";"))


def test_record_run_upserts_by_run(tmp_path, monkeypatch):
    import csv
    import record_run as RR
    monkeypatch.setattr(RR.C, "RESULTS", tmp_path)
    table = tmp_path / "circuits.csv"
    a, b = tmp_path / "node" / "sgd_lr3" / "s42", tmp_path / "node" / "sgd_lr3" / "s43"
    _fake_run(a, 42, {"x": 1.0, "y": 2.0}, cpr=1.0)
    _fake_run(b, 43, {"x": 2.0, "y": 1.0})
    assert RR.write_table(RR.rows_for_dir(a), table=table) == 1
    assert RR.write_table(RR.rows_for_dir(b), table=table) == 2
    _fake_run(a, 42, {"x": 3.0, "y": 2.0}, cpr=2.0)                         # rerun of seed 42
    assert RR.write_table(RR.rows_for_dir(a), table=table) == 2
    rows = {r["run"]: r for r in csv.DictReader(open(table))}
    assert rows["node/sgd_lr3/s42"]["k01"] == "x" and rows["node/sgd_lr3/s42"]["cpr"] == "2.0"
    assert list(rows["node/sgd_lr3/s42"]) == RR.COLUMNS
    assert RR.write_table(RR.rows_for_dir(b), replace_all=True, table=table) == 1


def test_record_run_file_records_only_its_own_cell(tmp_path, monkeypatch):
    # Every model's seed-42 run shares node/adam8_lr0.05/s42. array.qsub passes the finished
    # run's file, so the other model's row (and its host / time) is left alone.
    import record_run as RR
    monkeypatch.setattr(RR.C, "RESULTS", tmp_path)
    run = tmp_path / "node" / "adam8_lr0.05" / "s42"
    _fake_run(run, 42, {"x": 1.0, "y": 2.0}, model="gpt2")
    _fake_run(run, 42, {"x": 2.0, "y": 1.0}, model="qwen2.5")
    assert RR.cell_of(run / "ioi_qwen2.5_validation.pkl") == "ioi_qwen2.5"
    assert RR.cell_of("arc_easy_gemma2_snapshots.pt") == "arc_easy_gemma2"
    assert sorted(r["model"] for r in RR.rows_for_dir(run)) == ["gpt2", "qwen2.5"]
    (row,) = RR.rows_for_dir(run, RR.cell_of(run / "ioi_qwen2.5_validation.pkl"))
    assert (row["model"], row["k01"]) == ("qwen2.5", "x")
    assert RR.rows_for_dir(run, "ioi_llama3") == []


def test_bootstrap_within_brackets_the_estimate():
    rng = random.Random(1)
    names = [f"n{i}" for i in range(40)]
    sets = {s: set(names[:3]) | set(rng.sample(names[3:], 3)) for s in range(8)}
    lo, hi = SV.bootstrap_within(sets, n_boot=2000, ci=0.9)
    assert lo <= OV.mean_within(sets) <= hi
