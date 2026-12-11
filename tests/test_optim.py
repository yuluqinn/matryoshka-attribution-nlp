"""Optimizer study (scripts/optim/): Muon block optimizer, relabelling, trainer hooks, the overlap
statistics and the job lists. Pure torch / numpy, CPU, no model."""
import itertools
import math
import random
import sys
from pathlib import Path

import pytest
import torch

from matryoshka_attribution import learn_scores
from matryoshka_attribution.muon import BlockMuon, block_kwargs, make_relabel_perm, orthogonalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "optim"))
import configs as C  # noqa: E402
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


def all_kw(**kw):
    return block_kwargs("all", total=TOTAL, n_layers=L, n_heads=H, head_offset=1, **kw)


@pytest.mark.parametrize("ortho,c", [("ns5", 0.6964), ("svd", 1.0)])
def test_muon_on_one_row_is_normalized_momentum(ortho, c):
    """The 1 x N block: every step has length c * lr whatever the gradient's size, along the
    Nesterov momentum direction, and it moves every score (input and MLPs too)."""
    p = torch.nn.Parameter(torch.zeros(TOTAL))
    opt = BlockMuon([p], lr=0.3, ortho=ortho, **all_kw())
    g0, buf, before = torch.Generator().manual_seed(0), torch.zeros(TOTAL), p.detach().clone()
    for scale in (1e-4, 1.0, 100.0):
        p.grad = scale * torch.randn(TOTAL, generator=g0)
        buf = 0.95 * buf + p.grad
        u = p.grad + 0.95 * buf
        opt.step()
        step = p.detach() - before
        assert step.norm().item() == pytest.approx(c * 0.3, rel=1e-3)
        assert torch.allclose(step, -c * 0.3 * u / u.norm(), atol=1e-4)
        assert (step != 0).all()
        before = p.detach().clone()


def test_block_kwargs():
    assert all_kw() == {"block_offset": 0, "block_shape": (1, TOTAL), "rest_lr": 0.0, "perm": None}
    heads = block_kwargs("heads", total=TOTAL, n_layers=L, n_heads=H, head_offset=1, rest_lr=3.0)
    assert heads == {"block_offset": 1, "block_shape": (L, H), "rest_lr": 3.0, "perm": None}
    for bad in (dict(rest_lr=1.0), dict(relabel="layer")):
        with pytest.raises(ValueError):
            all_kw(**bad)
    with pytest.raises(ValueError):           # heads needs an lr for the scores outside the block
        block_kwargs("heads", total=TOTAL, n_layers=L, n_heads=H, head_offset=1)
    assert torch.isfinite(train("muon", muon_kw=all_kw())).all()


@pytest.mark.parametrize("opt", ["sgd", "adam"])
def test_coordinatewise_optimizers_are_relabel_invariant(opt):
    """SGD and Adam act per coordinate, so permuting the heads within a layer permutes the
    learned scores the same way."""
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


def test_vectorized_bootstrap_matches_the_loop():
    import numpy as np
    rng = random.Random(2)
    names = [f"n{i}" for i in range(30)]
    a = {s: set(rng.sample(names, 8)) for s in range(5)}
    b = {s: set(rng.sample(names, 8)) for s in (3, 4, 5, 6)}         # overlapping seeds, unequal sizes
    cell = OV.GapCell(a, b)
    r = np.random.default_rng(0)
    ia, ib = r.integers(0, 5, (200, 5)), r.integers(0, 4, (200, 4))
    ia[0], ib[0] = 0, 0                                              # one run only: no within pair
    loop = np.array([cell.gap(x, y) for x, y in zip(ia, ib)])
    assert np.isnan(loop[0])
    np.testing.assert_allclose(cell.gaps(ia, ib), loop, equal_nan=True)


def test_decision_rule():
    assert OV.decide(0.01, 0.2) == "changed"
    assert OV.decide(-0.01, 0.2) == "not detected"
    assert OV.decide(-0.2, -0.01) == "negative"
    assert OV.decide(float("nan"), 0.1) == "n/a"


def test_swapped_inverts_jaccard():
    a, b = set(range(15)), set(range(2, 17))            # 15-node circuits that differ in 2 nodes
    assert OV.swapped(OV.jaccard(a, b), 15) == pytest.approx(2)


def test_pair_kind():
    assert OV.pair_kind(("sgd", 3.0), ("adam8", 0.05)) == "optimizer"
    assert OV.pair_kind(("sgd", 1.0), ("sgd", 3.0)) == "lr"
    assert OV.pair_kind(("sgd", 1.0), ("adam8", 0.05)) == "mixed"


def test_compare_keeps_the_7b_table_apart_from_the_small_models():
    """compare reads the two small models by default and writes compare.csv; Qwen2.5-7B is asked for
    by name and gets its own file."""
    assert OV.cells_of(OV.DEFAULT_MODELS) == C.CELLS
    assert OV.cells_of(["qwen2.5-7b"]) == [C.BIG_CELL]
    assert OV.model_tag(["gpt2", "qwen2.5"]) == OV.model_tag(["qwen2.5", "gpt2"]) == ""
    assert OV.model_tag(["qwen2.5-7b"]) == "_qwen2.5-7b"
    assert OV.model_tag(["qwen2.5"]) == "_qwen2.5"               # a part of the default is not the default
    assert OV.model_tag(["qwen2.5-7b", "gpt2"]) == "_gpt2+qwen2.5-7b"


def test_compare_finds_a_swapped_component_and_not_a_reseeding():
    """Two arms that differ only by seed are `not detected`; one that systematically drops a core
    component is `changed`, by about that one component."""
    from types import SimpleNamespace
    rng = random.Random(4)
    names = ["input"] + [f"a{i}.h{j}" for i in range(10) for j in range(10)]

    def run(drop=None):
        sc = {n: -float(i) + rng.gauss(0, 0.5) for i, n in enumerate(names)}
        if drop:
            sc[drop] = -1e3
        return sc

    pf = {"cpr": 1.5, "faith": {0.1: 1.0}}
    runs = {("sgd", 3.0): [(s, run(), pf) for s in range(5)],
            ("adam8", 0.05): [(s, run(), pf) for s in range(5, 10)],
            ("adam2", 0.05): [(s, run(drop="a0.h2"), pf) for s in range(10, 15)]}
    a = SimpleNamespace(pcts=[0.1], exclude_input=False, n_boot=2000, ci=0.9, boot_seed=0)
    rows = {(r["a"], r["b"]): r for r in OV.compare_cell(runs, a, "ioi", "gpt2")}
    same, diff = rows[("sgd_lr3", "adam8_lr0.05")], rows[("adam8_lr0.05", "adam2_lr0.05")]
    assert same["k"] == 10 and same["primary"] and same["kind"] == "optimizer"
    assert same["result"] == "not detected" and diff["result"] == "changed"
    assert diff["extra_swapped"] == pytest.approx(1, abs=0.4)
    assert diff["cpr_a"] == 1.5 and diff["faith_b"] == 1.0


# --- job lists (scripts/optim/make_manifest.py) -----------------------------------------------------

import make_manifest as MM  # noqa: E402


def _n(phase, owner=None, only=None):
    return {m: len(v) for m, v in MM.jobs_for(phase, owner, only).items()}


def test_phase_sizes():
    assert _n("pilot") == {"gpt2": 19, "qwen2.5": 19}
    assert _n("smoke") == {"gpt2": 7, "qwen2.5": 2, "qwen2.5-7b": 2}
    assert _n("optim") == {"gpt2": 50, "qwen2.5": 50}        # SGD 20, Adam 1e-2 20, Adam 1e-8 10 of 20
    assert _n("lr") == {"gpt2": 190, "qwen2.5": 190}         # 10 settings x 20 seeds, less Yulu's Adam runs
    assert _n("big") == {"qwen2.5-7b": 40}                  # 20 seeds x 500 and 5000 steps
    assert _n("biglr") == {"qwen2.5-7b": 180}               # the 9 other settings x 20 seeds


def test_each_person_gets_their_own_block():
    blocks = list(C.SEED_BLOCKS.values())
    assert not set(blocks[0]) & set(blocks[1]) and [len(b) for b in blocks] == [10, 10]
    assert _n("lr", "yuqitu", ["sgd"]) == _n("lr", "yuluqin", ["sgd"]) == {"gpt2": 30, "qwen2.5": 30}
    assert _n("lr", None, ["sgd_lr3"]) == {"gpt2": 20, "qwen2.5": 20}
    for ph in MM.PHASES:                                     # together: everyone's runs, each once
        every = sorted(l[2] for v in MM.jobs_for(ph).values() for l in v)
        split = sorted(l[2] for o in C.SEED_BLOCKS for v in MM.jobs_for(ph, o).values() for l in v)
        assert every == split
    with pytest.raises(SystemExit, match="nobody"):
        MM.jobs_for("lr", "nobody")


def test_runs_made_by_another_launcher_are_not_listed():
    for ph in ("optim", "lr"):
        for v in MM.jobs_for(ph, "yuluqin").values():
            assert not [l for l in v if "/adam8_lr0.05/" in l[2]]
    assert [l for l in MM.jobs_for("optim", "yuqitu")["gpt2"] if "/adam8_lr0.05/s42/" in l[2]]


def test_lr_contains_optim_and_no_two_runs_share_an_output():
    done = {ph: [l[2] for v in MM.jobs_for(ph).values() for l in v] for ph in MM.PHASES}
    assert set(done["optim"]) < set(done["lr"])
    assert all(len(d) == len(set(d)) for d in done.values())
    every = [(l[2], l[3]) for ph in MM.PHASES for v in MM.jobs_for(ph).values() for l in v]
    assert len({d for d, _ in every}) == len(set(every))     # one output path, one command


def test_commands_carry_the_setting():
    (muon,) = [l for l in MM.jobs_for("smoke", "yuluqin")["gpt2"] if "muon" in l[3]]
    assert "--optimizer muon --muon-block all --lr 1 --seed 10000 --steps 500" in muon[3]
    assert "--include-input" in muon[3] and "--muon-rest-lr" not in muon[3]
    sgd = [l[3] for l in MM.jobs_for("lr", "yuqitu", ["sgd"])["gpt2"]]
    assert all("--optimizer sgd " in c for c in sgd)
    assert {c.split("--lr ")[1].split()[0] for c in sgd} == {"1", "3", "10"}
    assert {int(c.split("--seed ")[1].split()[0]) for c in sgd} == set(range(42, 52))
    big = [l[3] for l in MM.jobs_for("big")["qwen2.5-7b"]]
    assert sum("--steps 5000" in c and "adam8_lr0.05_steps5000/s" in c for c in big) == 20
    assert all("--eval-examples 1000 --batch-size 4" in c for c in big)
    biglr = MM.jobs_for("biglr", "yuluqin")["qwen2.5-7b"]
    assert len(biglr) == 90 and all("--steps 500 " in l[3] and "--eval-examples 1000 --batch-size 4" in l[3] for l in biglr)
    assert {l[2].split("/")[-3] for l in biglr} == {C.setting_name(*s) for s in C.settings()} - {"adam8_lr0.05"}
    assert all(l[2].endswith("/ioi_qwen2.5-7b_validation.pkl") for l in biglr)
    first = biglr[:9]                                        # one whole seed, every optimizer early
    assert all("--seed 10000 " in l[3] for l in first) and len({l[2] for l in first}) == 9
    assert [l[3].split("--optimizer ")[1].split()[0] for l in first[:4]] == ["sgd", "adam", "adam", "muon"]
    (tiny,) = MM.jobs_for("smoke", "yuluqin")["qwen2.5-7b"]
    assert "--steps 20" in tiny[3] and "--eval-examples 50 --batch-size 4" in tiny[3]
    assert all("--eval-examples" not in l[3] for l in MM.jobs_for("lr")["gpt2"])


# --- per-person settings (local.env) ------------------------------------------------------------------

def test_local_env_is_read_as_text(tmp_path, monkeypatch):
    monkeypatch.setenv("SOMEWHERE", "/x")
    f = tmp_path / "local.env"
    f.write_text("# a comment\nexport WANDB_PROJECT=p\nexport HF_TOKEN=secret\n"
                 "export MATTR_OPTIM_OWNER=yuluqin   # me\n  MATTR_OPTIM_LOGS=\"$SOMEWHERE/my logs\"\n"
                 "export MATTR_OPTIM_MANIFESTS=      # not filled in\ntouch " + str(tmp_path / "ran") + "\n")
    assert C.local_settings(f) == {"MATTR_OPTIM_OWNER": "yuluqin", "MATTR_OPTIM_LOGS": "/x/my logs",
                                   "MATTR_OPTIM_MANIFESTS": ""}
    assert not (tmp_path / "ran").exists()
    assert C.local_settings(tmp_path / "missing") == {}


def _make_manifest(tmp_path, who, *args, **local):
    """Run make_manifest.py as one person, with their own local.env, on one shared results root."""
    import os
    import subprocess
    env_file = tmp_path / f"{who}.env"
    env_file.write_text("".join(f"export {k}={v}\n" for k, v in {"MATTR_OPTIM_OWNER": who, **local}.items()))
    env = {k: v for k, v in os.environ.items() if not k.startswith("MATTR_OPTIM")}
    env |= {"MATTR_LOCAL_ENV": str(env_file), "MATTR_OPTIM_RESULTS": str(tmp_path / "shared")}
    return subprocess.run([sys.executable, str(Path(MM.__file__)), *args], env=env, capture_output=True, text=True)


def test_two_people_do_not_overwrite_each_others_manifests(tmp_path):
    for who in C.SEED_BLOCKS:
        r = _make_manifest(tmp_path, who, "lr", "--only", "sgd")
        assert r.returncode == 0, r.stderr
        assert f"manifests/{who}/lr-sgd.gpt2.tsv" in r.stdout and f"logs/optim/{who}/" in r.stdout
    mine, theirs = [(tmp_path / "shared" / "manifests" / who / "lr-sgd.gpt2.tsv").read_text() for who in C.SEED_BLOCKS]
    assert "--seed 42 " in mine and "--seed 10000 " not in mine
    assert "--seed 10000 " in theirs and "--seed 42 " not in theirs


def test_local_env_moves_a_persons_files(tmp_path):
    own = tmp_path / "own"
    r = _make_manifest(tmp_path, "yuluqin", "lr", "--only", "sgd_lr3",
                       MATTR_OPTIM_MANIFESTS=own / "lists", MATTR_OPTIM_LOGS=own / "logs")
    assert r.returncode == 0, r.stderr
    assert f"-o {own}/logs/" in r.stdout and (own / "lists" / "lr-sgd_lr3.qwen2.5.tsv").exists()
    assert not (tmp_path / "shared" / "manifests").exists()


def test_bad_owner_and_bad_only_write_nothing(tmp_path):
    r = _make_manifest(tmp_path, "nobody", "lr")
    assert r.returncode != 0 and "SEED_BLOCKS" in r.stderr
    r = _make_manifest(tmp_path, "yuqitu", "lr", "--only", "sdg")
    assert r.returncode != 0 and "sdg" in r.stderr
    assert not (tmp_path / "shared").exists()


def test_unfinished_run_behind_a_symlink_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RESULTS", tmp_path / "optim")
    theirs, link = tmp_path / "opt" / "x", C.node_dir("adam8", 0.05, 10000)
    theirs.mkdir(parents=True)
    link.parent.mkdir(parents=True)
    link.symlink_to(theirs)
    _, line = MM.job("ioi", "gpt2", "adam8", 0.05, 10000)
    assert MM.foreign(line) is None                          # a link to your own directory
    monkeypatch.setattr(MM.os, "getuid", lambda: theirs.stat().st_uid + 1)
    assert MM.foreign(line) == link                          # a link to a teammate's
    (theirs / "ioi_gpt2_validation.pkl").touch()             # finished: nothing would be written
    assert MM.foreign(line) is None
    assert MM.foreign(MM.job("ioi", "gpt2", "adam8", 0.05, 42)[1]) is None


def test_every_job_asks_for_cores_and_7b_fits_an_l40s_node(tmp_path):
    for model, pk in C.PACKING.items():
        assert "-pe omp" in pk["qsub"], model                # 1-core jobs starve in SCC's queue
    big = C.PACKING["qwen2.5-7b"]["qsub"].split()
    cores, mem = int(big[big.index("omp") + 1]), big[big.index("-l") + 1]
    assert mem == "mem_per_core=8G" and cores * 8 >= 95     # 95 GB measured; nodes give <= 8G a core
    assert cores == 16                                       # the *-pub queues have omp16, not omp12; l40s allows 16 slots
    r = _make_manifest(tmp_path, "yuqitu", "biglr", "--tc", "5")
    assert r.returncode == 0, r.stderr
    assert "-t 1-90 -tc 5 " in r.stdout
    assert "-pe omp 16 -l mem_per_core=8G" in r.stdout and "h_rt=02:00:00" in r.stdout


def test_failed_runs_are_the_ones_without_the_input_node():
    names = ["input"] + [f"a{i}.h0" for i in range(99)]
    ok = {n: -float(i) for i, n in enumerate(names)}             # input ranks first
    bad = dict(ok, input=-1e3)                                   # input ranks last
    edge = dict(ok, input=ok["a19.h0"] - 0.5)                    # just outside the top 20
    assert not OV.failed(ok) and OV.failed(bad) and OV.failed(edge)
    assert not OV.failed(edge, pcts=[0.5])


def test_compare_drops_failed_runs_only_when_asked():
    from types import SimpleNamespace
    rng = random.Random(5)
    names = ["input"] + [f"a{i}.h{j}" for i in range(10) for j in range(10)]

    def run(fail=False):
        sc = {n: -float(i) + rng.gauss(0, 0.5) for i, n in enumerate(names)}
        if fail:
            sc["input"] = -1e3
        return sc

    pf = {"cpr": 1.5, "faith": {0.1: 1.0}}
    runs = {("sgd", 3.0): [(s, run(fail=s < 2), pf) for s in range(6)], ("adam8", 0.05): [(s, run(), pf) for s in range(6, 12)]}
    a = SimpleNamespace(pcts=[0.1], exclude_input=False, n_boot=500, ci=0.9, boot_seed=0)
    kept = OV.compare_cell(runs, a, "ioi", "gpt2", {("sgd", 3.0): 2})[0]
    clean = {k: [r for r in v if not OV.failed(r[1])] for k, v in runs.items()}
    dropped = OV.compare_cell(clean, a, "ioi", "gpt2", {("sgd", 3.0): 2})[0]
    assert kept["failed_a"] == dropped["failed_a"] == 2 and kept["runs_a"] == 6 and dropped["runs_a"] == 4
    assert dropped["within_a"] > kept["within_a"]


def test_big_model_runs_everyones_seeds_and_each_person_lists_their_own(tmp_path):
    assert set(C.BIG_SEEDS) == set(C.SEEDS)
    for owner, block in C.SEED_BLOCKS.items():
        lines = MM.jobs_for("big", owner)[C.BIG_CELL[1]]
        assert len(lines) == len(block) * len(C.BIG_STEPS)
        assert all(any(f"--seed {s} " in l[3] for s in block) for l in lines)


# --- seed variance (scripts/optim/seed_variance.py) -----------------------------------------------

import seed_variance as SV  # noqa: E402


def test_selection_frequency_counts_runs():
    freq = SV.selection_frequency({1: {"a", "b"}, 2: {"a"}, 3: {"a", "c"}})
    assert freq == {"a": 3, "b": 1, "c": 1}


def test_ranks_count_input_and_break_ties_by_name():
    sc = {"input": 9.0, "x": 1.0, "w": 1.0, "z": 2.0}
    assert SV.ranks(sc) == {"input": 1, "z": 2, "w": 3, "x": 4}
    assert SV.ranks(sc, exclude_input=True) == {"z": 1, "w": 2, "x": 3}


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
