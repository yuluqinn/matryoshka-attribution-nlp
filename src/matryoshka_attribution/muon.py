"""Muon on a block of a node-score vector, SGD on everything else.

Used by the optimizer study (scripts/optim/). MAttr's node scores are one flat vector
``[input?] + [L*H head scores, row-major (layer, head)] + [L MLP scores]`` (the layout eval_mib.py
unpacks with ``.view(n_layers, n_heads)``). SGD and Adam act on it coordinate-wise. Muon (Jordan
et al., 2024) instead treats a block as a matrix: it keeps a momentum buffer ``B`` and steps along
``U V^T`` from ``B = U S V^T``, i.e. it sets every singular value of the update to (about) one.
``block_kwargs`` builds the two blocks this repo uses:

``all``: the whole vector as ONE ``1 x N`` row. A row has one singular value, its norm, so
``U V^T = B / |B|`` and Muon is gradient descent with (Nesterov) momentum and a normalized step.
The Newton-Schulz iteration maps that singular value to the same constant at every step (0.6964
for the reference coefficients and 5 iterations), so the step length is 0.6964 * lr whatever the
gradient's size; ``svd`` gives exactly lr. The per-node RMS step is that over sqrt(N).

``heads``: the ``layers x heads`` block, with SGD at ``rest_lr`` on the input and the MLPs. Head j
of layer l and head j of layer l' are unrelated, so the column order of this matrix is an arbitrary
labelling. Orthogonalisation is EQUIVARIANT to a permutation applied to all rows (or all columns)
at once: ``msign(P B Q) = P msign(B) Q``. It is NOT equivariant to a different permutation within
each row (relabelling each layer's heads independently), which is what ``perm`` simulates.
``perm[l]`` lists, for layer l, which head goes in each column of the matrix Muon sees.
``make_relabel_perm`` builds one:

    kind="none"    identity -- the plain layout
    kind="shared"  ONE random permutation used for every layer: a column permutation, so
                   Muon must give the same scores as "none" (up to float error)
    kind="layer"   an independent permutation for each layer

The relabelling only changes what the optimizer sees. Hooks, masks and the saved scores keep
the original head order, so runs with different relabellings can be compared directly.
"""

from __future__ import annotations

from typing import Optional

import torch

NS5_COEFFS = (3.4445, -4.7750, 2.0315)   # Keller Jordan's quintic Newton-Schulz coefficients


def orthogonalize(G: torch.Tensor, method: str = "ns5", ns_steps: int = 5) -> torch.Tensor:
    """Approximate ``U V^T`` for ``G = U S V^T`` (the matrix sign / polar factor).

    ``ns5``: Muon's quintic Newton-Schulz iteration, as in the reference implementation. Its
    singular values land near one but not exactly at it (roughly 0.7-1.2).
    ``svd``: the exact polar factor. Singular values that are numerically zero stay zero, so a
    rank-deficient ``G`` does not get arbitrary extra directions.
    A zero matrix maps to zero under both.
    """
    if G.dim() != 2:
        raise ValueError(f"orthogonalize expects a matrix, got shape {tuple(G.shape)}")
    X = G.float()
    if method == "svd":
        if not torch.any(X != 0):
            return torch.zeros_like(X)
        U, S, Vh = torch.linalg.svd(X, full_matrices=False)
        keep = (S > S.max() * 1e-7).to(X.dtype)
        return (U * keep) @ Vh
    if method != "ns5":
        raise ValueError(f"unknown orthogonalize method {method!r} (ns5 | svd)")
    a, b, c = NS5_COEFFS
    tall = X.shape[0] > X.shape[1]
    if tall:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(ns_steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.T if tall else X


def make_relabel_perm(n_layers: int, n_heads: int, kind: str = "none",
                      seed: int = 0) -> Optional[torch.Tensor]:
    """A ``[n_layers, n_heads]`` LongTensor whose row l is a permutation of range(n_heads).

    Uses its own ``torch.Generator``, so building a relabelling never moves the global RNG: two
    runs with the same ``--seed`` and different relabellings see identical data and k draws.
    """
    if kind == "none":
        return None
    g = torch.Generator().manual_seed(int(seed))
    if kind == "shared":
        return torch.randperm(n_heads, generator=g).expand(n_layers, n_heads).clone()
    if kind == "layer":
        return torch.stack([torch.randperm(n_heads, generator=g) for _ in range(n_layers)])
    raise ValueError(f"unknown relabel kind {kind!r} (none | shared | layer)")


def block_kwargs(block: str, *, total: int, n_layers: int, n_heads: int, head_offset: int,
                 rest_lr: Optional[float] = None, relabel: str = "none", relabel_seed: int = 0) -> dict:
    """BlockMuon's block_offset / block_shape / rest_lr / perm for the ``all`` or ``heads`` block.

    ``head_offset`` is where the head scores start in the vector (1 with an input node, else 0).
    """
    if block == "all":
        if rest_lr is not None or relabel != "none":
            raise ValueError("block 'all' covers every score, so it takes no rest_lr and no relabelling")
        return {"block_offset": 0, "block_shape": (1, total), "rest_lr": 0.0, "perm": None}
    if block == "heads":
        if rest_lr is None:
            raise ValueError("block 'heads' needs rest_lr, the SGD lr of the scores outside it")
        return {"block_offset": head_offset, "block_shape": (n_layers, n_heads), "rest_lr": rest_lr,
                "perm": make_relabel_perm(n_layers, n_heads, relabel, relabel_seed)}
    raise ValueError(f"unknown Muon block {block!r} (all | heads)")


class BlockMuon(torch.optim.Optimizer):
    """Muon on ``p[block_offset : block_offset + L*H]`` viewed as ``[L, H]``, plain SGD elsewhere.

    Takes exactly one 1-D parameter (MAttr's score vector). Outside the block the update is
    ``-rest_lr * grad``, with no momentum, which is the same rule as the ``sgd`` arm. So a Muon
    run differs from an SGD run only in how the head block moves.

    Block update (reference Muon, float32): ``buf <- momentum * buf + g``. With Nesterov,
    ``u = g + momentum * buf``, otherwise ``u = buf``. Then
    ``p_block -= lr * orthogonalize(u) * sqrt(max(1, L/H))``, computed in the relabelled
    coordinates when ``perm`` is given and mapped back afterwards.
    """

    def __init__(self, params, lr: float, *, rest_lr: float, block_offset: int,
                 block_shape: tuple, momentum: float = 0.95, nesterov: bool = True,
                 ortho: str = "ns5", perm: Optional[torch.Tensor] = None):
        defaults = dict(lr=lr, rest_lr=rest_lr, momentum=momentum, nesterov=nesterov)
        super().__init__(params, defaults)
        ps = [p for grp in self.param_groups for p in grp["params"]]
        if len(ps) != 1 or ps[0].dim() != 1:
            raise ValueError("BlockMuon takes exactly one 1-D parameter (the score vector)")
        L, H = (int(x) for x in block_shape)
        if block_offset < 0 or block_offset + L * H > ps[0].numel():
            raise ValueError(f"head block [{block_offset}, {block_offset + L * H}) does not fit "
                             f"in a score vector of length {ps[0].numel()}")
        self.block = slice(int(block_offset), int(block_offset) + L * H)
        self.shape = (L, H)
        self.ortho = ortho
        self.scale = max(1.0, L / H) ** 0.5
        if perm is not None:
            perm = perm.long().to(ps[0].device)
            ok = perm.shape == (L, H) and bool(
                (perm.sort(dim=1).values == torch.arange(H, device=perm.device)).all())
            if not ok:
                raise ValueError(f"perm must be [{L}, {H}] with each row a permutation of range({H})")
        self.perm = perm

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for grp in self.param_groups:
            for p in grp["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                blk = g[self.block].view(self.shape).float()
                st = self.state[p]
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = torch.zeros_like(blk)
                buf = st["momentum_buffer"]
                buf.mul_(grp["momentum"]).add_(blk)
                u = blk.add(buf, alpha=grp["momentum"]) if grp["nesterov"] else buf
                if self.perm is not None:
                    u = u.gather(1, self.perm)
                o = orthogonalize(u, self.ortho) * self.scale
                if self.perm is not None:
                    o = torch.empty_like(o).scatter_(1, self.perm, o)
                rest = g.clone()
                rest[self.block] = 0
                p.add_(rest, alpha=-grp["rest_lr"])
                p[self.block] -= grp["lr"] * o.reshape(-1).to(p.dtype)
        return loss
