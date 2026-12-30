"""Partition-local candidate generation and listwise ranking for unseen partners.

All sparse walks and embedding lookups run offline. No user IDs, model runtime,
or unbounded graph expansion are needed on the API path.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FEATURES = (
    "text",
    "image",
    "same_store",
    "same_category",
    "price",
    "price_gap",
    "degree",
    "users",
    "users_per_neighbor",
    "anchor_degree",
    "anchor_users",
    "aa",
    "common",
    "resource",
    "path3",
    "walk2",
    "walk3",
    "walk4",
    "walk5",
    "lift2",
    "lift3",
    "neighbor_text",
    "text_neighbor",
    "neighbor_overlap",
    "neighbor_image",
    "image_neighbor",
    "image_overlap",
    "text_kernel",
    "image_kernel",
    "store_links",
    "category_links",
)
CANDIDATES = 200


@dataclass
class Batch:
    ids: torch.Tensor
    x: torch.Tensor
    valid: torch.Tensor


def _log(values):
    return values.clamp_min(1e-8).log()


def _match(keys, indices):
    return (keys[indices, None] != 0) & (keys[indices, None] == keys)


def aggregate(matrix, values):
    """Sum each CSR row in a fixed order, without materializing edge features."""
    if not values.is_cuda:
        return matrix @ values
    return F.embedding_bag(
        matrix.col_indices(),
        values.contiguous(),
        matrix.crow_indices(),
        mode="sum",
        per_sample_weights=matrix.values(),
        include_last_offset=True,
    )


class ProfileFeatures:
    """Reuse one partition's sparse matrices and profiles for all of its anchors."""

    def __init__(self, *, offsets, cols, mass, text, image, price, category, store, device):
        self.device = device
        size = len(text)

        def tensor(x, dtype=torch.float32):
            return torch.tensor(x, dtype=dtype, device=device)

        def adjacency(weights):
            return torch.sparse_csr_tensor(
                tensor(offsets, torch.int32),
                tensor(cols, torch.int32),
                weights,
                size=(size, size),
                check_invariants=True,
            )

        self.graph = adjacency(torch.ones(len(cols), device=device))
        self.weighted = adjacency(tensor(mass))
        self.degree = tensor(np.diff(offsets))
        self.users = tensor(np.add.reduceat(mass, offsets[:-1]))
        self.category = tensor(category, torch.int32)
        self.store = tensor(store, torch.int32)
        self.price = tensor(price).log1p()
        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32

        def profiles(values):
            features = tensor(values)
            present = features.ne(0).any(dim=1, keepdim=True)
            mean = features.sum(0) / present.sum().clamp_min(1)
            centered = F.normalize((features - mean) * present)
            neighbors = F.normalize(aggregate(self.weighted, centered))
            return features.to(dtype), centered.to(dtype), neighbors.to(dtype)

        self.text, self.tx, self.tp = profiles(text)
        self.image, self.im, self.ip = profiles(image)

    @torch.inference_mode()
    def batch(self, anchors, limit=CANDIDATES):
        a = torch.as_tensor(anchors, dtype=torch.long, device=self.device)
        degree, users = self.degree, self.users

        def similarity(left, right):
            return (left[a] @ right.T).float()

        def hop(matrix, x):
            return aggregate(matrix, x.T).T

        # Sparse-dense products cost O(batch * edges), never O(nodes squared) memory.
        seed = torch.zeros((len(a), len(degree)), device=self.device)
        seed.scatter_(1, a[:, None], 1.0)
        direct = hop(self.graph, seed)
        excluded = (seed + direct) > 0
        aa = hop(self.graph, direct / degree.log1p())
        resource = hop(self.graph, direct / degree)
        path3 = hop(self.graph, resource / degree)
        walk1 = hop(self.weighted, seed)
        walk2 = hop(self.weighted, walk1 / users)
        walk3 = hop(self.weighted, walk2 / users)
        log_prior = users[a, None].log() + users.log() - users.sum().log()
        lift3 = (_log(walk3) - log_prior).clamp(-5, 6)
        text = similarity(self.text, self.text)
        image = similarity(self.image, self.image)
        same_store = _match(self.store, a)
        same_category = _match(self.category, a)
        nt = similarity(self.tp, self.tx)
        tn = similarity(self.tx, self.tp)

        # Kernel smoothing over semantic neighbors' partners. Remove the anchor itself.
        def kernel(cos):
            weights = (14 * (cos - 0.7)).exp().masked_fill_(seed.bool(), 0)
            return _log(hop(self.weighted, weights / users.pow(0.4)))

        text_kernel = kernel(text)
        first = (
            5 * text
            + 1.5 * image
            + 0.3 * degree.log()
            + 0.5 * users.log()
            + 0.6 * same_store
            + aa.log1p()
            + 0.5 * lift3
            + 0.3 * text_kernel.clamp(-3, 3)
            + 1.2 * (nt + tn)
        )
        first.masked_fill_(excluded, -torch.inf)
        # Stable sorting preserves local ASIN order on ties, including padded slots.
        ids = first.argsort(dim=1, descending=True, stable=True)[:, :limit].contiguous()
        valid = first.gather(1, ids).isfinite()

        def take(x):
            return x.gather(1, ids)

        def local(x):
            return x[a, None].expand_as(ids)

        walk4 = hop(self.weighted, walk3 / users)
        walk5 = hop(self.weighted, walk4 / users)
        fields = [
            take(text),
            take(image),
            take(same_store),
            take(same_category),
            self.price[ids],
            (self.price[ids] - local(self.price)).abs(),
            degree[ids].log(),
            users[ids].log(),
            (users / degree)[ids].log(),
            local(degree).log(),
            local(users).log(),
            take(aa).log1p(),
            take(hop(self.graph, direct)).log1p(),
            _log(take(resource)),
            _log(take(path3)),
            _log(take(walk2)),
            _log(take(walk3)),
            _log(take(walk4)),
            _log(take(walk5)),
            (_log(take(walk2)) - take(log_prior)).clamp(-5, 6),
            take(lift3),
            take(nt),
            take(tn),
            take(similarity(self.tp, self.tp)),
            take(similarity(self.ip, self.im)),
            take(similarity(self.im, self.ip)),
            take(similarity(self.ip, self.ip)),
            take(text_kernel),
            take(kernel(image)),
            take(hop(self.graph, same_store.float())).log1p(),
            take(hop(self.graph, same_category.float())).log1p(),
        ]
        return Batch(ids, torch.stack(fields, dim=-1), valid)


def _network():
    return nn.Sequential(
        nn.Linear(len(FEATURES), 48), nn.SiLU(), nn.Dropout(0.05), nn.Linear(48, 1)
    )


def fit(x, y, valid, *, device, epochs=16, batch_size=256, seed=42):
    """One softmax over each candidate list. Queries with no positive give no gradient."""
    if (
        x.shape != (*y.shape, len(FEATURES))
        or y.shape != valid.shape
        or (y & ~valid).any()
        or epochs < 1
        or batch_size < 1
    ):
        raise ValueError("Invalid training lists")
    active = np.flatnonzero(y.any(axis=1))
    if not len(active):
        raise ValueError("No positive candidates")
    torch.manual_seed(seed)
    model = _network().to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.006, weight_decay=0.05, fused=str(device).startswith("cuda")
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0005)
    # Compute normalization in blocks to avoid a second full-sized feature array.
    source = torch.as_tensor(x)
    inputs = torch.empty((len(active), *x.shape[1:]), device=device, dtype=torch.float16)
    mask = torch.as_tensor(valid[active], device=device)
    total = torch.zeros(len(FEATURES), device=device)
    squares = torch.zeros_like(total)
    for start, chunk in enumerate(inputs.split(512)):
        sel = slice(start * 512, start * 512 + len(chunk))
        chunk.copy_(source[active[sel]])
        block = chunk.float().masked_fill_(~mask[sel, :, None], 0)
        total += block.sum((0, 1))
        squares += block.square().sum((0, 1))
    count = mask.sum()
    mean = total / count
    scale = (squares / count - mean.square()).clamp_min(1e-4).sqrt()
    for chunk in inputs.split(512):
        chunk.copy_(((chunk.float() - mean) / scale).clamp_(-6, 6))
    target = torch.as_tensor(y[active], device=device, dtype=torch.float32)
    target /= target.sum(1, keepdim=True)
    losses = []
    for _ in range(epochs):
        total_loss = torch.zeros((), device=device)
        for ix in torch.randperm(len(active), device=device).split(batch_size):
            opt.zero_grad(set_to_none=True)
            scores = model(inputs[ix].float()).squeeze(2).masked_fill(~mask[ix], -1e9)
            loss = F.cross_entropy(scores, target[ix])
            loss.backward()
            opt.step()
            total_loss += loss.detach() * len(ix)
        losses.append(float(total_loss / len(active)))
        if not np.isfinite(losses[-1]):
            raise ValueError("Non-finite training loss")
        schedule.step()
    return dict(
        features=list(FEATURES),
        training_queries=len(active),
        losses=losses,
        mean=mean.tolist(),
        scale=scale.tolist(),
        parameters={key: value.tolist() for key, value in model.state_dict().items()},
    )


class Ranker:
    def __init__(self, state, device):
        if state["features"] != list(FEATURES):
            raise ValueError("Partner feature mismatch")
        self.mean = torch.tensor(state["mean"], device=device)
        self.scale = torch.tensor(state["scale"], device=device)
        self.model = _network()
        self.model.load_state_dict({k: torch.tensor(v) for k, v in state["parameters"].items()})
        self.model.to(device).eval()

    @torch.inference_mode()
    def __call__(self, x, valid):
        z = ((x.float() - self.mean) / self.scale).clamp_(-6, 6)
        return self.model(z).squeeze(2).masked_fill_(~valid, -torch.inf)


def predict(state, x, valid):
    return Ranker(state, x.device)(x, valid)
