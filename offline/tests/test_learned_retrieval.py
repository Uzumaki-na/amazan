"""Small numerical checks independent of the product corpus."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from offline.stages.learned_retrieval import fit  # noqa: E402


def test_training_only_ridge_matches_dense_reference_with_missing_image():
    graph = SimpleNamespace(
        split="train",
        ids=np.arange(3),
        offsets=np.array([0, 2, 3, 4]),
        edges=np.array([1, 2, 0, 0]),
    )
    x = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0], [0.5, 0.5, 0.0]])
    center, w = fit(x, graph, 2, batch=2)
    y = torch.stack([x[1:].mean(0), x[0], x[0]])[:, :2] - x.mean(0)[:2]
    z = x - x.mean(0)
    torch.testing.assert_close(center, x.mean(0))
    torch.testing.assert_close(w, torch.linalg.solve(z.T @ z + 10 * torch.eye(3), z.T @ y))
    graph.split = "full"
    with pytest.raises(ValueError, match="training"):
        fit(x, graph, 2)
