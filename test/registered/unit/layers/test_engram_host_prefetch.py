"""EngramHostPrefetcher: bounded cross-layer prefetch of host engram rows."""

import unittest

import torch

from sglang.srt.layers.engram_prefetch import EngramHostPrefetcher
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")

DIM = 8


class _FakeEmbed:
    """Rows are a function of the ids, so a stale or misrouted buffer shows."""

    def __init__(self, layer: int, launches: list[int]):
        self.layer = layer
        self.launches = launches

    def gather_host_rows(self, indices: torch.Tensor) -> torch.Tensor:
        self.launches.append(self.layer)
        return (
            (indices.float() * 10 + self.layer)
            .unsqueeze(-1)
            .expand(*indices.shape, DIM)
            .contiguous()
        )

    def reduce_host_rows(self, values: torch.Tensor) -> torch.Tensor:
        return values


def _prefetcher(n_layers: int, depth: int):
    launches: list[int] = []
    embeds = {i: _FakeEmbed(i, launches) for i in range(n_layers)}
    return EngramHostPrefetcher(embeds, depth, torch.device("cuda")), launches


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestEngramHostPrefetch(CustomTestCase):
    def test_launches_stay_depth_layers_ahead(self):
        prefetcher, launches = _prefetcher(n_layers=5, depth=2)
        hash_ids = torch.randint(0, 100, (6, 5, 3), device="cuda")
        prefetcher.begin(hash_ids)
        self.assertEqual(launches, [0, 1])
        for layer in range(5):
            rows = prefetcher.take(layer, hash_ids[:, layer])
            torch.testing.assert_close(
                rows, _FakeEmbed(layer, []).gather_host_rows(hash_ids[:, layer])
            )
            self.assertEqual(launches, list(range(min(5, layer + 3))))

    def test_selected_rows_fall_back_to_the_layer_lookup(self):
        prefetcher, _ = _prefetcher(n_layers=2, depth=2)
        hash_ids = torch.randint(0, 100, (6, 2, 3), device="cuda")
        prefetcher.begin(hash_ids)
        self.assertIsNone(prefetcher.take(0, hash_ids[2:, 0]))
        self.assertIsNone(prefetcher.take(1, hash_ids[:, 1].clone()))

    def test_next_forward_does_not_reuse_unconsumed_rows(self):
        prefetcher, launches = _prefetcher(n_layers=3, depth=3)
        first = torch.randint(0, 100, (4, 3, 3), device="cuda")
        prefetcher.begin(first)
        prefetcher.take(0, first[:, 0])
        second = torch.randint(100, 200, (4, 3, 3), device="cuda")
        prefetcher.begin(second)
        rows = prefetcher.take(2, second[:, 2])
        torch.testing.assert_close(
            rows, _FakeEmbed(2, []).gather_host_rows(second[:, 2])
        )
        self.assertEqual(launches, [0, 1, 2, 0, 1, 2])


if __name__ == "__main__":
    unittest.main()
