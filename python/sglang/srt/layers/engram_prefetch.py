"""Cross-layer prefetch of DeepSeek-V4.1 engram rows from host tables
(--engram-config placement 'cpu').

The forward hashes its input for every engram layer up front, so the host gathers
of the next `depth` engram layers run on a side stream while the layers before them
compute; a layer waits only on its own gather. The side stream waits on the compute
stream before it frees a consumed layer's rows, so the rows of at most depth + 1
layers are on the device at once, and freed blocks are reused without record_stream.
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.engram import Engram, EngramEmbedding
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)


def _capturing() -> bool:
    # Graph replays run no Python; captures keep the in-layer lookup.
    return torch.cuda.is_current_stream_capturing() or is_in_breakable_cuda_graph()


def _same_view(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.data_ptr() == b.data_ptr() and a.shape == b.shape and a.stride() == b.stride()
    )


class EngramHostPrefetcher:
    def __init__(
        self, embeds: dict[int, EngramEmbedding], depth: int, device: torch.device
    ):
        # Keyed by layer_hash_index, launched in layer order.
        self._embeds = embeds
        self._order = sorted(embeds)
        self._depth = depth
        self._stream = torch.cuda.Stream(device)
        self._hash_ids: Optional[torch.Tensor] = None
        self._next = 0
        self._pending: dict[int, tuple[torch.Tensor, torch.cuda.Event]] = {}
        # The last taken layer's rows, released once the compute stream is past it.
        self._consumed: Optional[torch.Tensor] = None

    @classmethod
    def from_model(
        cls, model: torch.nn.Module, device: torch.device
    ) -> Optional[EngramHostPrefetcher]:
        """A prefetcher when every engram table is a prefetchable host table."""
        if not envs.SGLANG_OPT_DSV41_ENGRAM_HOST_PREFETCH.get():
            return None
        depth = envs.SGLANG_OPT_DSV41_ENGRAM_HOST_PREFETCH_DEPTH.get()
        if depth < 1:
            raise ValueError(
                f"SGLANG_OPT_DSV41_ENGRAM_HOST_PREFETCH_DEPTH must be >= 1, got {depth}"
            )
        embeds = {
            m.layer_hash_index: m.embed
            for m in model.modules()
            if isinstance(m, Engram)
        }
        if not embeds or not all(e.host_rows_prefetchable for e in embeds.values()):
            return None
        return cls(embeds, depth, device)

    def begin(self, hash_ids: torch.Tensor) -> None:
        """Start the gathers of the first `depth` engram layers; hash_ids
        [T, n_layers, n_hash_cols] as the model's hasher returns them."""
        if _capturing():
            return
        self._finish()
        if hash_ids.shape[0] == 0:
            return
        self._hash_ids = hash_ids
        self._stream.wait_stream(torch.cuda.current_stream())
        for _ in range(self._depth):
            self._launch_next()

    def take(
        self, layer_hash_index: int, hash_ids: torch.Tensor
    ) -> Optional[torch.Tensor]:
        """This layer's rows [T, n_hash_cols, dim] if begin prefetched them for
        these hash ids, else None to look them up in the layer."""
        if self._hash_ids is None or _capturing():
            return None
        pending = self._pending.pop(layer_hash_index, None)
        if pending is None:
            return None
        compute = torch.cuda.current_stream()
        self._stream.wait_stream(compute)
        rows, ready = pending
        self._consumed = rows
        self._launch_next()
        if not _same_view(hash_ids, self._hash_ids[:, layer_hash_index]):
            # The layer runs over a selection of the rows (decoder SWA replay tail).
            return None
        compute.wait_event(ready)
        return self._embeds[layer_hash_index].reduce_host_rows(rows)

    def _launch_next(self) -> None:
        if self._next >= len(self._order):
            return
        index = self._order[self._next]
        self._next += 1
        with torch.cuda.stream(self._stream):
            rows = self._embeds[index].gather_host_rows(self._hash_ids[:, index])
            ready = torch.cuda.Event()
            ready.record()
        self._pending[index] = (rows, ready)

    def _finish(self) -> None:
        """Drop the last forward's buffers once the compute stream has joined every
        gather, including those of layers that never took their rows."""
        if self._hash_ids is None:
            return
        torch.cuda.current_stream().wait_stream(self._stream)
        self._hash_ids = None
        self._next = 0
        self._pending = {}
        self._consumed = None
