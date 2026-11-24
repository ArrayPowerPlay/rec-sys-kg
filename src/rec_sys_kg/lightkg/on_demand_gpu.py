"""LightKG with the contrastive similarity blocks computed on the GPU.

Same model, loss and results as ``LightKGOnDemand`` (the scipy/CPU version
needs ~8 s per batch on this catalog); only ``_similarity_block`` changes.
The dense adjacency takes about N^2 * 2 bytes of GPU memory (~8.6 GB for the
65k-item catalog), so use this on a large-memory GPU such as an A100.
"""
from __future__ import annotations

from .dense_block import build_dense_adjacency, similarity_block
from .on_demand import LightKGOnDemand


class LightKGGpu(LightKGOnDemand):
    """LightKGOnDemand whose similarity blocks are dense GPU matrix products."""

    _dense_adjacency = None

    def _dense(self):
        """Build (once) and return the dense GPU copy of the adjacency."""
        if self._dense_adjacency is None:
            adjacency_csr, _ = self.Similarity_adjacency
            self.__dict__["_dense_adjacency"] = build_dense_adjacency(adjacency_csr, self.device)
        return self._dense_adjacency

    def _similarity_block(self, nodes_1, nodes_2):
        """GPU replacement of the scipy block; same output values."""
        return similarity_block(self._dense(), self.Degree, nodes_1, nodes_2)
