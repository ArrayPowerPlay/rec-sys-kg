"""LightKG variant that precomputes the complete user/item similarity matrix.

This is the reference implementation for comparing the eager strategy. Its
memory use grows with the number of two-hop paths and can exceed available RAM
on the project's Last.fm-1K graph.
"""
from __future__ import annotations

import torch

from .on_demand import LightKGOnDemand


class LightKGFullMatrix(LightKGOnDemand):
    """LightKG with the complete sparse similarity matrix built at startup."""

    def get_Similarity_adjacency(self):
        ckg_indices = self.CKG.coalesce().indices()
        size = self.n_users + self.n_items + 1
        user_item_mask = (ckg_indices[0] < size) & (ckg_indices[1] < size)
        indices = ckg_indices[:, user_item_mask]
        values = torch.ones(indices.shape[1], dtype=torch.float32, device=self.device)
        adjacency = torch.sparse_coo_tensor(
            indices, values, size=(size, size), device=self.device
        ).coalesce()

        # Exact eager version of the upstream implementation: materialize A².
        similarity = torch.sparse.mm(adjacency, adjacency)
        similarity = (similarity + adjacency).coalesce()

        sim_indices = similarity.indices()
        sim_values = similarity.values()
        degree_product = self.Degree[sim_indices[0]] * self.Degree[sim_indices[1]]
        normalized_values = -sim_values * degree_product
        return torch.sparse_coo_tensor(
            sim_indices,
            normalized_values,
            size=(size, size),
            device=self.device,
        ).coalesce()

    def get_user_similarity(self, node):
        sim = self.Similarity_adjacency.index_select(0, node)
        sim = sim.transpose(0, 1).index_select(0, node).to_dense()
        return 1 + sim

    def get_item_similarity(self, pos_item, neg_item):
        sim = self.Similarity_adjacency.index_select(0, pos_item)
        sim = sim.transpose(0, 1).index_select(0, neg_item).to_dense()
        return 1 + sim.transpose(0, 1)
