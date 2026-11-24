"""Dense GPU computation of LightKG's contrastive-similarity blocks.

This file has no RecBole dependency so it can be unit-tested on its own. It
computes the same quantity as ``LightKGOnDemand._similarity_block``:

    1 - (A^2[i, j] + A[i, j]) * d_i * d_j        for i in nodes_1, j in nodes_2

where ``A`` is the 0/1 user-item adjacency. The scipy version needs several
seconds per batch on CPU; here ``A`` is kept on the GPU as a dense float16
matrix (entries are only 0 or 1, so this is lossless) and the two-hop counts
come from one dense matrix product in float32, which is exact for counts
well below 2**24.
"""
from __future__ import annotations

import numpy as np
import torch


def build_dense_adjacency(adjacency_csr, device) -> torch.Tensor:
    """Copy a scipy 0/1 CSR adjacency to ``device`` as a dense float16 matrix.

    Args:
        adjacency_csr: square scipy CSR matrix with unit values.
        device: torch device that will hold the dense matrix.

    Returns:
        A ``(N, N)`` float16 tensor with 1.0 where an edge exists.

    Raises:
        MemoryError: if the matrix clearly does not fit in free GPU memory.
    """
    size = adjacency_csr.shape[0]
    needed = size * size * 2
    if torch.device(device).type == "cuda":
        free, _ = torch.cuda.mem_get_info(torch.device(device).index if torch.device(device).index is not None else torch.cuda.current_device())
        if needed > free * 0.6:
            raise MemoryError(
                f"Dense adjacency needs {needed / 2**30:.1f} GiB but only "
                f"{free / 2**30:.1f} GiB of GPU memory is free."
            )
    coo = adjacency_csr.tocoo()
    dense = torch.zeros((size, size), dtype=torch.float16, device=device)
    rows = torch.as_tensor(coo.row.astype(np.int64), device=device)
    cols = torch.as_tensor(coo.col.astype(np.int64), device=device)
    dense[rows, cols] = 1.0
    return dense


def similarity_block(dense_adj: torch.Tensor, degree: torch.Tensor,
                     nodes_1: torch.Tensor, nodes_2: torch.Tensor) -> torch.Tensor:
    """Return the ``len(nodes_1) x len(nodes_2)`` similarity block.

    Args:
        dense_adj: dense float16 adjacency from :func:`build_dense_adjacency`.
        degree: per-node ``1/sqrt(degree)`` vector (the model's ``Degree``).
        nodes_1: row node ids (int64 tensor on the same device).
        nodes_2: column node ids (int64 tensor on the same device).
    """
    rows_1 = dense_adj[nodes_1].float()
    rows_2 = dense_adj[nodes_2].float()
    # For a symmetric A, A^2[i, j] is the dot product of rows i and j.
    two_hop = rows_1 @ rows_2.T
    direct = dense_adj[nodes_1.view(-1, 1), nodes_2.view(1, -1)].float()
    degree_1 = degree[nodes_1].view(-1, 1)
    degree_2 = degree[nodes_2].view(1, -1)
    return 1 - (two_hop + direct) * (degree_1 @ degree_2)
