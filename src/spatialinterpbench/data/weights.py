"""Spatial weights matrix utilities.

Provides functions to create spatial weights matrices."""

import numpy as np


def create_weights_matrix(n_rows, n_cols):
    """Create spatial weights matrix (Queen contiguity).

    Uses libpysal to create an 8-neighborhood (Queen) weights matrix,
    including rook and diagonal neighbors.

    Args:
        n_rows (int): Grid rows.
        n_cols (int): Grid cols.

    Returns:
        np.ndarray: Row-normalized weights matrix of shape (n_rows*n_cols, n_rows*n_cols).
    """
    from libpysal.weights import W

    n_total = n_rows * n_cols

    # Build adjacency dict: neighbors for each cell
    neighbors = {}
    for i in range(n_rows):
        for j in range(n_cols):
            current_idx = i * n_cols + j
            neighbor_list = []

            # Rook neighbors (up, down, left, right)
            if i > 0:
                neighbor_list.append((i - 1) * n_cols + j)
            if i < n_rows - 1:
                neighbor_list.append((i + 1) * n_cols + j)
            if j > 0:
                neighbor_list.append(i * n_cols + (j - 1))
            if j < n_cols - 1:
                neighbor_list.append(i * n_cols + (j + 1))

            # Diagonal neighbors (Queen adjacency)
            if i > 0 and j > 0:
                neighbor_list.append((i - 1) * n_cols + (j - 1))
            if i > 0 and j < n_cols - 1:
                neighbor_list.append((i - 1) * n_cols + (j + 1))
            if i < n_rows - 1 and j > 0:
                neighbor_list.append((i + 1) * n_cols + (j - 1))
            if i < n_rows - 1 and j < n_cols - 1:
                neighbor_list.append((i + 1) * n_cols + (j + 1))

            neighbors[current_idx] = neighbor_list

    # Create weights object with libpysal
    w = W(neighbors)

    # Row standardization
    w.transform = 'r'

    # Convert to numpy array
    w_matrix = w.full()[0]

    return w_matrix
