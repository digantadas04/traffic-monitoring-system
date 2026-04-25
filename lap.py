from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

__version__ = "0.5.12"


def lapjv(
    cost_matrix: np.ndarray,
    extend_cost: bool = True,
    cost_limit: float = np.inf,
    return_cost: bool = True,
):
    """
    Lightweight `lap.lapjv` compatibility shim built on SciPy.

    Ultralytics' ByteTrack integration only relies on the `(cost, x, y)` return
    shape, rectangular support, and the optional cost limit for unmatched rows.
    """

    matrix = np.asarray(cost_matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("cost_matrix must be a 2D array")

    row_count, col_count = matrix.shape
    x = np.full(row_count, -1, dtype=int)
    y = np.full(col_count, -1, dtype=int)

    if row_count == 0 or col_count == 0:
        return 0.0, x, y

    if not extend_cost and row_count != col_count:
        raise ValueError("extend_cost=False requires a square cost matrix")

    size = max(row_count, col_count) if extend_cost else row_count
    finite_limit = float(cost_limit) if cost_limit is not None else np.inf

    if np.isfinite(finite_limit):
        pad_value = finite_limit + 1e-6
    else:
        pad_value = float(matrix.max()) + 1.0 if matrix.size else 1.0

    padded = np.full((size, size), pad_value, dtype=float)
    padded[:row_count, :col_count] = matrix

    row_indices, col_indices = linear_sum_assignment(padded)

    total_cost = 0.0
    for row_index, col_index in zip(row_indices, col_indices):
        if row_index >= row_count or col_index >= col_count:
            continue

        cost = matrix[row_index, col_index]
        if np.isfinite(finite_limit) and cost > finite_limit:
            continue

        x[row_index] = col_index
        y[col_index] = row_index
        total_cost += float(cost)

    return total_cost, x, y
