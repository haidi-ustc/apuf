"""Low-rank spectral diagnostics for LECER environment matrices.

This is a research/diagnostic utility, not a replacement for the model's
learned factors. It computes truncated SVD and reports Frobenius residual,
spectral-tail prediction, parameter counts, and a tolerance-based rank.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class LowRankReport:
    rank: int
    full_parameters: int
    low_rank_parameters: int
    frobenius_residual: float
    spectral_tail: float
    relative_error: float


def truncated_svd(matrix: np.ndarray, rank: int):
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("matrix must be two-dimensional")
    m, n = matrix.shape
    max_rank = min(m, n)
    if not 0 <= rank <= max_rank:
        raise ValueError(f"rank must be in [0,{max_rank}]")
    u, singular, vt = np.linalg.svd(matrix, full_matrices=False)
    approx = (u[:, :rank] * singular[:rank]) @ vt[:rank, :]
    residual = float(np.linalg.norm(matrix - approx, ord="fro"))
    tail = float(np.sqrt(np.sum(singular[rank:] ** 2)))
    rel = residual / max(float(np.linalg.norm(matrix, ord="fro")), 1e-30)
    return approx, singular, LowRankReport(
        rank=rank,
        full_parameters=m*n,
        low_rank_parameters=rank*(m+n),
        frobenius_residual=residual,
        spectral_tail=tail,
        relative_error=rel,
    )


def select_rank(matrix: np.ndarray, relative_tolerance: float):
    if not 0.0 <= relative_tolerance:
        raise ValueError("relative_tolerance must be nonnegative")
    matrix = np.asarray(matrix, dtype=np.float64)
    singular = np.linalg.svd(matrix, compute_uv=False)
    total = float(np.linalg.norm(singular))
    if total == 0.0:
        return 0
    for rank in range(len(singular) + 1):
        tail = float(np.linalg.norm(singular[rank:]))
        if tail <= relative_tolerance * total:
            return rank
    return len(singular)


def analyze_ranks(matrix: np.ndarray, ranks):
    reports = []
    for rank in ranks:
        _, _, report = truncated_svd(matrix, int(rank))
        reports.append(report)
    return reports
