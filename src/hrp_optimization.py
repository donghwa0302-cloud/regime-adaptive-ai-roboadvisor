"""Hierarchical risk parity and a separate long-only Euclidean projection."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import linprog, minimize
from scipy.spatial.distance import squareform

MATRIX_TOL = 1e-12
WEIGHT_TOL = 1e-9


def symmetric_matrix(matrix):
    array = np.asarray(matrix, dtype=float)
    if (array.ndim != 2 or not len(array) or array.shape[0] != array.shape[1]
            or not np.isfinite(array).all() or not np.allclose(array, array.T, atol=MATRIX_TOL, rtol=0)):
        raise ValueError("Expected a finite, nonempty symmetric square matrix")
    return (array + array.T) * .5


def covariance_to_correlation(covariance):
    matrix = symmetric_matrix(covariance)
    if (matrix.diagonal() <= 0).any():
        raise ValueError("Variances must be positive")
    scale = np.sqrt(matrix.diagonal())
    correlation = matrix / scale[:, None] / scale[None, :]
    if np.max(np.abs(correlation)) > 1 + MATRIX_TOL:
        raise ValueError("Invalid correlation implied by covariance")
    correlation = np.clip((correlation + correlation.T) * .5, -1., 1.)
    np.fill_diagonal(correlation, 1.)
    return correlation


def correlation_to_distance(correlation):
    matrix = symmetric_matrix(correlation)
    if (np.max(np.abs(matrix)) > 1 + MATRIX_TOL
            or not np.allclose(matrix.diagonal(), 1., atol=MATRIX_TOL, rtol=0)):
        raise ValueError("Invalid correlation values or diagonal")
    distance = np.sqrt((1 - np.clip(matrix, -1., 1.)) * .5)
    np.fill_diagonal(distance, 0.)
    return distance


def build_hierarchical_clusters(distance_matrix, method="single"):
    distance = symmetric_matrix(distance_matrix)
    if (np.any(distance.diagonal() != 0) or distance.min() < 0 or distance.max() > 1):
        raise ValueError("Invalid correlation distance")
    return (linkage(squareform(distance, checks=True), method=method)
            if len(distance) > 1 else np.empty((0, 4)))


def get_quasi_diagonal_order(linkage_matrix):
    return leaves_list(linkage_matrix) if len(linkage_matrix) else np.array([0])


def inverse_variance_weights(covariance):
    inverse = 1. / np.diag(covariance)
    return inverse / inverse.sum()


def calculate_cluster_variance(covariance, cluster_tickers):
    subset = (covariance.loc[cluster_tickers, cluster_tickers].to_numpy(dtype=float)
              if isinstance(covariance, pd.DataFrame) else covariance[np.ix_(cluster_tickers, cluster_tickers)])
    w = inverse_variance_weights(subset)
    return float(w @ subset @ w)


@dataclass(frozen=True)
class HRPResult:
    weights: pd.Series
    correlation: np.ndarray
    distance: np.ndarray
    linkage_matrix: np.ndarray
    order: np.ndarray
    splits: list[dict]


def calculate_hrp_weights(covariance, linkage_method="single"):
    if isinstance(covariance, pd.DataFrame):
        if not covariance.index.equals(covariance.columns) or not covariance.index.is_unique:
            raise ValueError("Covariance ticker labels must match in order and be unique")
        labels = covariance.index
    else:
        labels = pd.RangeIndex(len(covariance))
    matrix = symmetric_matrix(covariance)
    correlation = covariance_to_correlation(matrix)
    if np.linalg.eigvalsh(matrix / np.max(np.diag(matrix))).min() < -MATRIX_TOL:
        raise ValueError("Covariance is not positive semidefinite")
    distance = correlation_to_distance(correlation)
    tree = build_hierarchical_clusters(distance, linkage_method)
    order = get_quasi_diagonal_order(tree)
    weights = np.ones(len(matrix))
    stack = [order]
    splits = []
    while stack:
        cluster = stack.pop()
        if len(cluster) == 1:
            continue
        left, right = np.split(cluster, [len(cluster) // 2])
        va = calculate_cluster_variance(matrix, left)
        vb = calculate_cluster_variance(matrix, right)
        if min(va, vb) < 0 or va + vb <= 0:
            raise ValueError("Cluster variance does not support risk allocation")
        alpha = vb / (va + vb)
        weights[left] *= alpha
        weights[right] *= 1. - alpha
        splits.append(dict(left_tickers=labels[left].tolist(), right_tickers=labels[right].tolist(),
                           left_variance=va, right_variance=vb, left_fraction=alpha, right_fraction=1.-alpha))
        stack.extend([right, left])
    if not validate_hrp_weights(weights):
        raise ValueError("Invalid standard HRP weights")
    return HRPResult(pd.Series(weights, index=labels), correlation, distance, tree, order, splits)


def validate_hrp_weights(weights, sectors=None, max_stock_weight=.10, max_sector_weight=.30):
    w = np.asarray(weights, dtype=float)
    if (w.ndim != 1 or not len(w) or not np.isfinite(w).all()
            or w.min() < -WEIGHT_TOL or abs(w.sum() - 1.) > WEIGHT_TOL):
        return False
    if sectors is None:
        return True
    groups = pd.Series(w).groupby(np.asarray(sectors)).sum()
    return w.max() <= max_stock_weight + WEIGHT_TOL and groups.max() <= max_sector_weight + WEIGHT_TOL


@dataclass(frozen=True)
class Projection:
    weights: np.ndarray | None
    status: str
    message: str
    objective: float | None = None
    maximum_violation: float | None = None


def project_hrp_weights(hrp_weights, sectors, max_stock_weight=.10, max_sector_weight=.30):
    target = np.asarray(hrp_weights, dtype=float)
    sectors = np.asarray(sectors)
    if not validate_hrp_weights(target) or len(sectors) != len(target) or pd.isna(sectors).any():
        raise ValueError("Invalid HRP weights or sector mapping")
    if not (0 < max_stock_weight <= 1. and 0 < max_sector_weight <= 1.):
        raise ValueError("Invalid weight caps")
    if validate_hrp_weights(target, sectors, max_stock_weight, max_sector_weight):
        return Projection(target.copy(), "UNCHANGED", "Standard HRP is already feasible", 0., 0.)
    groups = (np.unique(sectors)[:, None] == sectors[None, :]).astype(float)
    bounds = [(0., max_stock_weight)] * len(target)
    one = np.ones(len(target))
    feasibility = linprog(np.zeros(len(target)), A_ub=groups,
                          b_ub=np.full(len(groups), max_sector_weight), A_eq=one[None, :],
                          b_eq=[1.], bounds=bounds, method="highs")
    if not feasibility.success:
        return Projection(None, "INFEASIBLE" if feasibility.status == 2 else "SOLVER_FAILED", feasibility.message)
    def objective(w):
        return np.sum(np.square(w - target))
    solution = minimize(objective, feasibility.x, jac=lambda w: 2 * (w - target),
                        method="SLSQP", bounds=bounds,
                        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1., "jac": lambda w: one},
                                     {"type": "ineq", "fun": lambda w: max_sector_weight - groups @ w,
                                      "jac": lambda w: -groups}],
                        options={"ftol": 1e-13, "maxiter": 500})
    if not solution.success or not validate_hrp_weights(solution.x, sectors, max_stock_weight, max_sector_weight):
        return Projection(None, "SOLVER_FAILED", solution.message)
    w = solution.x
    violation = max(0., -w.min(), abs(w.sum() - 1.), w.max() - max_stock_weight,
                    (groups @ w).max() - max_sector_weight)
    return Projection(w, "PROJECTED", solution.message, float(objective(w)), float(violation))
