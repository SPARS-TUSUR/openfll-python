"""Task specifications, synthetic datasets, and gene layouts for Track A and Track C."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class GeneBlock:
    """Contiguous parameter block matching OpenFLL GAOptimizer::GeneBlock."""

    variable: str
    term_name: str
    mf_type: Literal["gaussian", "constant", "triangular"]
    offset: int
    count: int


@dataclass(frozen=True)
class SugenoTaskSpec:
    """Specification for Track A (2D Sugeno 0-order grid partition)."""

    terms_per_input: int
    t_norm: Literal["prod_and", "min"]
    input_names: tuple[str, str]
    output_name: str
    input_terms: dict[str, list[tuple[str, float, float]]]
    output_terms: list[tuple[str, float]]
    rules: list[tuple[str, str, str]]
    mf_bounds: dict[tuple[str, str], list[tuple[float, float]]]
    gene_blocks: list[GeneBlock]
    initial_genes: np.ndarray
    flat_bounds: list[tuple[float, float]]

    @property
    def n_rules(self) -> int:
        return len(self.rules)

    @property
    def n_params(self) -> int:
        return len(self.initial_genes)


@dataclass(frozen=True)
class MamdaniTaskSpec:
    """Specification for Track C (2D Mamdani centroid approximation)."""

    input_names: tuple[str, str]
    output_name: str
    output_range: tuple[float, float]
    integration_step: float
    grid_points: int
    input_terms: dict[str, list[tuple[str, float, float]]]
    output_terms: list[tuple[str, float, float, float]]
    rules: list[tuple[str, str, str]]
    mf_bounds: dict[tuple[str, str], list[tuple[float, float]]]
    gene_blocks: list[GeneBlock]
    initial_genes: np.ndarray
    flat_bounds: list[tuple[float, float]]

    @property
    def n_rules(self) -> int:
        return len(self.rules)

    @property
    def n_params(self) -> int:
        return len(self.initial_genes)


def target_surface_2d(X: np.ndarray) -> np.ndarray:
    """Smooth nonlinear 2D benchmark surface with off-center transitions."""
    return 1.5 * np.tanh(3.0 * (X[:, 0] - 0.35)) + 1.0 * np.tanh(3.0 * (X[:, 1] + 0.30))


def make_track_a_data(
    n_samples: int,
    *,
    seed: int = 42,
    noise_std: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate uniform 2D samples on [-1, 1]^2 for Track A / Track C."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, size=(n_samples, 2)).astype(np.float64)
    y = target_surface_2d(X)
    if noise_std > 0.0:
        y = y + rng.normal(0.0, noise_std, size=n_samples)
    return X, np.asarray(y, dtype=np.float64)


def make_track_a_spec(
    *,
    terms_per_input: int = 3,
    t_norm: Literal["prod_and", "min"] = "prod_and",
    init_consequent: float = 0.0,
) -> SugenoTaskSpec:
    """Build Track A 2D Sugeno 0-order grid specification.

    Initial centers are placed uniformly in [-0.7, 0.7] with sigma=0.6 and
    consequents at `init_consequent`, leaving clear room for GA improvement.
    """
    if terms_per_input < 2:
        raise ValueError("terms_per_input must be at least 2")
    input_names = ("x1", "x2")
    output_name = "y"
    centers = np.linspace(-0.7, 0.7, terms_per_input, dtype=np.float64)
    sigma = 0.6

    input_terms: dict[str, list[tuple[str, float, float]]] = {}
    mf_bounds: dict[tuple[str, str], list[tuple[float, float]]] = {}
    gene_blocks: list[GeneBlock] = []
    genes: list[float] = []
    flat_bounds: list[tuple[float, float]] = []

    for var in input_names:
        terms: list[tuple[str, float, float]] = []
        for idx, center in enumerate(centers):
            tname = f"{var}_t{idx}"
            c_val = float(center)
            terms.append((tname, c_val, sigma))
            bounds = [(-1.5, 1.5), (0.15, 1.5)]
            mf_bounds[(var, tname)] = bounds
            gene_blocks.append(GeneBlock(var, tname, "gaussian", len(genes), 2))
            genes.extend([c_val, sigma])
            flat_bounds.extend(bounds)
        input_terms[var] = terms

    output_terms: list[tuple[str, float]] = []
    rules: list[tuple[str, str, str]] = []
    for i in range(terms_per_input):
        for j in range(terms_per_input):
            t1 = f"x1_t{i}"
            t2 = f"x2_t{j}"
            cname = f"r_{i}_{j}"
            c_val = float(init_consequent)
            output_terms.append((cname, c_val))
            rules.append((t1, t2, cname))
            bounds = [(-4.0, 4.0)]
            mf_bounds[(output_name, cname)] = bounds
            gene_blocks.append(GeneBlock(output_name, cname, "constant", len(genes), 1))
            genes.append(c_val)
            flat_bounds.extend(bounds)

    return SugenoTaskSpec(
        terms_per_input=terms_per_input,
        t_norm=t_norm,
        input_names=input_names,
        output_name=output_name,
        input_terms=input_terms,
        output_terms=output_terms,
        rules=rules,
        mf_bounds=mf_bounds,
        gene_blocks=gene_blocks,
        initial_genes=np.asarray(genes, dtype=np.float64),
        flat_bounds=flat_bounds,
    )


def make_track_c_spec() -> MamdaniTaskSpec:
    """Build Track C 2D Mamdani centroid specification (9 rules, 21 parameters)."""
    input_names = ("x1", "x2")
    output_name = "y"
    output_range = (-3.0, 3.0)
    integration_step = 0.06
    grid_points = 101

    centers = (-0.6, 0.0, 0.6)
    sigma = 0.55

    input_terms: dict[str, list[tuple[str, float, float]]] = {}
    mf_bounds: dict[tuple[str, str], list[tuple[float, float]]] = {}
    gene_blocks: list[GeneBlock] = []
    genes: list[float] = []
    flat_bounds: list[tuple[float, float]] = []

    for var in input_names:
        terms: list[tuple[str, float, float]] = []
        for idx, center in enumerate(centers):
            tname = f"{var}_t{idx}"
            terms.append((tname, center, sigma))
            bounds = [(-1.2, 1.2), (0.2, 1.2)]
            mf_bounds[(var, tname)] = bounds
            gene_blocks.append(GeneBlock(var, tname, "gaussian", len(genes), 2))
            genes.extend([center, sigma])
            flat_bounds.extend(bounds)
        input_terms[var] = terms

    output_specs = [
        ("low", -3.0, -2.0, -0.2, [(-3.0, -2.0), (-2.8, -0.8), (-1.5, 0.5)]),
        ("mid", -1.4, 0.0, 1.4, [(-2.5, -0.3), (-1.0, 1.0), (0.3, 2.5)]),
        ("high", 0.2, 2.0, 3.0, [(-0.5, 1.5), (0.8, 2.8), (2.0, 3.0)]),
    ]
    output_terms: list[tuple[str, float, float, float]] = []
    for name, a, b, c, bounds in output_specs:
        output_terms.append((name, a, b, c))
        mf_bounds[(output_name, name)] = bounds
        gene_blocks.append(GeneBlock(output_name, name, "triangular", len(genes), 3))
        genes.extend([a, b, c])
        flat_bounds.extend(bounds)

    rules: list[tuple[str, str, str]] = []
    for i in range(3):
        for j in range(3):
            s = i + j
            out_term = "low" if s <= 1 else ("mid" if s == 2 else "high")
            rules.append((f"x1_t{i}", f"x2_t{j}", out_term))

    return MamdaniTaskSpec(
        input_names=input_names,
        output_name=output_name,
        output_range=output_range,
        integration_step=integration_step,
        grid_points=grid_points,
        input_terms=input_terms,
        output_terms=output_terms,
        rules=rules,
        mf_bounds=mf_bounds,
        gene_blocks=gene_blocks,
        initial_genes=np.asarray(genes, dtype=np.float64),
        flat_bounds=flat_bounds,
    )
