"""Reference Python-GA mirroring C++ GAOptimizer::run, scipy DE control, and sklearn estimators."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter, process_time
from typing import Any, Literal

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from .adapters import (
    FuzzyModelAdapter,
    build_openfll_mamdani_engine,
    make_mamdani_adapter,
    make_sugeno_adapter,
)
from .tasks import GeneBlock, make_track_a_spec, make_track_c_spec


PENALTY_LOSS = 1e12


@dataclass(frozen=True)
class GARunResult:
    """Measured (or projected on timeout) outcome of a single GA run."""

    best_genes: np.ndarray
    best_loss: float
    loss_history: list[float]
    wall_time_s: float
    cpu_time_s: float
    n_evals: int
    param_update_s: float
    inference_s: float
    ga_ops_s: float
    status: Literal["completed", "projected"]
    projected_wall_time_s: float
    ms_per_eval: float


def repair_genes(
    genes: np.ndarray,
    bounds: list[tuple[float, float]],
    blocks: list[GeneBlock],
) -> None:
    """In-place gene repair matching C++ OFLL::Linear::GAOptimizer::repair."""
    for i, (lo, hi) in enumerate(bounds):
        if genes[i] < lo:
            genes[i] = lo
        elif genes[i] > hi:
            genes[i] = hi

    for block in blocks:
        if block.mf_type == "gaussian" and block.count == 2:
            idx = block.offset + 1
            lo, hi = bounds[idx]
            min_sigma = max(lo, 1e-9)
            max_sigma = max(min_sigma, hi)
            if genes[idx] < min_sigma:
                genes[idx] = min_sigma
            elif genes[idx] > max_sigma:
                genes[idx] = max_sigma
        elif block.mf_type == "triangular" and block.count == 3:
            off = block.offset
            b0, b1, b2 = bounds[off], bounds[off + 1], bounds[off + 2]
            l0 = b0[0]
            l1 = max(l0, b1[0])
            l2 = max(l1, b2[0])
            u2 = b2[1]
            u1 = min(u2, b1[1])
            u0 = min(u1, b0[1])
            vals = sorted((float(genes[off]), float(genes[off + 1]), float(genes[off + 2])))
            a = min(max(vals[0], l0), u0)
            b = min(max(vals[1], l1), u1)
            c = min(max(vals[2], l2), u2)
            if b < a:
                b = a
            if c < b:
                c = b
            # Prevent zero-width triangular MF collapsing centroid integration.
            if c - a < 1e-3:
                if c + 1e-3 <= u2:
                    c = a + 1e-3
                elif a - 1e-3 >= l0:
                    a = c - 1e-3
                if b < a:
                    b = a
                if b > c:
                    b = c
            genes[off] = a
            genes[off + 1] = b
            genes[off + 2] = c


def _evaluate_individual(
    genes: np.ndarray,
    adapter: FuzzyModelAdapter,
    X: np.ndarray,
    y: np.ndarray,
    loss: str,
) -> tuple[float, float, float]:
    t0 = perf_counter()
    adapter.set_genes(genes)
    t1 = perf_counter()
    pred = adapter.predict(X)
    t2 = perf_counter()
    if pred.shape != y.shape or not np.isfinite(pred).all():
        return PENALTY_LOSS, t1 - t0, t2 - t1
    diff = pred - y
    if loss == "mae":
        val = float(np.mean(np.abs(diff)))
    else:
        val = float(np.mean(diff * diff))
        if loss == "rmse":
            val = float(np.sqrt(val))
    if not np.isfinite(val):
        val = PENALTY_LOSS
    return val, t1 - t0, t2 - t1


def estimate_expected_evals(
    population_size: int,
    generations: int,
    crossover_rate: float,
    mutation_rate: float,
    n_params: int,
    elitism_count: int = 2,
) -> int:
    """Analytical expected fitness evaluations matching C++ GA skipping."""
    p_skip = (1.0 - crossover_rate) * ((1.0 - mutation_rate) ** max(1, n_params))
    per_gen = (population_size - elitism_count) * (1.0 - p_skip)
    return int(round(population_size + generations * per_gen))


def run_python_ga(
    adapter: FuzzyModelAdapter,
    X: np.ndarray,
    y: np.ndarray,
    *,
    population_size: int = 24,
    generations: int = 40,
    crossover_rate: float = 0.8,
    mutation_rate: float = 0.15,
    mutation_sigma: float = 0.1,
    tournament_size: int = 3,
    elitism_count: int = 2,
    loss: str = "mse",
    seed: int = 42,
    time_budget_s: float | None = None,
) -> GARunResult:
    """Run Python real-coded GA matching OFLL::Linear::GAOptimizer::run."""
    wall_start = perf_counter()
    cpu_start = process_time()
    rng = np.random.default_rng(seed)

    bounds = adapter.bounds()
    blocks = adapter.gene_blocks()
    initial = adapter.initial_genes()
    D = len(bounds)
    lowers = np.asarray([b[0] for b in bounds], dtype=np.float64)
    uppers = np.asarray([b[1] for b in bounds], dtype=np.float64)
    spans = uppers - lowers

    param_update_s = 0.0
    inference_s = 0.0
    n_evals = 0
    expected_evals = estimate_expected_evals(
        population_size, generations, crossover_rate, mutation_rate, D, elitism_count
    )

    def _should_abort() -> bool:
        if time_budget_s is None or n_evals < 10:
            return False
        elapsed = perf_counter() - wall_start
        if elapsed > time_budget_s:
            return True
        if n_evals >= population_size:
            projected = (elapsed / n_evals) * expected_evals
            if projected > 2.5 * time_budget_s:
                return True
        return False

    pop_genes = np.empty((population_size, D), dtype=np.float64)
    pop_fitness = np.full(population_size, PENALTY_LOSS, dtype=np.float64)

    pop_genes[0] = initial
    repair_genes(pop_genes[0], bounds, blocks)
    fit0, du, di = _evaluate_individual(pop_genes[0], adapter, X, y, loss)
    pop_fitness[0] = fit0
    param_update_s += du
    inference_s += di
    n_evals += 1

    aborted = False
    for i in range(1, population_size):
        pop_genes[i] = rng.uniform(lowers, uppers)
        repair_genes(pop_genes[i], bounds, blocks)
        fit_i, du, di = _evaluate_individual(pop_genes[i], adapter, X, y, loss)
        pop_fitness[i] = fit_i
        param_update_s += du
        inference_s += di
        n_evals += 1
        if _should_abort():
            aborted = True
            break

    loss_history: list[float] = []
    if not aborted:
        next_genes = np.empty_like(pop_genes)
        next_fitness = np.empty_like(pop_fitness)
        elitism = min(elitism_count, population_size)
        k = max(1, tournament_size)

        for _gen in range(generations):
            order = np.argsort(pop_fitness, kind="mergesort")
            pop_genes = pop_genes[order]
            pop_fitness = pop_fitness[order]
            loss_history.append(float(pop_fitness[0]))

            next_genes[:elitism] = pop_genes[:elitism]
            next_fitness[:elitism] = pop_fitness[:elitism]

            child_idx = elitism
            while child_idx < population_size:
                cands1 = rng.integers(0, population_size, size=k)
                p1 = int(cands1[int(np.argmin(pop_fitness[cands1]))])
                cands2 = rng.integers(0, population_size, size=k)
                p2 = int(cands2[int(np.argmin(pop_fitness[cands2]))])

                has_c2 = child_idx + 1 < population_size
                will_cross = bool(rng.random() < crossover_rate)
                if will_cross:
                    a1 = rng.uniform(-0.1, 1.1, size=D)
                    next_genes[child_idx] = a1 * pop_genes[p1] + (1.0 - a1) * pop_genes[p2]
                    if has_c2:
                        a2 = rng.uniform(-0.1, 1.1, size=D)
                        next_genes[child_idx + 1] = (1.0 - a2) * pop_genes[p1] + a2 * pop_genes[p2]
                else:
                    next_genes[child_idx] = pop_genes[p1]
                    if has_c2:
                        next_genes[child_idx + 1] = pop_genes[p2]

                mut_mask1 = rng.random(D) < mutation_rate
                c1_mut = bool(mut_mask1.any())
                if c1_mut:
                    next_genes[child_idx, mut_mask1] += (
                        rng.normal(0.0, 1.0, size=int(mut_mask1.sum()))
                        * mutation_sigma
                        * spans[mut_mask1]
                    )
                if not will_cross and not c1_mut:
                    next_fitness[child_idx] = pop_fitness[p1]
                else:
                    repair_genes(next_genes[child_idx], bounds, blocks)
                    fit_c1, du, di = _evaluate_individual(next_genes[child_idx], adapter, X, y, loss)
                    next_fitness[child_idx] = fit_c1
                    param_update_s += du
                    inference_s += di
                    n_evals += 1
                child_idx += 1

                if has_c2:
                    if _should_abort():
                        aborted = True
                        break
                    mut_mask2 = rng.random(D) < mutation_rate
                    c2_mut = bool(mut_mask2.any())
                    if c2_mut:
                        next_genes[child_idx, mut_mask2] += (
                            rng.normal(0.0, 1.0, size=int(mut_mask2.sum()))
                            * mutation_sigma
                            * spans[mut_mask2]
                        )
                    if not will_cross and not c2_mut:
                        next_fitness[child_idx] = pop_fitness[p2]
                    else:
                        repair_genes(next_genes[child_idx], bounds, blocks)
                        fit_c2, du, di = _evaluate_individual(next_genes[child_idx], adapter, X, y, loss)
                        next_fitness[child_idx] = fit_c2
                        param_update_s += du
                        inference_s += di
                        n_evals += 1
                    child_idx += 1

                if _should_abort():
                    aborted = True
                    break

            if aborted:
                break
            pop_genes, next_genes = next_genes, pop_genes
            pop_fitness, next_fitness = next_fitness, pop_fitness

    best_idx = int(np.argmin(pop_fitness))
    best_genes = pop_genes[best_idx].copy()
    best_loss = float(pop_fitness[best_idx])
    if not aborted and loss_history and best_loss < loss_history[-1]:
        loss_history[-1] = best_loss

    adapter.set_genes(best_genes)
    wall_s = perf_counter() - wall_start
    cpu_s = process_time() - cpu_start
    ms_per_eval = (wall_s * 1000.0) / max(1, n_evals)
    projected_wall = (wall_s / max(1, n_evals)) * expected_evals if aborted else wall_s
    ga_ops_s = max(0.0, wall_s - param_update_s - inference_s)
    return GARunResult(
        best_genes=best_genes,
        best_loss=best_loss,
        loss_history=loss_history,
        wall_time_s=wall_s,
        cpu_time_s=cpu_s,
        n_evals=n_evals,
        param_update_s=param_update_s,
        inference_s=inference_s,
        ga_ops_s=ga_ops_s,
        status="projected" if aborted else "completed",
        projected_wall_time_s=projected_wall,
        ms_per_eval=ms_per_eval,
    )


def run_scipy_de(
    adapter: FuzzyModelAdapter,
    X: np.ndarray,
    y: np.ndarray,
    *,
    population_size: int = 24,
    generations: int = 30,
    seed: int = 42,
    time_budget_s: float | None = None,
) -> GARunResult:
    """Control optimizer using scipy.optimize.differential_evolution."""
    from scipy.optimize import differential_evolution

    wall_start = perf_counter()
    cpu_start = process_time()
    bounds = adapter.bounds()
    blocks = adapter.gene_blocks()
    initial = adapter.initial_genes()
    D = len(bounds)
    # Match total evaluation budget of GA roughly: (pop - 2) * gens + pop
    expected_evals = estimate_expected_evals(population_size, generations, 0.8, 0.15, D, 2)
    popsize_mult = max(1, round(population_size / max(1, D)))
    maxiter = max(1, round(expected_evals / max(1, popsize_mult * D)) - 1)

    stats = {"n_evals": 0, "param_update_s": 0.0, "inference_s": 0.0, "aborted": False}

    class _BudgetExceeded(Exception):
        pass

    def _objective(vec: np.ndarray) -> float:
        g = np.array(vec, dtype=np.float64, copy=True)
        repair_genes(g, bounds, blocks)
        val, du, di = _evaluate_individual(g, adapter, X, y, "mse")
        stats["n_evals"] += 1
        stats["param_update_s"] += du
        stats["inference_s"] += di
        if time_budget_s is not None and stats["n_evals"] >= 10:
            elapsed = perf_counter() - wall_start
            if elapsed > time_budget_s or (elapsed / stats["n_evals"]) * expected_evals > 2.5 * time_budget_s:
                stats["aborted"] = True
                raise _BudgetExceeded()
        return val

    try:
        res = differential_evolution(
            _objective,
            bounds=bounds,
            maxiter=maxiter,
            popsize=popsize_mult,
            seed=seed,
            polish=False,
            updating="immediate",
            workers=1,
            x0=initial,
            tol=0.0,
            atol=0.0,
        )
        best_genes = np.array(res.x, dtype=np.float64, copy=True)
        repair_genes(best_genes, bounds, blocks)
        best_loss = float(res.fun)
    except _BudgetExceeded:
        best_genes = initial.copy()
        best_loss = PENALTY_LOSS

    adapter.set_genes(best_genes)
    wall_s = perf_counter() - wall_start
    cpu_s = process_time() - cpu_start
    n_evals = max(1, stats["n_evals"])
    projected = (wall_s / n_evals) * expected_evals if stats["aborted"] else wall_s
    return GARunResult(
        best_genes=best_genes,
        best_loss=best_loss,
        loss_history=[best_loss],
        wall_time_s=wall_s,
        cpu_time_s=cpu_s,
        n_evals=stats["n_evals"],
        param_update_s=stats["param_update_s"],
        inference_s=stats["inference_s"],
        ga_ops_s=max(0.0, wall_s - stats["param_update_s"] - stats["inference_s"]),
        status="projected" if stats["aborted"] else "completed",
        projected_wall_time_s=projected,
        ms_per_eval=(wall_s * 1000.0) / n_evals,
    )


# ---------------------------------------------------------------------------
# Scikit-learn compatible estimators for E3 / E4 / E5
# ---------------------------------------------------------------------------


class OpenFllSugenoCVEstimator(RegressorMixin, BaseEstimator):
    """Sklearn estimator wrapping OpenFLL native SugenoEngine.fit_ga for Track A."""

    def __init__(
        self,
        *,
        terms_per_input: int = 3,
        t_norm: Literal["prod_and", "min"] = "prod_and",
        population_size: int = 24,
        generations: int = 40,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.15,
        mutation_sigma: float = 0.1,
        random_state: int = 42,
    ) -> None:
        self.terms_per_input = terms_per_input
        self.t_norm = t_norm
        self.population_size = population_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.mutation_sigma = mutation_sigma
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> OpenFllSugenoCVEstimator:
        from openfll.sklearn import SugenoGARegressor, SugenoModelSpec

        X_arr, y_arr = check_X_y(X, y, dtype=np.float64, multi_output=False)
        spec_def = make_track_a_spec(
            terms_per_input=self.terms_per_input,
            t_norm=self.t_norm,
            init_consequent=float(np.mean(y_arr)),
        )
        sklearn_spec = SugenoModelSpec(
            inputs={
                var: [(name, "gaussian", [c, s]) for name, c, s in terms]
                for var, terms in spec_def.input_terms.items()
            },
            rules=[
                (
                    [(spec_def.input_names[0], t1), (spec_def.input_names[1], t2)],
                    [(spec_def.output_name, cname)],
                    self.t_norm,
                )
                for t1, t2, cname in spec_def.rules
            ],
            default_t_norm=self.t_norm,
            output_name=spec_def.output_name,
        )
        est = SugenoGARegressor(
            sklearn_spec,
            mf_bounds=spec_def.mf_bounds,
            population_size=self.population_size,
            generations=self.generations,
            crossover_rate=self.crossover_rate,
            mutation_rate=self.mutation_rate,
            mutation_sigma=self.mutation_sigma,
            random_state=self.random_state,
        ).fit(X_arr, y_arr)
        self.inner_ = est
        self.loss_history_ = est.loss_history_
        self.n_features_in_ = X_arr.shape[1]
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "inner_")
        return self.inner_.predict(check_array(X, dtype=np.float64))


class OpenFllMamdaniCVEstimator(RegressorMixin, BaseEstimator):
    """Sklearn estimator wrapping OpenFLL native MamdaniEngine.fit_ga for Track C."""

    def __init__(
        self,
        *,
        population_size: int = 20,
        generations: int = 25,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.15,
        mutation_sigma: float = 0.1,
        random_state: int = 42,
    ) -> None:
        self.population_size = population_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.mutation_sigma = mutation_sigma
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> OpenFllMamdaniCVEstimator:
        X_arr, y_arr = check_X_y(X, y, dtype=np.float64, multi_output=False)
        spec = make_track_c_spec()
        engine = build_openfll_mamdani_engine(spec)
        self.loss_history_ = engine.fit_ga(
            X_arr,
            y_arr,
            input_names=list(spec.input_names),
            population_size=self.population_size,
            generations=self.generations,
            crossover_rate=self.crossover_rate,
            mutation_rate=self.mutation_rate,
            mutation_sigma=self.mutation_sigma,
            seed=self.random_state,
        )
        self.engine_ = engine
        self.input_names_ = list(spec.input_names)
        self.n_features_in_ = X_arr.shape[1]
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "engine_")
        X_arr = check_array(X, dtype=np.float64)
        return np.asarray(
            self.engine_.predict_batch(X_arr, input_names=self.input_names_),
            dtype=np.float64,
        )


class AdapterGARegressor(RegressorMixin, BaseEstimator):
    """Sklearn estimator running Python GA (or scipy DE) over any library adapter."""

    def __init__(
        self,
        *,
        backend: str = "numpy_vec",
        track: Literal["sugeno", "mamdani"] = "sugeno",
        terms_per_input: int = 3,
        t_norm: Literal["prod_and", "min"] = "prod_and",
        optimizer: Literal["python_ga", "scipy_de"] = "python_ga",
        population_size: int = 24,
        generations: int = 40,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.15,
        mutation_sigma: float = 0.1,
        random_state: int = 42,
    ) -> None:
        self.backend = backend
        self.track = track
        self.terms_per_input = terms_per_input
        self.t_norm = t_norm
        self.optimizer = optimizer
        self.population_size = population_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.mutation_sigma = mutation_sigma
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> AdapterGARegressor:
        X_arr, y_arr = check_X_y(X, y, dtype=np.float64, multi_output=False)
        if self.track == "sugeno":
            spec = make_track_a_spec(
                terms_per_input=self.terms_per_input,
                t_norm=self.t_norm,
                init_consequent=float(np.mean(y_arr)),
            )
            adapter = make_sugeno_adapter(self.backend, spec)
        else:
            spec_m = make_track_c_spec()
            adapter = make_mamdani_adapter(self.backend, spec_m)

        if self.optimizer == "scipy_de":
            result = run_scipy_de(
                adapter,
                X_arr,
                y_arr,
                population_size=self.population_size,
                generations=self.generations,
                seed=self.random_state,
            )
        else:
            result = run_python_ga(
                adapter,
                X_arr,
                y_arr,
                population_size=self.population_size,
                generations=self.generations,
                crossover_rate=self.crossover_rate,
                mutation_rate=self.mutation_rate,
                mutation_sigma=self.mutation_sigma,
                seed=self.random_state,
            )
        self.adapter_ = adapter
        self.result_ = result
        self.loss_history_ = result.loss_history
        self.n_features_in_ = X_arr.shape[1]
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "adapter_")
        return self.adapter_.predict(check_array(X, dtype=np.float64))
