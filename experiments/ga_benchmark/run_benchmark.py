"""Cross-library GA hyperparameter-optimization benchmark (Series E1-E5)."""
from __future__ import annotations

import os

# Fix single-threaded BLAS/OpenMP before importing NumPy/SciPy for fair 1-thread timings.
for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import argparse
import csv
import json
import platform
from importlib.metadata import version as pkg_version
from pathlib import Path
from time import perf_counter, process_time
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV

from .adapters import (
    build_openfll_mamdani_engine,
    build_openfll_sugeno_engine,
    make_mamdani_adapter,
    make_sugeno_adapter,
)
from .python_ga import (
    AdapterGARegressor,
    OpenFllMamdaniCVEstimator,
    OpenFllSugenoCVEstimator,
    estimate_expected_evals,
    run_python_ga,
    run_scipy_de,
)
from .tasks import make_track_a_data, make_track_a_spec, make_track_c_spec


SUGENO_BACKENDS = (
    "openfll_cpp_ga",
    "openfll_pyga_batch",
    "numpy_vec",
    "pyfuzzylite",
    "simpful",
    "fuzzylab",
)

MAMDANI_BACKENDS = (
    "openfll_mamdani_cpp_ga",
    "scikit_fuzzy",
    "pyfuzzylite_mamdani",
    "fuzzylab_mamdani",
)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if not np.isfinite(y_pred).all():
        return float("nan")
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if not np.isfinite(y_pred).all():
        return float("nan")
    return float(r2_score(y_true, y_pred))


def _fit_single_sugeno(
    backend: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    terms_per_input: int,
    t_norm: str,
    population_size: int,
    generations: int,
    seed: int,
    time_budget_s: float | None,
) -> dict[str, Any]:
    spec = make_track_a_spec(
        terms_per_input=terms_per_input,
        t_norm=t_norm,  # type: ignore[arg-type]
        init_consequent=float(np.mean(y_train)),
    )
    if backend == "openfll_cpp_ga":
        t0 = perf_counter()
        c0 = process_time()
        engine = build_openfll_sugeno_engine(spec)
        init_pred = np.asarray(engine.predict_batch(X_train, input_names=list(spec.input_names)), dtype=np.float64)
        init_rmse = _rmse(y_train, init_pred)
        t_fit0 = perf_counter()
        c_fit0 = process_time()
        hist = engine.fit_ga(
            X_train,
            y_train,
            input_names=list(spec.input_names),
            population_size=population_size,
            generations=generations,
            seed=seed,
        )
        wall_s = perf_counter() - t_fit0
        cpu_s = process_time() - c_fit0
        train_pred = np.asarray(engine.predict_batch(X_train, input_names=list(spec.input_names)), dtype=np.float64)
        test_pred = np.asarray(engine.predict_batch(X_test, input_names=list(spec.input_names)), dtype=np.float64)
        n_evals = estimate_expected_evals(population_size, generations, 0.8, 0.15, spec.n_params, 2)
        return dict(
            backend=backend,
            status="completed",
            wall_time_s=wall_s,
            projected_wall_time_s=wall_s,
            cpu_time_s=cpu_s,
            n_evals=n_evals,
            ms_per_eval=(wall_s * 1000.0) / n_evals,
            evals_per_sec=n_evals / wall_s,
            param_update_s=float("nan"),
            inference_s=float("nan"),
            ga_ops_s=float("nan"),
            initial_train_rmse=init_rmse,
            final_train_rmse=_rmse(y_train, train_pred),
            test_rmse=_rmse(y_test, test_pred),
            test_r2=_r2(y_test, test_pred),
            final_loss=float(hist[-1]),
            total_with_build_s=perf_counter() - t0,
            total_cpu_s=process_time() - c0,
        )

    adapter = make_sugeno_adapter(backend, spec)
    init_rmse = _rmse(y_train, adapter.predict(X_train))
    res = run_python_ga(
        adapter,
        X_train,
        y_train,
        population_size=population_size,
        generations=generations,
        seed=seed,
        time_budget_s=time_budget_s,
    )
    if res.status == "completed":
        train_rmse = _rmse(y_train, adapter.predict(X_train))
        test_pred = adapter.predict(X_test)
        test_rmse = _rmse(y_test, test_pred)
        test_r2 = _r2(y_test, test_pred)
    else:
        train_rmse = float("nan")
        test_rmse = float("nan")
        test_r2 = float("nan")
    return dict(
        backend=backend,
        status=res.status,
        wall_time_s=res.wall_time_s,
        projected_wall_time_s=res.projected_wall_time_s,
        cpu_time_s=res.cpu_time_s,
        n_evals=res.n_evals,
        ms_per_eval=res.ms_per_eval,
        evals_per_sec=res.n_evals / max(res.wall_time_s, 1e-12),
        param_update_s=res.param_update_s,
        inference_s=res.inference_s,
        ga_ops_s=res.ga_ops_s,
        initial_train_rmse=init_rmse,
        final_train_rmse=train_rmse,
        test_rmse=test_rmse,
        test_r2=test_r2,
        final_loss=res.best_loss,
        total_with_build_s=res.wall_time_s,
        total_cpu_s=res.cpu_time_s,
    )


def _fit_single_mamdani(
    backend: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    population_size: int,
    generations: int,
    seed: int,
    time_budget_s: float | None,
) -> dict[str, Any]:
    spec = make_track_c_spec()
    if backend == "openfll_mamdani_cpp_ga":
        engine = build_openfll_mamdani_engine(spec)
        init_pred = np.asarray(engine.predict_batch(X_train, input_names=list(spec.input_names)), dtype=np.float64)
        init_rmse = _rmse(y_train, init_pred)
        t0 = perf_counter()
        c0 = process_time()
        hist = engine.fit_ga(
            X_train,
            y_train,
            input_names=list(spec.input_names),
            population_size=population_size,
            generations=generations,
            seed=seed,
        )
        wall_s = perf_counter() - t0
        cpu_s = process_time() - c0
        train_pred = np.asarray(engine.predict_batch(X_train, input_names=list(spec.input_names)), dtype=np.float64)
        test_pred = np.asarray(engine.predict_batch(X_test, input_names=list(spec.input_names)), dtype=np.float64)
        n_evals = estimate_expected_evals(population_size, generations, 0.8, 0.15, spec.n_params, 2)
        return dict(
            backend=backend,
            status="completed",
            wall_time_s=wall_s,
            projected_wall_time_s=wall_s,
            cpu_time_s=cpu_s,
            n_evals=n_evals,
            ms_per_eval=(wall_s * 1000.0) / n_evals,
            evals_per_sec=n_evals / wall_s,
            param_update_s=float("nan"),
            inference_s=float("nan"),
            ga_ops_s=float("nan"),
            initial_train_rmse=init_rmse,
            final_train_rmse=_rmse(y_train, train_pred),
            test_rmse=_rmse(y_test, test_pred),
            test_r2=_r2(y_test, test_pred),
            final_loss=float(hist[-1]),
        )

    adapter = make_mamdani_adapter(backend, spec)
    init_rmse = _rmse(y_train, adapter.predict(X_train))
    res = run_python_ga(
        adapter,
        X_train,
        y_train,
        population_size=population_size,
        generations=generations,
        seed=seed,
        time_budget_s=time_budget_s,
    )
    if res.status == "completed":
        train_rmse = _rmse(y_train, adapter.predict(X_train))
        test_pred = adapter.predict(X_test)
        test_rmse = _rmse(y_test, test_pred)
        test_r2 = _r2(y_test, test_pred)
    else:
        train_rmse = float("nan")
        test_rmse = float("nan")
        test_r2 = float("nan")
    return dict(
        backend=backend,
        status=res.status,
        wall_time_s=res.wall_time_s,
        projected_wall_time_s=res.projected_wall_time_s,
        cpu_time_s=res.cpu_time_s,
        n_evals=res.n_evals,
        ms_per_eval=res.ms_per_eval,
        evals_per_sec=res.n_evals / max(res.wall_time_s, 1e-12),
        param_update_s=res.param_update_s,
        inference_s=res.inference_s,
        ga_ops_s=res.ga_ops_s,
        initial_train_rmse=init_rmse,
        final_train_rmse=train_rmse,
        test_rmse=test_rmse,
        test_r2=test_r2,
        final_loss=res.best_loss,
    )


def run_parity(output_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    X, _ = make_track_a_data(100, seed=101, noise_std=0.0)

    for t_norm in ("prod_and", "min"):
        spec = make_track_a_spec(terms_per_input=3, t_norm=t_norm, init_consequent=0.5)
        rng = np.random.default_rng(7)
        perturbed = spec.initial_genes.copy()
        for i, (lo, hi) in enumerate(spec.flat_bounds):
            perturbed[i] = float(np.clip(perturbed[i] + rng.normal(0.0, 0.15), lo + 0.05, hi - 0.05))
        ref_eng = build_openfll_sugeno_engine(spec, perturbed)
        ref_pred = np.asarray(ref_eng.predict_batch(X, input_names=list(spec.input_names)), dtype=np.float64)
        for backend in ("openfll_pyga_batch", "numpy_vec", "pyfuzzylite", "simpful", "fuzzylab"):
            adapter = make_sugeno_adapter(backend, spec)
            adapter.set_genes(perturbed)
            pred = adapter.predict(X)
            max_abs = float(np.max(np.abs(pred - ref_pred)))
            rmse_diff = _rmse(ref_pred, pred)
            assert max_abs <= 1e-10, f"Sugeno parity failure ({backend}, {t_norm}): {max_abs}"
            rows.append(
                dict(
                    track="sugeno",
                    t_norm=t_norm,
                    backend=backend,
                    n_points=len(X),
                    max_abs_diff=max_abs,
                    rmse_diff=rmse_diff,
                )
            )

    spec_m = make_track_c_spec()
    ref_m = build_openfll_mamdani_engine(spec_m)
    ref_m_pred = np.asarray(ref_m.predict_batch(X[:50], input_names=list(spec_m.input_names)), dtype=np.float64)
    for backend, tol in (("pyfuzzylite_mamdani", 1e-4), ("scikit_fuzzy", 2e-2), ("fuzzylab_mamdani", 2e-2)):
        adapter = make_mamdani_adapter(backend, spec_m)
        pred = adapter.predict(X[:50])
        max_abs = float(np.max(np.abs(pred - ref_m_pred)))
        rmse_diff = _rmse(ref_m_pred, pred)
        assert max_abs <= tol, f"Mamdani parity failure ({backend}): {max_abs} > {tol}"
        rows.append(
            dict(
                track="mamdani",
                t_norm="min",
                backend=backend,
                n_points=50,
                max_abs_diff=max_abs,
                rmse_diff=rmse_diff,
            )
        )

    _write_csv(output_dir / "parity.csv", rows)
    return rows


def run_e1(output_dir: Path, seeds: list[int], time_budget_s: float) -> list[dict[str, Any]]:
    print("\n=== Series E1: Sugeno scaling with N ===", flush=True)
    X_test, y_test = make_track_a_data(200, seed=999, noise_std=0.0)
    X_warm, y_warm = make_track_a_data(50, seed=555, noise_std=0.05)
    for backend in SUGENO_BACKENDS:
        _fit_single_sugeno(
            backend, X_warm, y_warm, X_test, y_test,
            terms_per_input=3, t_norm="prod_and", population_size=6, generations=3, seed=1, time_budget_s=10.0,
        )

    rows: list[dict[str, Any]] = []
    for n_samples in (50, 200, 1000, 5000):
        X_train, y_train = make_track_a_data(n_samples, seed=42, noise_std=0.05)
        for backend in SUGENO_BACKENDS:
            for seed in seeds:
                res = _fit_single_sugeno(
                    backend, X_train, y_train, X_test, y_test,
                    terms_per_input=3, t_norm="prod_and", population_size=24, generations=40,
                    seed=seed, time_budget_s=time_budget_s,
                )
                row = dict(series="E1", n_samples=n_samples, n_rules=9, n_params=21, seed=seed, **res)
                rows.append(row)
                print(
                    f"  E1 N={n_samples:<4d} {backend:<20s} seed={seed:<3d} "
                    f"status={res['status']:<9s} time={res['projected_wall_time_s']:.4f}s "
                    f"ms/eval={res['ms_per_eval']:.3f} test_rmse={res['test_rmse']:.4f}",
                    flush=True,
                )
    _write_csv(output_dir / "e1_scaling_n.csv", rows)
    return rows


def run_e2(output_dir: Path, seeds: list[int], time_budget_s: float) -> list[dict[str, Any]]:
    print("\n=== Series E2: Sugeno scaling with rule count R ===", flush=True)
    X_train, y_train = make_track_a_data(500, seed=42, noise_std=0.05)
    X_test, y_test = make_track_a_data(200, seed=999, noise_std=0.0)
    rows: list[dict[str, Any]] = []
    for k in (3, 5, 7):
        n_rules = k * k
        n_params = 4 * k + n_rules
        for backend in SUGENO_BACKENDS:
            for seed in seeds:
                res = _fit_single_sugeno(
                    backend, X_train, y_train, X_test, y_test,
                    terms_per_input=k, t_norm="prod_and", population_size=24, generations=40,
                    seed=seed, time_budget_s=time_budget_s,
                )
                row = dict(
                    series="E2", n_samples=500, terms_per_input=k,
                    n_rules=n_rules, n_params=n_params, seed=seed, **res,
                )
                rows.append(row)
                print(
                    f"  E2 R={n_rules:<2d} D={n_params:<2d} {backend:<20s} seed={seed:<3d} "
                    f"status={res['status']:<9s} time={res['projected_wall_time_s']:.4f}s "
                    f"test_rmse={res['test_rmse']:.4f}",
                    flush=True,
                )
    _write_csv(output_dir / "e2_scaling_rules.csv", rows)
    return rows


def run_e3(output_dir: Path, seeds: list[int], time_budget_s: float) -> list[dict[str, Any]]:
    print("\n=== Series E3: Full GridSearchCV & RandomizedSearchCV (Track A) ===", flush=True)
    X_train, y_train = make_track_a_data(300, seed=42, noise_std=0.05)
    X_test, y_test = make_track_a_data(100, seed=999, noise_std=0.0)
    folds = list(KFold(n_splits=3, shuffle=True, random_state=42).split(X_train))
    grid_space = {
        "t_norm": ["prod_and", "min"],
        "mutation_rate": [0.1, 0.25],
        "mutation_sigma": [0.08, 0.2],
    }
    pop_size, gens = 24, 30

    rows: list[dict[str, Any]] = []
    # 1. All 6 Sugeno backends with GA
    for backend in SUGENO_BACKENDS:
        # Probe single fold speed to avoid waiting > 3 min on slow pure-Python libraries.
        probe = _fit_single_sugeno(
            backend, X_train[folds[0][0]], y_train[folds[0][0]], X_test, y_test,
            terms_per_input=3, t_norm="prod_and", population_size=pop_size, generations=gens,
            seed=seeds[0], time_budget_s=20.0,
        )
        single_fold_proj = probe["projected_wall_time_s"]

        for method, n_fits in (("grid", 25), ("random", 13)):
            if single_fold_proj * n_fits > 2.0 * time_budget_s:
                for seed in seeds:
                    rows.append(
                        dict(
                            series="E3",
                            method=method,
                            backend=backend,
                            optimizer="ga",
                            seed=seed,
                            n_fits=n_fits,
                            status="projected",
                            wall_time_s=probe["wall_time_s"],
                            projected_wall_time_s=single_fold_proj * n_fits,
                            cpu_time_s=probe["cpu_time_s"],
                            ms_per_eval=probe["ms_per_eval"],
                            cv_rmse=float("nan"),
                            test_rmse=float("nan"),
                            test_r2=float("nan"),
                            best_params="{}",
                        )
                    )
                print(
                    f"  E3 {method:<6s} {backend:<20s} PROJECTED "
                    f"({single_fold_proj:.2f}s/fit * {n_fits} = {single_fold_proj * n_fits:.1f}s)",
                    flush=True,
                )
                continue

            for seed in seeds:
                if backend == "openfll_cpp_ga":
                    est: Any = OpenFllSugenoCVEstimator(
                        terms_per_input=3, population_size=pop_size, generations=gens, random_state=seed,
                    )
                else:
                    est = AdapterGARegressor(
                        backend=backend, track="sugeno", terms_per_input=3,
                        optimizer="python_ga", population_size=pop_size, generations=gens, random_state=seed,
                    )
                common = dict(cv=folds, scoring="neg_root_mean_squared_error", error_score="raise", n_jobs=1)
                search = (
                    GridSearchCV(est, grid_space, **common)
                    if method == "grid"
                    else RandomizedSearchCV(est, grid_space, n_iter=4, random_state=seed, **common)
                )
                t0 = perf_counter()
                c0 = process_time()
                search.fit(X_train, y_train)
                wall_s = perf_counter() - t0
                cpu_s = process_time() - c0
                pred = search.predict(X_test)
                row = dict(
                    series="E3",
                    method=method,
                    backend=backend,
                    optimizer="ga",
                    seed=seed,
                    n_fits=n_fits,
                    status="completed",
                    wall_time_s=wall_s,
                    projected_wall_time_s=wall_s,
                    cpu_time_s=cpu_s,
                    ms_per_eval=probe["ms_per_eval"],
                    cv_rmse=float(-search.best_score_),
                    test_rmse=_rmse(y_test, pred),
                    test_r2=_r2(y_test, pred),
                    best_params=json.dumps(search.best_params_, sort_keys=True),
                )
                rows.append(row)
                print(
                    f"  E3 {method:<6s} {backend:<20s} seed={seed:<3d} "
                    f"time={wall_s:.3f}s cv_rmse={row['cv_rmse']:.4f} test_rmse={row['test_rmse']:.4f}",
                    flush=True,
                )

    # 2. Control optimizer: scipy.optimize.differential_evolution on numpy_vec and pyfuzzylite
    for backend in ("numpy_vec", "pyfuzzylite"):
        spec = make_track_a_spec(terms_per_input=3, t_norm="prod_and", init_consequent=float(np.mean(y_train)))
        for seed in seeds:
            adapter = make_sugeno_adapter(backend, spec)
            res = run_scipy_de(
                adapter, X_train, y_train, population_size=pop_size, generations=gens,
                seed=seed, time_budget_s=time_budget_s,
            )
            test_rmse = _rmse(y_test, adapter.predict(X_test)) if res.status == "completed" else float("nan")
            rows.append(
                dict(
                    series="E3",
                    method="single_fit_control",
                    backend=f"{backend}_scipy_de",
                    optimizer="scipy_de",
                    seed=seed,
                    n_fits=1,
                    status=res.status,
                    wall_time_s=res.wall_time_s,
                    projected_wall_time_s=res.projected_wall_time_s,
                    cpu_time_s=res.cpu_time_s,
                    ms_per_eval=res.ms_per_eval,
                    cv_rmse=float("nan"),
                    test_rmse=test_rmse,
                    test_r2=_r2(y_test, adapter.predict(X_test)) if res.status == "completed" else float("nan"),
                    best_params="{}",
                )
            )
            print(
                f"  E3 control {backend}_scipy_de seed={seed:<3d} "
                f"status={res.status} time={res.projected_wall_time_s:.3f}s test_rmse={test_rmse:.4f}",
                flush=True,
            )

    _write_csv(output_dir / "e3_hyperparam_search.csv", rows)
    return rows


def run_e4(output_dir: Path, seeds: list[int]) -> list[dict[str, Any]]:
    print("\n=== Series E4: Parallel GridSearchCV (GIL effect, threading vs loky) ===", flush=True)
    X_train, y_train = make_track_a_data(450, seed=42, noise_std=0.05)
    X_test, y_test = make_track_a_data(150, seed=999, noise_std=0.0)
    folds = list(KFold(n_splits=3, shuffle=True, random_state=42).split(X_train))
    grid_space = {
        "t_norm": ["prod_and", "min"],
        "mutation_rate": [0.1, 0.25],
        "mutation_sigma": [0.08, 0.2],
    }
    pop_size, gens = 32, 40
    n_jobs_list = [1, 2, 4]
    if (os.cpu_count() or 1) >= 8:
        n_jobs_list.append(8)

    rows: list[dict[str, Any]] = []
    for backend in ("openfll_cpp_ga", "numpy_vec", "pyfuzzylite"):
        for parallel_backend in ("threading", "loky"):
            for n_jobs in n_jobs_list:
                if n_jobs == 1 and parallel_backend == "loky":
                    continue
                for seed in seeds:
                    if backend == "openfll_cpp_ga":
                        est: Any = OpenFllSugenoCVEstimator(
                            terms_per_input=3, population_size=pop_size, generations=gens, random_state=seed,
                        )
                    else:
                        est = AdapterGARegressor(
                            backend=backend, track="sugeno", terms_per_input=3,
                            optimizer="python_ga", population_size=pop_size, generations=gens, random_state=seed,
                        )
                    search = GridSearchCV(
                        est,
                        grid_space,
                        cv=folds,
                        scoring="neg_root_mean_squared_error",
                        error_score="raise",
                        n_jobs=n_jobs,
                    )
                    t0 = perf_counter()
                    if n_jobs == 1:
                        search.fit(X_train, y_train)
                    else:
                        with joblib.parallel_backend(parallel_backend, n_jobs=n_jobs):
                            search.fit(X_train, y_train)
                    wall_s = perf_counter() - t0
                    pred = search.predict(X_test)
                    rows.append(
                        dict(
                            series="E4",
                            backend=backend,
                            parallel_backend="serial" if n_jobs == 1 else parallel_backend,
                            n_jobs=n_jobs,
                            seed=seed,
                            wall_time_s=wall_s,
                            cv_rmse=float(-search.best_score_),
                            test_rmse=_rmse(y_test, pred),
                        )
                    )
                    print(
                        f"  E4 {backend:<16s} {parallel_backend:<9s} n_jobs={n_jobs} "
                        f"seed={seed:<3d} time={wall_s:.3f}s test_rmse={rows[-1]['test_rmse']:.4f}",
                        flush=True,
                    )
    _write_csv(output_dir / "e4_parallel_gil.csv", rows)
    return rows


def run_e5(output_dir: Path, seeds: list[int], time_budget_s: float) -> list[dict[str, Any]]:
    print("\n=== Series E5: Mamdani (Track C) incl. scikit-fuzzy ===", flush=True)
    X_test, y_test = make_track_a_data(150, seed=999, noise_std=0.0)
    X_warm, y_warm = make_track_a_data(30, seed=555, noise_std=0.05)
    for backend in MAMDANI_BACKENDS:
        _fit_single_mamdani(
            backend, X_warm, y_warm, X_test, y_test,
            population_size=6, generations=3, seed=1, time_budget_s=10.0,
        )

    rows: list[dict[str, Any]] = []
    pop_size, gens = 20, 25
    for n_samples in (50, 200, 500):
        X_train, y_train = make_track_a_data(n_samples, seed=42, noise_std=0.05)
        for backend in MAMDANI_BACKENDS:
            for seed in seeds:
                res = _fit_single_mamdani(
                    backend, X_train, y_train, X_test, y_test,
                    population_size=pop_size, generations=gens, seed=seed, time_budget_s=time_budget_s,
                )
                row = dict(
                    series="E5_single",
                    n_samples=n_samples,
                    n_fits=1,
                    seed=seed,
                    cv_rmse=float("nan"),
                    **res,
                )
                rows.append(row)
                print(
                    f"  E5 single N={n_samples:<3d} {backend:<22s} seed={seed:<3d} "
                    f"status={res['status']:<9s} time={res['projected_wall_time_s']:.3f}s "
                    f"test_rmse={res['test_rmse']:.4f}",
                    flush=True,
                )

    # Mini-GridSearchCV (4 candidates * 3-fold CV + refit = 13 fits) on N_train=100
    X_cv, y_cv = make_track_a_data(100, seed=42, noise_std=0.05)
    X_cv_test, y_cv_test = make_track_a_data(50, seed=999, noise_std=0.0)
    folds = list(KFold(n_splits=3, shuffle=True, random_state=42).split(X_cv))
    grid_space = {"mutation_rate": [0.1, 0.25], "mutation_sigma": [0.08, 0.2]}

    for backend in MAMDANI_BACKENDS:
        probe = _fit_single_mamdani(
            backend, X_cv[folds[0][0]], y_cv[folds[0][0]], X_cv_test, y_cv_test,
            population_size=pop_size, generations=gens, seed=seeds[0], time_budget_s=20.0,
        )
        single_proj = probe["projected_wall_time_s"]
        if single_proj * 13 > 2.0 * time_budget_s:
            for seed in seeds:
                rows.append(
                    dict(
                        series="E5_grid",
                        n_samples=100,
                        n_fits=13,
                        seed=seed,
                        cv_rmse=float("nan"),
                        backend=backend,
                        status="projected",
                        wall_time_s=probe["wall_time_s"],
                        projected_wall_time_s=single_proj * 13,
                        cpu_time_s=probe["cpu_time_s"],
                        n_evals=probe["n_evals"],
                        ms_per_eval=probe["ms_per_eval"],
                        evals_per_sec=probe["evals_per_sec"],
                        param_update_s=probe["param_update_s"],
                        inference_s=probe["inference_s"],
                        ga_ops_s=probe["ga_ops_s"],
                        initial_train_rmse=probe["initial_train_rmse"],
                        final_train_rmse=float("nan"),
                        test_rmse=float("nan"),
                        test_r2=float("nan"),
                        final_loss=float("nan"),
                    )
                )
            print(
                f"  E5 grid   N=100 {backend:<22s} PROJECTED "
                f"({single_proj:.2f}s/fit * 13 = {single_proj * 13:.1f}s)",
                flush=True,
            )
            continue

        for seed in seeds:
            if backend == "openfll_mamdani_cpp_ga":
                est: Any = OpenFllMamdaniCVEstimator(
                    population_size=pop_size, generations=gens, random_state=seed,
                )
            else:
                est = AdapterGARegressor(
                    backend=backend, track="mamdani", optimizer="python_ga",
                    population_size=pop_size, generations=gens, random_state=seed,
                )
            search = GridSearchCV(
                est, grid_space, cv=folds, scoring="neg_root_mean_squared_error",
                error_score="raise", n_jobs=1,
            )
            t0 = perf_counter()
            c0 = process_time()
            search.fit(X_cv, y_cv)
            wall_s = perf_counter() - t0
            cpu_s = process_time() - c0
            pred = search.predict(X_cv_test)
            rows.append(
                dict(
                    series="E5_grid",
                    n_samples=100,
                    n_fits=13,
                    seed=seed,
                    cv_rmse=float(-search.best_score_),
                    backend=backend,
                    status="completed",
                    wall_time_s=wall_s,
                    projected_wall_time_s=wall_s,
                    cpu_time_s=cpu_s,
                    n_evals=probe["n_evals"] * 13,
                    ms_per_eval=probe["ms_per_eval"],
                    evals_per_sec=probe["evals_per_sec"],
                    param_update_s=float("nan"),
                    inference_s=float("nan"),
                    ga_ops_s=float("nan"),
                    initial_train_rmse=probe["initial_train_rmse"],
                    final_train_rmse=float("nan"),
                    test_rmse=_rmse(y_cv_test, pred),
                    test_r2=_r2(y_cv_test, pred),
                    final_loss=float("nan"),
                )
            )
            print(
                f"  E5 grid   N=100 {backend:<22s} seed={seed:<3d} "
                f"time={wall_s:.3f}s cv_rmse={rows[-1]['cv_rmse']:.4f} test_rmse={rows[-1]['test_rmse']:.4f}",
                flush=True,
            )

    _write_csv(output_dir / "e5_mamdani.csv", rows)
    return rows


def _median(vals: list[float]) -> float:
    clean = [v for v in vals if np.isfinite(v)]
    return float(np.median(clean)) if clean else float("nan")


def _make_plots(
    output_dir: Path,
    e1: list[dict[str, Any]],
    e2: list[dict[str, Any]],
    e3: list[dict[str, Any]],
    e4: list[dict[str, Any]],
    e5: list[dict[str, Any]],
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    labels_map = {
        "openfll_cpp_ga": "OpenFLL C++ GA",
        "openfll_pyga_batch": "OpenFLL PyGA+batch",
        "numpy_vec": "NumPy vectorized",
        "pyfuzzylite": "pyfuzzylite",
        "simpful": "Simpful",
        "fuzzylab": "fuzzylab",
        "openfll_mamdani_cpp_ga": "OpenFLL Mamdani C++ GA",
        "scikit_fuzzy": "scikit-fuzzy",
        "pyfuzzylite_mamdani": "pyfuzzylite Mamdani",
        "fuzzylab_mamdani": "fuzzylab Mamdani",
    }

    if e1 and e2:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
        ns = sorted({r["n_samples"] for r in e1})
        for backend in SUGENO_BACKENDS:
            ys = [_median([r["projected_wall_time_s"] for r in e1 if r["backend"] == backend and r["n_samples"] == n]) for n in ns]
            axes[0].plot(ns, ys, "o-", label=labels_map[backend])
        axes[0].set_xscale("log")
        axes[0].set_yscale("log")
        axes[0].set(xlabel="Samples N", ylabel="Median wall time, s (log)", title="E1: Sugeno 1 fit scaling with N (R=9)")
        axes[0].grid(True, which="both", alpha=0.3)
        axes[0].legend(fontsize=7.5)

        rs = sorted({r["n_rules"] for r in e2})
        for backend in SUGENO_BACKENDS:
            ys = [_median([r["projected_wall_time_s"] for r in e2 if r["backend"] == backend and r["n_rules"] == rv]) for rv in rs]
            axes[1].plot(rs, ys, "o-", label=labels_map[backend])
        axes[1].set_yscale("log")
        axes[1].set(xlabel="Rules R (N=500)", ylabel="Median wall time, s (log)", title="E2: Sugeno 1 fit scaling with rules R")
        axes[1].set_xticks(rs)
        axes[1].grid(True, which="both", alpha=0.3)

        base_n1000 = _median([r["projected_wall_time_s"] for r in e1 if r["backend"] == "openfll_cpp_ga" and r["n_samples"] == 1000])
        speedups = []
        b_names = []
        for backend in SUGENO_BACKENDS[1:]:
            t = _median([r["projected_wall_time_s"] for r in e1 if r["backend"] == backend and r["n_samples"] == 1000])
            speedups.append(t / base_n1000)
            b_names.append(labels_map[backend])
        y_pos = np.arange(len(b_names))
        bars = axes[2].barh(y_pos, speedups, color="#3b7a9e")
        axes[2].set_yticks(y_pos, b_names, fontsize=8)
        axes[2].set_xscale("log")
        axes[2].set(xlabel="Speedup of OpenFLL C++ GA (x, log)", title="E1 (N=1000): Speedup vs OpenFLL C++ GA")
        for bar, val in zip(bars, speedups):
            axes[2].text(val * 1.08, bar.get_y() + bar.get_height() / 2, f"{val:.1f}x", va="center", fontsize=8)
        axes[2].grid(True, axis="x", alpha=0.3)
        fig.savefig(output_dir / "e1_e2_sugeno_scaling.png", dpi=165)
        plt.close(fig)

    if e3:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
        for ax, method in zip(axes, ("grid", "random")):
            sub = [r for r in e3 if r["method"] == method]
            backends = [b for b in SUGENO_BACKENDS if any(r["backend"] == b for r in sub)]
            times = [_median([r["projected_wall_time_s"] for r in sub if r["backend"] == b]) for b in backends]
            rmses = [_median([r["test_rmse"] for r in sub if r["backend"] == b]) for b in backends]
            statuses = [next(r["status"] for r in sub if r["backend"] == b) for b in backends]
            y_pos = np.arange(len(backends))
            colors = ["#2e8b57" if b == "openfll_cpp_ga" else ("#999999" if s == "projected" else "#4878a8") for b, s in zip(backends, statuses)]
            ax.barh(y_pos, times, color=colors)
            ax.set_yticks(y_pos, [labels_map[b] for b in backends], fontsize=8)
            ax.set_xscale("log")
            ax.set(xlabel="Wall time, s (log)", title=f"E3: {method.capitalize()}SearchCV (25/13 fits)")
            for yp, t, rm, st in zip(y_pos, times, rmses, statuses):
                suffix = " (proj.)" if st == "projected" else f" | RMSE {rm:.3f}"
                ax.text(t * 1.08, yp, f"{t:.2f}s{suffix}", va="center", fontsize=7.5)
            ax.grid(True, axis="x", alpha=0.3)
        fig.savefig(output_dir / "e3_hyperparam_search.png", dpi=165)
        plt.close(fig)

    if e4:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
        n_jobs_vals = sorted({r["n_jobs"] for r in e4})
        for ax, p_backend in zip(axes, ("threading", "loky")):
            for backend in ("openfll_cpp_ga", "numpy_vec", "pyfuzzylite"):
                t1 = _median([r["wall_time_s"] for r in e4 if r["backend"] == backend and r["n_jobs"] == 1])
                speedups = []
                for nj in n_jobs_vals:
                    if nj == 1:
                        speedups.append(1.0)
                    else:
                        tn = _median([r["wall_time_s"] for r in e4 if r["backend"] == backend and r["parallel_backend"] == p_backend and r["n_jobs"] == nj])
                        speedups.append(t1 / tn)
                ax.plot(n_jobs_vals, speedups, "o-", label=f"{labels_map[backend]} (1-core={t1:.2f}s)")
            ax.plot(n_jobs_vals, n_jobs_vals, "--", color="gray", label="Ideal linear")
            ax.set_xticks(n_jobs_vals)
            ax.set(xlabel="n_jobs", ylabel="Parallel speedup vs n_jobs=1", title=f"E4: GridSearchCV ({p_backend})")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7.5)
        fig.savefig(output_dir / "e4_parallel_gil.png", dpi=165)
        plt.close(fig)

    if e5:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
        single = [r for r in e5 if r["series"] == "E5_single"]
        ns = sorted({r["n_samples"] for r in single})
        for backend in MAMDANI_BACKENDS:
            ys = [_median([r["projected_wall_time_s"] for r in single if r["backend"] == backend and r["n_samples"] == n]) for n in ns]
            axes[0].plot(ns, ys, "o-", label=labels_map[backend])
        axes[0].set_xscale("log")
        axes[0].set_yscale("log")
        axes[0].set(xlabel="Samples N", ylabel="Median wall time, s (log)", title="E5: Mamdani 1 fit scaling (centroid)")
        axes[0].grid(True, which="both", alpha=0.3)
        axes[0].legend(fontsize=7.5)

        grid_rows = [r for r in e5 if r["series"] == "E5_grid"]
        y_pos = np.arange(len(MAMDANI_BACKENDS))
        times = [_median([r["projected_wall_time_s"] for r in grid_rows if r["backend"] == b]) for b in MAMDANI_BACKENDS]
        rmses = [_median([r["test_rmse"] for r in grid_rows if r["backend"] == b]) for b in MAMDANI_BACKENDS]
        statuses = [next(r["status"] for r in grid_rows if r["backend"] == b) for b in MAMDANI_BACKENDS]
        colors = ["#2e8b57" if b == "openfll_mamdani_cpp_ga" else ("#999999" if s == "projected" else "#4878a8") for b, s in zip(MAMDANI_BACKENDS, statuses)]
        axes[1].barh(y_pos, times, color=colors)
        axes[1].set_yticks(y_pos, [labels_map[b] for b in MAMDANI_BACKENDS], fontsize=8)
        axes[1].set_xscale("log")
        axes[1].set(xlabel="Wall time, s (log)", title="E5: Mamdani mini-GridSearchCV (13 fits, N=100)")
        for yp, t, rm, st in zip(y_pos, times, rmses, statuses):
            suffix = " (proj.)" if st == "projected" else f" | RMSE {rm:.3f}"
            axes[1].text(t * 1.08, yp, f"{t:.2f}s{suffix}", va="center", fontsize=7.5)
        axes[1].grid(True, axis="x", alpha=0.3)
        fig.savefig(output_dir / "e5_mamdani_comparison.png", dpi=165)
        plt.close(fig)


def _summarize(
    parity: list[dict[str, Any]],
    e1: list[dict[str, Any]],
    e2: list[dict[str, Any]],
    e3: list[dict[str, Any]],
    e4: list[dict[str, Any]],
    e5: list[dict[str, Any]],
) -> dict[str, Any]:
    import openfll

    versions: dict[str, str | None] = {}
    for dist in ("openfll_python", "numpy", "scipy", "scikit-learn", "pyfuzzylite", "fuzzylab", "scikit-fuzzy", "simpful"):
        try:
            versions[dist] = pkg_version(dist)
        except Exception:
            versions[dist] = None

    backend_build_path = Path(openfll.SugenoEngine.__module__ and __import__("PyFLL").__file__).parent / "backend_build.json"
    backend_build = (
        json.loads(backend_build_path.read_text(encoding="utf-8-sig"))
        if backend_build_path.exists()
        else None
    )

    e1_summary = []
    if e1:
        for n in sorted({r["n_samples"] for r in e1}):
            cpp_t = _median([r["projected_wall_time_s"] for r in e1 if r["n_samples"] == n and r["backend"] == "openfll_cpp_ga"])
            for b in SUGENO_BACKENDS:
                sub = [r for r in e1 if r["n_samples"] == n and r["backend"] == b]
                med_t = _median([r["projected_wall_time_s"] for r in sub])
                e1_summary.append(
                    dict(
                        n_samples=n,
                        backend=b,
                        status=sub[0]["status"],
                        median_wall_time_s=med_t,
                        speedup_openfll_cpp=med_t / cpp_t if cpp_t > 0 else float("nan"),
                        median_ms_per_eval=_median([r["ms_per_eval"] for r in sub]),
                        median_test_rmse=_median([r["test_rmse"] for r in sub]),
                    )
                )

    e2_summary = []
    if e2:
        for r_cnt in sorted({r["n_rules"] for r in e2}):
            cpp_t = _median([r["projected_wall_time_s"] for r in e2 if r["n_rules"] == r_cnt and r["backend"] == "openfll_cpp_ga"])
            for b in SUGENO_BACKENDS:
                sub = [r for r in e2 if r["n_rules"] == r_cnt and r["backend"] == b]
                med_t = _median([r["projected_wall_time_s"] for r in sub])
                e2_summary.append(
                    dict(
                        n_rules=r_cnt,
                        n_params=sub[0]["n_params"],
                        backend=b,
                        status=sub[0]["status"],
                        median_wall_time_s=med_t,
                        speedup_openfll_cpp=med_t / cpp_t if cpp_t > 0 else float("nan"),
                        median_test_rmse=_median([r["test_rmse"] for r in sub]),
                    )
                )

    e3_summary = []
    if e3:
        for method in ("grid", "random"):
            sub_m = [r for r in e3 if r["method"] == method]
            cpp_t = _median([r["projected_wall_time_s"] for r in sub_m if r["backend"] == "openfll_cpp_ga"])
            for b in SUGENO_BACKENDS:
                sub = [r for r in sub_m if r["backend"] == b]
                med_t = _median([r["projected_wall_time_s"] for r in sub])
                e3_summary.append(
                    dict(
                        method=method,
                        backend=b,
                        status=sub[0]["status"],
                        median_wall_time_s=med_t,
                        speedup_openfll_cpp=med_t / cpp_t if cpp_t > 0 else float("nan"),
                        median_test_rmse=_median([r["test_rmse"] for r in sub]),
                    )
                )

    e4_summary = []
    if e4:
        for b in ("openfll_cpp_ga", "numpy_vec", "pyfuzzylite"):
            t1 = _median([r["wall_time_s"] for r in e4 if r["backend"] == b and r["n_jobs"] == 1])
            for pb in ("serial", "threading", "loky"):
                for nj in sorted({r["n_jobs"] for r in e4 if r["backend"] == b and r["parallel_backend"] == pb}):
                    sub = [r for r in e4 if r["backend"] == b and r["parallel_backend"] == pb and r["n_jobs"] == nj]
                    med_t = _median([r["wall_time_s"] for r in sub])
                    e4_summary.append(
                        dict(
                            backend=b,
                            parallel_backend=pb,
                            n_jobs=nj,
                            median_wall_time_s=med_t,
                            parallel_speedup=t1 / med_t if med_t > 0 else float("nan"),
                        )
                    )

    e5_summary = []
    if e5:
        for series in ("E5_single", "E5_grid"):
            sub_s = [r for r in e5 if r["series"] == series]
            for n in sorted({r["n_samples"] for r in sub_s}):
                cpp_t = _median([r["projected_wall_time_s"] for r in sub_s if r["n_samples"] == n and r["backend"] == "openfll_mamdani_cpp_ga"])
                for b in MAMDANI_BACKENDS:
                    sub = [r for r in sub_s if r["n_samples"] == n and r["backend"] == b]
                    med_t = _median([r["projected_wall_time_s"] for r in sub])
                    e5_summary.append(
                        dict(
                            series=series,
                            n_samples=n,
                            backend=b,
                            status=sub[0]["status"],
                            median_wall_time_s=med_t,
                            speedup_openfll_cpp=med_t / cpp_t if cpp_t > 0 else float("nan"),
                            median_ms_per_eval=_median([r["ms_per_eval"] for r in sub]),
                            median_test_rmse=_median([r["test_rmse"] for r in sub]),
                        )
                    )

    return dict(
        environment=dict(
            python=platform.python_version(),
            platform=platform.platform(),
            processor=platform.processor(),
            cpu_count=os.cpu_count(),
            packages=versions,
            backend_build=backend_build,
            blas_threads_env={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        ),
        parity=parity,
        e1_summary=e1_summary,
        e2_summary=e2_summary,
        e3_summary=e3_summary,
        e4_summary=e4_summary,
        e5_summary=e5_summary,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).with_name("results"))
    parser.add_argument("--series", nargs="+", default=["E1", "E2", "E3", "E4", "E5"], choices=["E1", "E2", "E3", "E4", "E5"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 42])
    parser.add_argument("--time-budget-s", type=float, default=45.0)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    parity = run_parity(args.output_dir)
    print("Parity check passed for all Sugeno & Mamdani adapters.", flush=True)

    e1 = run_e1(args.output_dir, args.seeds, args.time_budget_s) if "E1" in args.series else []
    e2 = run_e2(args.output_dir, args.seeds, args.time_budget_s) if "E2" in args.series else []
    e3 = run_e3(args.output_dir, args.seeds, args.time_budget_s) if "E3" in args.series else []
    e4 = run_e4(args.output_dir, args.seeds) if "E4" in args.series else []
    e5 = run_e5(args.output_dir, args.seeds, args.time_budget_s) if "E5" in args.series else []

    summary = _summarize(parity, e1, e2, e3, e4, e5)
    summary["total_seconds"] = perf_counter() - started
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _make_plots(args.output_dir, e1, e2, e3, e4, e5)
    print(f"\nBenchmark complete in {summary['total_seconds']:.2f}s -> {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
