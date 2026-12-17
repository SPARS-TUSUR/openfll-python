"""Parity and sanity tests for the cross-library GA benchmark adapters."""
from __future__ import annotations

import numpy as np
import pytest

from experiments.ga_benchmark.adapters import (
    NumpySugenoAdapter,
    build_openfll_mamdani_engine,
    build_openfll_sugeno_engine,
    make_mamdani_adapter,
    make_sugeno_adapter,
)
from experiments.ga_benchmark.python_ga import AdapterGARegressor, run_python_ga
from experiments.ga_benchmark.tasks import make_track_a_data, make_track_a_spec, make_track_c_spec


def _require_openfll_native():
    import openfll

    if getattr(openfll.SugenoEngine, "__module__", "") != "PyFLL._core":
        pytest.skip("Requires native PyFLL._core backend")
    return openfll


@pytest.mark.parametrize("t_norm", ["prod_and", "min"])
@pytest.mark.parametrize("backend", ["openfll_pyga_batch", "numpy_vec", "pyfuzzylite", "fuzzylab", "simpful"])
def test_sugeno_adapters_match_openfll_on_initial_and_perturbed_genes(t_norm, backend):
    _require_openfll_native()
    if backend == "pyfuzzylite":
        pytest.importorskip("fuzzylite")
    elif backend == "fuzzylab":
        pytest.importorskip("fuzzylab")
    elif backend == "simpful":
        pytest.importorskip("simpful")

    spec = make_track_a_spec(terms_per_input=3, t_norm=t_norm, init_consequent=0.5)
    X, _ = make_track_a_data(40, seed=11, noise_std=0.0)
    # Include len(X) == 2 edge case for fuzzylab transpose guard.
    X_pair = X[:2]

    engine = build_openfll_sugeno_engine(spec)
    expected = np.asarray(engine.predict_batch(X, input_names=list(spec.input_names)), dtype=np.float64)

    adapter = make_sugeno_adapter(backend, spec)
    actual = adapter.predict(X)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(adapter.predict(X_pair), expected[:2], rtol=1e-10, atol=1e-10)

    # Perturb genes and check in-place parameter update parity.
    rng = np.random.default_rng(7)
    perturbed = spec.initial_genes.copy()
    for i, (lo, hi) in enumerate(spec.flat_bounds):
        perturbed[i] = float(np.clip(perturbed[i] + rng.normal(0.0, 0.15), lo + 0.05, hi - 0.05))
    engine2 = build_openfll_sugeno_engine(spec, perturbed)
    expected2 = np.asarray(engine2.predict_batch(X, input_names=list(spec.input_names)), dtype=np.float64)
    adapter.set_genes(perturbed)
    actual2 = adapter.predict(X)
    np.testing.assert_allclose(actual2, expected2, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("backend,atol", [
    ("pyfuzzylite_mamdani", 1e-4),
    ("scikit_fuzzy", 2e-2),
    ("fuzzylab_mamdani", 2e-2),
])
def test_mamdani_adapters_match_openfll_centroid(backend, atol):
    _require_openfll_native()
    if backend == "pyfuzzylite_mamdani":
        pytest.importorskip("fuzzylite")
    elif backend == "scikit_fuzzy":
        pytest.importorskip("skfuzzy")
        pytest.importorskip("networkx")
    elif backend == "fuzzylab_mamdani":
        pytest.importorskip("fuzzylab")

    spec = make_track_c_spec()
    X, _ = make_track_a_data(30, seed=19, noise_std=0.0)
    engine = build_openfll_mamdani_engine(spec)
    expected = np.asarray(engine.predict_batch(X, input_names=list(spec.input_names)), dtype=np.float64)

    adapter = make_mamdani_adapter(backend, spec)
    actual = adapter.predict(X)
    max_diff = float(np.max(np.abs(actual - expected)))
    assert max_diff <= atol, f"{backend} max abs diff {max_diff} > {atol}"

    # Verify in-place mutation changes predictions consistently with OpenFLL.
    perturbed = spec.initial_genes.copy()
    perturbed[0] = -0.75
    perturbed[1] = 0.65
    engine2 = build_openfll_mamdani_engine(spec, perturbed)
    expected2 = np.asarray(engine2.predict_batch(X, input_names=list(spec.input_names)), dtype=np.float64)
    adapter.set_genes(perturbed)
    actual2 = adapter.predict(X)
    max_diff2 = float(np.max(np.abs(actual2 - expected2)))
    assert max_diff2 <= atol, f"{backend} perturbed max abs diff {max_diff2} > {atol}"


def test_python_ga_converges_and_integrates_with_grid_search():
    from sklearn.base import clone
    from sklearn.model_selection import GridSearchCV

    X, y = make_track_a_data(60, seed=42, noise_std=0.02)
    spec = make_track_a_spec(terms_per_input=3, t_norm="prod_and", init_consequent=float(np.mean(y)))
    adapter = NumpySugenoAdapter(spec)
    initial_mse = float(np.mean((adapter.predict(X) - y) ** 2))
    res = run_python_ga(adapter, X, y, population_size=16, generations=15, seed=42)
    assert res.status == "completed"
    assert res.best_loss < initial_mse * 0.5
    assert np.all(np.diff(res.loss_history) <= 1e-12)
    for val, (lo, hi) in zip(res.best_genes, spec.flat_bounds):
        assert lo <= val <= hi

    est = AdapterGARegressor(backend="numpy_vec", track="sugeno", population_size=12, generations=8)
    assert not hasattr(clone(est), "adapter_")
    gs = GridSearchCV(
        est,
        {"mutation_rate": [0.1, 0.25]},
        cv=2,
        scoring="neg_root_mean_squared_error",
        error_score="raise",
    ).fit(X, y)
    assert np.isfinite(gs.best_score_)
    assert gs.predict(X).shape == y.shape


def test_openfll_native_sugeno_and_mamdani_ga_reduce_loss():
    openfll = _require_openfll_native()
    if not hasattr(openfll.SugenoEngine, "fit_ga"):
        pytest.skip("Requires GA-enabled native backend")

    X, y = make_track_a_data(60, seed=42, noise_std=0.02)
    sugeno_spec = make_track_a_spec(terms_per_input=3, t_norm="prod_and", init_consequent=float(np.mean(y)))
    s_eng = build_openfll_sugeno_engine(sugeno_spec)
    s_init = float(np.mean((np.asarray(s_eng.predict_batch(X, input_names=list(sugeno_spec.input_names))) - y) ** 2))
    s_hist = s_eng.fit_ga(X, y, input_names=list(sugeno_spec.input_names), population_size=16, generations=15, seed=42)
    assert len(s_hist) == 15
    assert s_hist[-1] < s_init * 0.5

    mamdani_spec = make_track_c_spec()
    m_eng = build_openfll_mamdani_engine(mamdani_spec)
    m_init = float(np.mean((np.asarray(m_eng.predict_batch(X, input_names=list(mamdani_spec.input_names))) - y) ** 2))
    m_hist = m_eng.fit_ga(X, y, input_names=list(mamdani_spec.input_names), population_size=16, generations=12, seed=42)
    assert len(m_hist) == 12
    assert m_hist[-1] < m_init
