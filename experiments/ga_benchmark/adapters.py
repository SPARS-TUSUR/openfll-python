"""Unified fuzzy model adapters for OpenFLL, NumPy, pyfuzzylite, fuzzylab, simpful, and scikit-fuzzy."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from .tasks import GeneBlock, MamdaniTaskSpec, SugenoTaskSpec


_FUZZYLAB_PATCHED = False


def ensure_fuzzylab_numpy2_compat() -> None:
    """Fix fuzzylab 0.13 scalar-array assignment error on NumPy >= 2.0.

    In fuzzylab 0.13, `evalmf(mf, scalar)` returns a 1-element np.ndarray, and
    `fuzzify_input` assigns it directly to `rule_input[i, j]`, which raises
    TypeError/ValueError in NumPy 2.x. This shim replaces only `fuzzify_input`
    in fuzzylab.evalfis's module globals to extract a Python float.
    """
    global _FUZZYLAB_PATCHED
    if _FUZZYLAB_PATCHED:
        return
    import fuzzylab

    g = fuzzylab.evalfis.__globals__
    orig_evalmf = g["evalmf"]

    def _compat_fuzzify_input(fis: Any, user_input: np.ndarray) -> np.ndarray:
        num_rules = len(fis.Rules)
        num_inputs = len(fis.Inputs)
        rule_input = np.zeros((num_rules, num_inputs))
        for i in range(num_rules):
            antecedent = fis.Rules[i].Antecedent
            for j in range(num_inputs):
                mf = fis.Inputs[j].MembershipFunctions[antecedent[j] - 1]
                mu = orig_evalmf(mf, user_input[j])
                rule_input[i, j] = float(mu.item()) if isinstance(mu, np.ndarray) else float(mu)
        return rule_input

    g["fuzzify_input"] = _compat_fuzzify_input
    _FUZZYLAB_PATCHED = True


class FuzzyModelAdapter(ABC):
    """Common mutable parameter + inference adapter for Python GA evaluation."""

    name: str
    spec: SugenoTaskSpec | MamdaniTaskSpec

    @abstractmethod
    def initial_genes(self) -> np.ndarray:
        """Return initial flat gene vector."""

    @abstractmethod
    def bounds(self) -> list[tuple[float, float]]:
        """Return per-gene (lower, upper) bounds."""

    @abstractmethod
    def gene_blocks(self) -> list[GeneBlock]:
        """Return contiguous MF gene blocks for repair()."""

    @abstractmethod
    def set_genes(self, genes: np.ndarray) -> None:
        """Update model MF parameters from a flat gene vector."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Evaluate the model on shape (n_samples, 2) inputs."""


class _BaseSpecAdapter(FuzzyModelAdapter):
    def __init__(self, spec: SugenoTaskSpec | MamdaniTaskSpec) -> None:
        self.spec = spec
        self._initial = spec.initial_genes.copy()
        self._bounds = list(spec.flat_bounds)
        self._blocks = list(spec.gene_blocks)

    def initial_genes(self) -> np.ndarray:
        return self._initial.copy()

    def bounds(self) -> list[tuple[float, float]]:
        return self._bounds

    def gene_blocks(self) -> list[GeneBlock]:
        return self._blocks


# ---------------------------------------------------------------------------
# Track A — Sugeno adapters
# ---------------------------------------------------------------------------


def build_openfll_sugeno_engine(spec: SugenoTaskSpec, genes: np.ndarray | None = None) -> Any:
    import openfll

    g = spec.initial_genes if genes is None else genes
    engine = openfll.SugenoEngine()
    engine.set_default_t_norm(spec.t_norm)
    engine.set_defuzzer("wtaver")
    for var in spec.input_names:
        engine.add_input_var(var)
    engine.add_output_var(spec.output_name)

    for block in spec.gene_blocks:
        params = g[block.offset : block.offset + block.count].tolist()
        engine.add_membership_func(block.variable, block.term_name, block.mf_type, params)

    for t1, t2, out_t in spec.rules:
        engine.add_rule(
            antecedent=[(spec.input_names[0], t1), (spec.input_names[1], t2)],
            consequent=[(spec.output_name, out_t)],
            t_norm=spec.t_norm,
        )
    engine.build()
    for (var, term), b in spec.mf_bounds.items():
        engine.set_mf_bounds(var, term, b)
    return engine


class OpenFllSugenoPyGAAdapter(_BaseSpecAdapter):
    """Ablation adapter: Python GA driving OpenFLL predict_batch.

    Because OpenFLL's public Python API exposes parameter updates via engine
    reconstruction (no Python-side in-place MF setter yet), `set_genes` rebuilds
    the C++ SugenoEngine — directly quantifying the FFI/rebuild overhead saved
    by running GA natively inside C++.
    """

    name = "openfll_pyga_batch"

    def __init__(self, spec: SugenoTaskSpec) -> None:
        super().__init__(spec)
        self._engine = build_openfll_sugeno_engine(spec)

    def set_genes(self, genes: np.ndarray) -> None:
        self._engine = build_openfll_sugeno_engine(self.spec, genes)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(
            self._engine.predict_batch(
                np.asarray(X, dtype=np.float64),
                input_names=list(self.spec.input_names),
            ),
            dtype=np.float64,
        )


class NumpySugenoAdapter(_BaseSpecAdapter):
    """Vectorized pure-NumPy Sugeno 0-order forward pass (reference & ceiling)."""

    name = "numpy_vec"

    def __init__(self, spec: SugenoTaskSpec) -> None:
        super().__init__(spec)
        k = spec.terms_per_input
        self._k = k
        self._c1 = np.empty(k, dtype=np.float64)
        self._s1 = np.empty(k, dtype=np.float64)
        self._c2 = np.empty(k, dtype=np.float64)
        self._s2 = np.empty(k, dtype=np.float64)
        self._conseq = np.empty(k * k, dtype=np.float64)
        self.set_genes(self._initial)

    def set_genes(self, genes: np.ndarray) -> None:
        k = self._k
        g = np.asarray(genes, dtype=np.float64)
        p1 = g[: 2 * k].reshape(k, 2)
        p2 = g[2 * k : 4 * k].reshape(k, 2)
        self._c1[:] = p1[:, 0]
        self._s1[:] = p1[:, 1]
        self._c2[:] = p2[:, 0]
        self._s2[:] = p2[:, 1]
        self._conseq[:] = g[4 * k :]

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        mu1 = np.exp(-0.5 * ((X[:, 0:1] - self._c1[None, :]) / self._s1[None, :]) ** 2)
        mu2 = np.exp(-0.5 * ((X[:, 1:2] - self._c2[None, :]) / self._s2[None, :]) ** 2)
        if self.spec.t_norm == "prod_and":
            weights = (mu1[:, :, None] * mu2[:, None, :]).reshape(len(X), -1)
        else:
            weights = np.minimum(mu1[:, :, None], mu2[:, None, :]).reshape(len(X), -1)
        totals = weights.sum(axis=1)
        out = np.full(len(X), np.nan, dtype=np.float64)
        active = totals > 0.0
        out[active] = (weights[active] @ self._conseq) / totals[active]
        return out


class PyFuzzyLiteSugenoAdapter(_BaseSpecAdapter):
    """pyfuzzylite 8.0.6 Sugeno engine with in-place parameter updates & array evaluation."""

    name = "pyfuzzylite"

    def __init__(self, spec: SugenoTaskSpec) -> None:
        super().__init__(spec)
        import fuzzylite as fl

        engine = fl.Engine("TrackA")
        self._iv1 = fl.InputVariable(name=spec.input_names[0], minimum=-1.5, maximum=1.5, lock_range=False)
        self._iv2 = fl.InputVariable(name=spec.input_names[1], minimum=-1.5, maximum=1.5, lock_range=False)
        self._ov = fl.OutputVariable(
            name=spec.output_name,
            minimum=-5.0,
            maximum=5.0,
            lock_range=False,
            defuzzifier=fl.WeightedAverage("TakagiSugeno"),
        )
        self._in_terms: list[Any] = []
        self._out_terms: list[Any] = []

        for tname, c, s in spec.input_terms[spec.input_names[0]]:
            term = fl.Gaussian(tname, c, s)
            self._iv1.terms.append(term)
            self._in_terms.append(term)
        for tname, c, s in spec.input_terms[spec.input_names[1]]:
            term = fl.Gaussian(tname, c, s)
            self._iv2.terms.append(term)
            self._in_terms.append(term)
        for cname, val in spec.output_terms:
            term = fl.Constant(cname, val)
            self._ov.terms.append(term)
            self._out_terms.append(term)

        engine.input_variables = [self._iv1, self._iv2]
        engine.output_variables = [self._ov]

        conj = fl.AlgebraicProduct() if spec.t_norm == "prod_and" else fl.Minimum()
        rb = fl.RuleBlock(
            name="rules",
            conjunction=conj,
            disjunction=fl.AlgebraicSum(),
            implication=fl.AlgebraicProduct(),
            activation=fl.General(),
        )
        for t1, t2, cname in spec.rules:
            rb.rules.append(fl.Rule.create(f"if x1 is {t1} and x2 is {t2} then y is {cname}", engine))
        engine.rule_blocks = [rb]
        self._engine = engine
        self.set_genes(self._initial)

    def set_genes(self, genes: np.ndarray) -> None:
        g = np.asarray(genes, dtype=np.float64)
        n_in = len(self._in_terms)
        for idx, term in enumerate(self._in_terms):
            term.mean = float(g[2 * idx])
            term.standard_deviation = float(g[2 * idx + 1])
        offset = 2 * n_in
        for idx, term in enumerate(self._out_terms):
            term.value = float(g[offset + idx])

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        self._iv1.value = X[:, 0]
        self._iv2.value = X[:, 1]
        self._engine.process()
        return np.asarray(self._ov.value, dtype=np.float64).reshape(-1)


class FuzzyLabSugenoAdapter(_BaseSpecAdapter):
    """fuzzylab 0.13 sugfis adapter with in-place parameter mutation."""

    name = "fuzzylab"

    def __init__(self, spec: SugenoTaskSpec) -> None:
        super().__init__(spec)
        ensure_fuzzylab_numpy2_compat()
        import fuzzylab

        self._evalfis = fuzzylab.evalfis
        and_method = "prod" if spec.t_norm == "prod_and" else "min"
        fis = fuzzylab.sugfis(AndMethod=and_method, DefuzzificationMethod="wtaver")
        for var in spec.input_names:
            fis.addInput([-1.5, 1.5], Name=var)
            for tname, c, s in spec.input_terms[var]:
                # Note: fuzzylab gaussmf uses [sigma, center] order!
                fis.addMF(var, "gaussmf", [s, c], Name=tname)
        fis.addOutput([-5.0, 5.0], Name=spec.output_name)
        for cname, val in spec.output_terms:
            fis.addMF(spec.output_name, "constant", val, Name=cname)

        k = spec.terms_per_input
        rule_rows = []
        rule_idx = 1
        for i in range(1, k + 1):
            for j in range(1, k + 1):
                rule_rows.append([i, j, rule_idx, 1, 1])
                rule_idx += 1
        fis.addRule(rule_rows)
        self._fis = fis
        self._in_mfs = (
            list(fis.Inputs[0].MembershipFunctions) + list(fis.Inputs[1].MembershipFunctions)
        )
        self._out_mfs = list(fis.Outputs[0].MembershipFunctions)
        self.set_genes(self._initial)

    def set_genes(self, genes: np.ndarray) -> None:
        g = np.asarray(genes, dtype=np.float64)
        n_in = len(self._in_mfs)
        for idx, mf in enumerate(self._in_mfs):
            mf.Parameters = [float(g[2 * idx + 1]), float(g[2 * idx])]
        offset = 2 * n_in
        for idx, mf in enumerate(self._out_mfs):
            mf.Parameters = [float(g[offset + idx])]

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        # Guard fuzzylab.evalfis transpose quirk when len(X) == len(Inputs) == 2.
        if len(X) == 2:
            out = self._evalfis(self._fis, np.vstack([X, X[:1]]))
            return np.asarray(out[:2], dtype=np.float64).reshape(-1)
        out = self._evalfis(self._fis, X)
        return np.asarray(out, dtype=np.float64).reshape(-1)


class SimpfulSugenoAdapter(_BaseSpecAdapter):
    """simpful 2.12.0 Sugeno adapter using vectorized get_firing_strengths."""

    name = "simpful"

    def __init__(self, spec: SugenoTaskSpec) -> None:
        super().__init__(spec)
        import simpful

        op = "AND_PRODUCT" if spec.t_norm == "prod_and" else "AND_MIN"
        fs = simpful.FuzzySystem(operators=[op], show_banner=False, verbose=False)
        self._in_gmfs: list[Any] = []

        for var in spec.input_names:
            fuzzy_sets = []
            for tname, c, s in spec.input_terms[var]:
                gmf = simpful.Gaussian_MF(mu=c, sigma=s)
                fuzzy_sets.append(simpful.FuzzySet(function=gmf, term=tname))
            fs.add_linguistic_variable(
                var,
                simpful.LinguisticVariable(fuzzy_sets, universe_of_discourse=[-1.5, 1.5]),
                verbose=False,
            )
            # Fetch references from fs._lvs in case LinguisticVariable/FuzzySystem copied them.
            for fset in fs._lvs[var]._FSlist:
                self._in_gmfs.append(fset._funpointer)

        for cname, val in spec.output_terms:
            fs.set_crisp_output_value(cname, val, verbose=False)

        rules = [
            f"IF (x1 IS {t1}) AND (x2 IS {t2}) THEN (y IS {cname})"
            for t1, t2, cname in spec.rules
        ]
        fs.add_rules(rules, verbose=False)
        self._fs = fs
        self._out_names = [cname for cname, _ in spec.output_terms]
        self._consequents = np.empty(len(self._out_names), dtype=np.float64)
        self.set_genes(self._initial)

    def set_genes(self, genes: np.ndarray) -> None:
        g = np.asarray(genes, dtype=np.float64)
        n_in = len(self._in_gmfs)
        for idx, gmf in enumerate(self._in_gmfs):
            gmf._mu = float(g[2 * idx])
            gmf._sigma = float(g[2 * idx + 1])
        offset = 2 * n_in
        self._consequents[:] = g[offset:]
        for idx, cname in enumerate(self._out_names):
            self._fs._crispvalues[cname] = float(g[offset + idx])

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        strengths = np.asarray(
            self._fs.get_firing_strengths({"x1": X[:, 0].tolist(), "x2": X[:, 1].tolist()}),
            dtype=np.float64,
        )
        expected_shape = (len(X), len(self._out_names))
        if strengths.shape != expected_shape and strengths.shape == (len(self._out_names), len(X)):
            strengths = strengths.T
        totals = strengths.sum(axis=1)
        out = np.full(len(X), np.nan, dtype=np.float64)
        active = totals > 0.0
        out[active] = (strengths[active] @ self._consequents) / totals[active]
        return out


# ---------------------------------------------------------------------------
# Track C — Mamdani adapters
# ---------------------------------------------------------------------------


def build_openfll_mamdani_engine(spec: MamdaniTaskSpec, genes: np.ndarray | None = None) -> Any:
    import openfll

    g = spec.initial_genes if genes is None else genes
    engine = openfll.MamdaniEngine()
    engine.set_default_t_norm("min")
    engine.set_defuzzer("centroid")
    engine.set_integrator(spec.output_range[0], spec.output_range[1], spec.integration_step)
    for var in spec.input_names:
        engine.add_input_var(var)
    engine.add_output_var(spec.output_name)

    for block in spec.gene_blocks:
        params = g[block.offset : block.offset + block.count].tolist()
        engine.add_membership_func(block.variable, block.term_name, block.mf_type, params)

    for t1, t2, out_t in spec.rules:
        engine.add_rule(
            antecedent=[(spec.input_names[0], t1), (spec.input_names[1], t2)],
            consequent=[(spec.output_name, out_t)],
            t_norm="min",
        )
    engine.build()
    for (var, term), b in spec.mf_bounds.items():
        engine.set_mf_bounds(var, term, b)
    return engine


class ScikitFuzzyMamdaniAdapter(_BaseSpecAdapter):
    """scikit-fuzzy 0.5.0 Mamdani adapter with vectorized compute & in-place MF update."""

    name = "scikit_fuzzy"

    def __init__(self, spec: MamdaniTaskSpec) -> None:
        super().__init__(spec)
        import skfuzzy as fuzz
        from skfuzzy import control as ctrl

        self._fuzz = fuzz
        self._u_in = np.linspace(-1.2, 1.2, 241, dtype=np.float64)
        self._u_out = np.linspace(
            spec.output_range[0], spec.output_range[1], spec.grid_points, dtype=np.float64
        )
        self._x1 = ctrl.Antecedent(self._u_in, "x1")
        self._x2 = ctrl.Antecedent(self._u_in, "x2")
        self._y = ctrl.Consequent(self._u_out, "y", defuzzify_method="centroid")

        for tname, c, s in spec.input_terms["x1"]:
            self._x1[tname] = fuzz.gaussmf(self._u_in, c, s)
        for tname, c, s in spec.input_terms["x2"]:
            self._x2[tname] = fuzz.gaussmf(self._u_in, c, s)
        for tname, a, b, c in spec.output_terms:
            self._y[tname] = fuzz.trimf(self._u_out, [a, b, c])

        rules = [
            ctrl.Rule(self._x1[t1] & self._x2[t2], self._y[out_t])
            for t1, t2, out_t in spec.rules
        ]
        self._cs = ctrl.ControlSystem(rules)
        self._sim = ctrl.ControlSystemSimulation(self._cs, cache=False)
        self._in_meta = [
            (self._x1 if block.variable == "x1" else self._x2, block.term_name)
            for block in spec.gene_blocks
            if block.mf_type == "gaussian"
        ]
        self._out_names = [block.term_name for block in spec.gene_blocks if block.mf_type == "triangular"]
        self.set_genes(self._initial)

    def set_genes(self, genes: np.ndarray) -> None:
        g = np.asarray(genes, dtype=np.float64)
        fuzz = self._fuzz
        n_in = len(self._in_meta)
        for idx, (var, tname) in enumerate(self._in_meta):
            var[tname].mf = fuzz.gaussmf(self._u_in, float(g[2 * idx]), float(g[2 * idx + 1]))
        offset = 2 * n_in
        for idx, tname in enumerate(self._out_names):
            abc = sorted(float(v) for v in g[offset + 3 * idx : offset + 3 * idx + 3])
            self._y[tname].mf = fuzz.trimf(self._u_out, abc)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        self._sim.inputs({"x1": X[:, 0], "x2": X[:, 1]})
        try:
            self._sim.compute()
            return np.asarray(self._sim.output["y"], dtype=np.float64).reshape(-1)
        except ValueError:
            return np.full(len(X), np.nan, dtype=np.float64)


class PyFuzzyLiteMamdaniAdapter(_BaseSpecAdapter):
    """pyfuzzylite 8.0.6 Mamdani adapter with Centroid(100) and vectorized inputs."""

    name = "pyfuzzylite_mamdani"

    def __init__(self, spec: MamdaniTaskSpec) -> None:
        super().__init__(spec)
        import fuzzylite as fl

        engine = fl.Engine("TrackC")
        self._iv1 = fl.InputVariable(name="x1", minimum=-1.2, maximum=1.2, lock_range=False)
        self._iv2 = fl.InputVariable(name="x2", minimum=-1.2, maximum=1.2, lock_range=False)
        self._ov = fl.OutputVariable(
            name="y",
            minimum=spec.output_range[0],
            maximum=spec.output_range[1],
            lock_range=False,
            aggregation=fl.Maximum(),
            defuzzifier=fl.Centroid(100),
        )
        self._in_terms: list[Any] = []
        self._out_terms: list[Any] = []

        for tname, c, s in spec.input_terms["x1"]:
            term = fl.Gaussian(tname, c, s)
            self._iv1.terms.append(term)
            self._in_terms.append(term)
        for tname, c, s in spec.input_terms["x2"]:
            term = fl.Gaussian(tname, c, s)
            self._iv2.terms.append(term)
            self._in_terms.append(term)
        for tname, a, b, c in spec.output_terms:
            term = fl.Triangle(tname, a, b, c)
            self._ov.terms.append(term)
            self._out_terms.append(term)

        engine.input_variables = [self._iv1, self._iv2]
        engine.output_variables = [self._ov]

        rb = fl.RuleBlock(
            name="rules",
            conjunction=fl.Minimum(),
            disjunction=fl.Maximum(),
            implication=fl.Minimum(),
            activation=fl.General(),
        )
        for t1, t2, out_t in spec.rules:
            rb.rules.append(fl.Rule.create(f"if x1 is {t1} and x2 is {t2} then y is {out_t}", engine))
        engine.rule_blocks = [rb]
        self._engine = engine
        self.set_genes(self._initial)

    def set_genes(self, genes: np.ndarray) -> None:
        g = np.asarray(genes, dtype=np.float64)
        n_in = len(self._in_terms)
        for idx, term in enumerate(self._in_terms):
            term.mean = float(g[2 * idx])
            term.standard_deviation = float(g[2 * idx + 1])
        offset = 2 * n_in
        for idx, term in enumerate(self._out_terms):
            a, b, c = sorted(float(v) for v in g[offset + 3 * idx : offset + 3 * idx + 3])
            term.left = a
            term.top = b
            term.right = c

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        self._iv1.value = X[:, 0]
        self._iv2.value = X[:, 1]
        self._engine.process()
        return np.asarray(self._ov.value, dtype=np.float64).reshape(-1)


class FuzzyLabMamdaniAdapter(_BaseSpecAdapter):
    """fuzzylab 0.13 mamfis adapter with Centroid(101 points)."""

    name = "fuzzylab_mamdani"

    def __init__(self, spec: MamdaniTaskSpec) -> None:
        super().__init__(spec)
        ensure_fuzzylab_numpy2_compat()
        import fuzzylab

        self._evalfis = fuzzylab.evalfis
        fis = fuzzylab.mamfis(
            AndMethod="min",
            OrMethod="max",
            ImplicationMethod="min",
            AggregationMethod="max",
            DefuzzificationMethod="centroid",
        )
        for var in spec.input_names:
            fis.addInput([-1.2, 1.2], Name=var)
            for tname, c, s in spec.input_terms[var]:
                fis.addMF(var, "gaussmf", [s, c], Name=tname)
        fis.addOutput(list(spec.output_range), Name=spec.output_name)
        for tname, a, b, c in spec.output_terms:
            fis.addMF(spec.output_name, "trimf", [a, b, c], Name=tname)

        out_idx_map = {t[0]: idx + 1 for idx, t in enumerate(spec.output_terms)}
        rule_rows = []
        for i in range(1, 4):
            for j in range(1, 4):
                _, _, out_name = spec.rules[(i - 1) * 3 + (j - 1)]
                rule_rows.append([i, j, out_idx_map[out_name], 1, 1])
        fis.addRule(rule_rows)
        self._fis = fis
        self._num_points = spec.grid_points
        self._in_mfs = (
            list(fis.Inputs[0].MembershipFunctions) + list(fis.Inputs[1].MembershipFunctions)
        )
        self._out_mfs = list(fis.Outputs[0].MembershipFunctions)
        self.set_genes(self._initial)

    def set_genes(self, genes: np.ndarray) -> None:
        g = np.asarray(genes, dtype=np.float64)
        n_in = len(self._in_mfs)
        for idx, mf in enumerate(self._in_mfs):
            mf.Parameters = [float(g[2 * idx + 1]), float(g[2 * idx])]
        offset = 2 * n_in
        for idx, mf in enumerate(self._out_mfs):
            mf.Parameters = sorted(float(v) for v in g[offset + 3 * idx : offset + 3 * idx + 3])

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if len(X) == 2:
            out = self._evalfis(self._fis, np.vstack([X, X[:1]]), num_points=self._num_points)
            return np.asarray(out[:2], dtype=np.float64).reshape(-1)
        out = self._evalfis(self._fis, X, num_points=self._num_points)
        return np.asarray(out, dtype=np.float64).reshape(-1)


def make_sugeno_adapter(backend: str, spec: SugenoTaskSpec) -> FuzzyModelAdapter:
    mapping = {
        "openfll_pyga_batch": OpenFllSugenoPyGAAdapter,
        "numpy_vec": NumpySugenoAdapter,
        "pyfuzzylite": PyFuzzyLiteSugenoAdapter,
        "fuzzylab": FuzzyLabSugenoAdapter,
        "simpful": SimpfulSugenoAdapter,
    }
    if backend not in mapping:
        raise ValueError(f"Unknown Sugeno Python-GA backend: {backend!r}")
    return mapping[backend](spec)


def make_mamdani_adapter(backend: str, spec: MamdaniTaskSpec) -> FuzzyModelAdapter:
    mapping = {
        "scikit_fuzzy": ScikitFuzzyMamdaniAdapter,
        "pyfuzzylite_mamdani": PyFuzzyLiteMamdaniAdapter,
        "fuzzylab_mamdani": FuzzyLabMamdaniAdapter,
    }
    if backend not in mapping:
        raise ValueError(f"Unknown Mamdani Python-GA backend: {backend!r}")
    return mapping[backend](spec)
