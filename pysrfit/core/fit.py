"""MINUIT2 single/global fitting and fit-range selection."""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from hashlib import sha256
import re
from typing import Sequence, Tuple, Union

import numpy as np

from ..io.base import CountSpectrum, Spectrum
from ..io.asymmetry import asymmetry_adjacent_covariance, asymmetry_from_components
from ..models import FIT_CHI_SQUARE, FIT_POISSON, FitRecord, FitTrace, Project, RunConfig
from .theory import evaluate_theory


FitData = Union[Spectrum, CountSpectrum]
FitDataset = Tuple[RunConfig, FitData]


@dataclass
class FitResult:
    values: dict[int, float]
    errors: dict[int, float]
    chi2: float | None
    ndf: int
    valid: bool
    run_chi2: list[float] = field(default_factory=list)
    run_points: list[int] = field(default_factory=list)
    automatically_fixed: list[int] = field(default_factory=list)
    fit_method: str = FIT_CHI_SQUARE
    deviance: float | None = None
    run_deviance: list[float] = field(default_factory=list)
    traces: list[FitTrace] = field(default_factory=list)

    def to_record(self) -> FitRecord:
        return FitRecord(
            valid=self.valid, chi2=self.chi2, ndf=self.ndf,
            values=self.values, errors=self.errors,
            run_chi2=self.run_chi2, run_points=self.run_points,
            message="" if self.valid else "MINUIT did not converge to a valid minimum",
            fit_method=self.fit_method, deviance=self.deviance, run_deviance=self.run_deviance,
            traces=self.traces,
        )


_AUXILIARY_DEFINITION = re.compile(
    r"(fun\d+)\s*=\s*(.+)", flags=re.IGNORECASE)
_PARAMETER_NAME = re.compile(r"par(\d+)", flags=re.IGNORECASE)
_MAP_NAME = re.compile(r"map(\d+)", flags=re.IGNORECASE)
_FUNCTION_NAME = re.compile(r"fun\d+", flags=re.IGNORECASE)


def _theory_parameter_indices(
    project: Project,
    mappings: Sequence[Sequence[int]],
) -> set[int]:
    """Return parameter numbers reachable from THEORY and FUNCTIONS."""
    definitions: dict[str, set[str]] = {}
    for raw in project.functions_text.splitlines():
        stripped = raw.split("#", 1)[0].strip()
        if not stripped:
            continue
        match = _AUXILIARY_DEFINITION.fullmatch(stripped)
        if match is None:
            continue
        tree = ast.parse(match.group(2), mode="eval")
        definitions[match.group(1).lower()] = {
            node.id.lower()
            for node in ast.walk(tree)
            if isinstance(node, ast.Name)
        }

    roots = []
    for raw in project.theory.splitlines():
        line = raw.split("#", 1)[0].split("(", 1)[0].strip()
        if not line or line == "+":
            continue
        # Composite two-state lines use | between states and may use * to
        # multiply static functions.  Treat both as separators so every
        # referenced parameter remains reachable by the fitter.
        roots.extend(line.replace("|", " ").replace("*", " ").split()[1:])

    used: set[int] = set()

    def resolve(token: str, mapping: Sequence[int], visited: set[str]) -> None:
        lower = token.lower()
        try:
            used.add(int(lower))
            return
        except ValueError:
            pass
        parameter_match = _PARAMETER_NAME.fullmatch(lower)
        if parameter_match is not None:
            used.add(int(parameter_match.group(1)))
            return
        map_match = _MAP_NAME.fullmatch(lower)
        if map_match is not None:
            position = int(map_match.group(1)) - 1
            if 0 <= position < len(mapping) and mapping[position]:
                used.add(int(mapping[position]))
            return
        if _FUNCTION_NAME.fullmatch(lower) is None or lower in visited:
            return
        visited.add(lower)
        for dependency in definitions.get(lower, ()):
            resolve(dependency, mapping, visited)

    effective_mappings = mappings or [()]
    for mapping in effective_mappings:
        for root in roots:
            resolve(root, mapping, set())
    return used


def used_parameter_indices(
    project: Project,
    datasets: Sequence[FitDataset],
) -> set[int]:
    """Return parameters which affect at least one fitted dataset."""
    used = _theory_parameter_indices(
        project, [_mapping(run) for run, _data in datasets])
    for run, data in datasets:
        if isinstance(data, Spectrum) and "asymmetry_components" in data.metadata:
            for key in ("alpha", "beta"):
                reference = run.asymmetry_parameter_index(key)
                if reference is not None:
                    used.add(reference)
        if isinstance(data, CountSpectrum):
            for key in ("norm", "backgr.fit", "lifetime"):
                if run.tokens(key):
                    used.add(_parameter_reference(run, key))
    return used


def _parameter_reference(run: RunConfig, key: str) -> int:
    tokens = run.tokens(key)
    if not tokens:
        raise ValueError(f"Histogram fittype 0 requires RUN '{key}'")
    try:
        return int(float(tokens[0]))
    except ValueError as exc:
        raise NotImplementedError(f"RUN '{key}' functions are not implemented yet") from exc


def _mapping(run: RunConfig | None) -> list[int]:
    if run is None:
        return []
    try:
        return [int(float(value)) for value in run.tokens("map")]
    except ValueError as exc:
        raise ValueError("RUN map entries must be parameter numbers") from exc


def evaluate_data_model(
    project: Project,
    data: FitData,
    time_us,
    parameter_values: dict[int, float] | None = None,
    *,
    run: RunConfig | None = None,
) -> np.ndarray:
    """Evaluate one run with its own map and histogram settings."""
    values = project.parameter_values() if parameter_values is None else parameter_values
    time = np.asarray(time_us, dtype=float)
    selected_run = run or (project.runs[0] if project.runs else None)
    asymmetry = evaluate_theory(
        project.theory,
        time,
        values,
        project.functions_text,
        _mapping(selected_run),
    )
    if isinstance(data, Spectrum):
        return asymmetry
    if selected_run is None or selected_run.fittype != 0:
        raise ValueError("Count data requires a fittype 0 RUN block")
    norm_index = _parameter_reference(selected_run, "norm")
    if norm_index not in values:
        raise ValueError(f"RUN norm references missing parameter {norm_index}")
    lifetime_tokens = selected_run.tokens("lifetime")
    if lifetime_tokens:
        lifetime_index = _parameter_reference(selected_run, "lifetime")
        if lifetime_index not in values:
            raise ValueError(f"RUN lifetime references missing parameter {lifetime_index}")
        lifetime = values[lifetime_index]
    else:
        lifetime = 2.197019
    if lifetime <= 0:
        raise ValueError("Muon lifetime must be positive")
    background_tokens = selected_run.tokens("backgr.fit")
    if background_tokens:
        background_index = _parameter_reference(selected_run, "backgr.fit")
        if background_index not in values:
            raise ValueError(f"RUN backgr.fit references missing parameter {background_index}")
        background = values[background_index]
    else:
        background = float(data.metadata.get("background_per_packed_bin", 0.0))
    return values[norm_index] * np.exp(-time / lifetime) * (1.0 + asymmetry) + background


def _fit_range(project: Project, run: RunConfig) -> tuple[float, float]:
    tokens = run.tokens("fit")
    if len(tokens) >= 2:
        try:
            return float(tokens[0]), float(tokens[1])
        except ValueError as exc:
            raise ValueError("RUN fit range must contain two numbers") from exc
    # Plot limits are deliberately independent from fitting. With no explicit
    # per-run fit range, use every prepared point.
    return -np.inf, np.inf


def _usable_data(project: Project, run: RunConfig, data: FitData):
    tstart, tstop = _fit_range(project, run)
    if tstop <= tstart:
        raise ValueError(f"Invalid fit range for {run.label or run.source or 'run'}")
    good = (
        (data.time_us >= tstart)
        & (data.time_us <= tstop)
        & np.isfinite(data.values)
        & np.isfinite(data.error)
        & (data.error > 0)
    )
    indices = np.flatnonzero(good)
    return indices, data.time_us[good], data.values[good], data.error[good]


def transform_asymmetry_model_for_alpha(
    model, alpha: float, beta: float = 1.0,
) -> np.ndarray:
    """Map calibrated theory to musrfit's raw asymmetry (F - B) / (F + B).

    The calibrated asymmetry is (alpha*F - B) / (alpha*beta*F + B).
    Transforming the theory keeps the fitted data and weights fixed.
    """
    corrected = np.asarray(model, dtype=float)
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Alpha must be positive")
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("Beta must be positive")
    alpha_beta = alpha * beta
    numerator = (alpha_beta + 1.0) * corrected - (alpha - 1.0)
    denominator = (alpha + 1.0) - (alpha_beta - 1.0) * corrected
    if np.any(~np.isfinite(denominator)) or np.any(np.abs(denominator) < 1e-15):
        raise ValueError("Detector calibration transformation has a zero or nonfinite denominator")
    transformed = numerator / denominator
    if np.any(~np.isfinite(transformed)):
        raise ValueError("Detector calibration transformation produced nonfinite values")
    return transformed


def _counting_error_factor(
    data: FitData, indices: np.ndarray, error: np.ndarray, alpha: float, beta: float,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Factor the tridiagonal counting covariance for fractionally aligned bins."""
    adjacent = (
        asymmetry_adjacent_covariance(data, alpha, beta) if isinstance(data, Spectrum)
        else data.metadata.get("adjacent_covariance")
    )
    if adjacent is None or len(indices) < 2:
        return error, None
    off_diagonal = adjacent[indices[:-1]] * (np.diff(indices) == 1)
    if not np.any(off_diagonal):
        return error, None
    diagonal = error.copy()
    sub_diagonal = np.empty_like(off_diagonal)
    for i, covariance in enumerate(off_diagonal):
        sub_diagonal[i] = covariance / diagonal[i]
        pivot = error[i + 1]**2 - sub_diagonal[i]**2
        if not np.isfinite(pivot) or pivot <= 0:
            raise ValueError("Fractional t0 counting covariance is singular. Try increasing fit packing.")
        diagonal[i + 1] = np.sqrt(pivot)
    return diagonal, sub_diagonal


def _weighted_residual(
    residual: np.ndarray, diagonal: np.ndarray, sub_diagonal: np.ndarray | None,
) -> np.ndarray:
    weighted = residual / diagonal
    if sub_diagonal is not None:
        for i, coefficient in enumerate(sub_diagonal):
            weighted[i + 1] -= coefficient / diagonal[i + 1] * weighted[i]
    return weighted


def _poisson_counts(run: RunConfig, data: FitData, counts: np.ndarray) -> None:
    if run.fittype != 0 or not isinstance(data, CountSpectrum):
        raise ValueError("Poisson maximum likelihood requires Single histogram counts for every run")
    if run.dead_time_enabled or data.metadata.get("dead_time_corrected"):
        raise ValueError("Poisson maximum likelihood requires counts without dead-time correction")
    if data.metadata.get("fractional_bin_alignment") or "adjacent_covariance" in data.metadata:
        raise ValueError("Poisson maximum likelihood requires whole-bin detector alignment")
    if np.any(~np.isfinite(counts)) or np.any(counts < 0) or np.any(counts != np.floor(counts)):
        raise ValueError("Poisson maximum likelihood requires nonnegative integer counts")


_INVALID_OBJECTIVE = 1e100


def _poisson_deviance_terms(observed: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """Per-bin contributions to twice the log-likelihood difference."""
    positive = observed > 0
    n, mu = observed[positive], expected[positive]
    delta = mu - n
    # log1p retains precision when mu and n are nearly equal.
    near = np.abs(delta) < 0.5 * n
    log_ratio = np.empty_like(n)
    log_ratio[near] = np.log1p(delta[near] / n[near])
    log_ratio[~near] = np.log(mu[~near]) - np.log(n[~near])
    terms = 2.0 * expected
    terms[positive] = 2.0 * np.maximum(delta - n * log_ratio, 0)
    return terms


@dataclass
class _PreparedRun:
    run: RunConfig
    data: FitData
    time: np.ndarray
    observed: np.ndarray
    diagonal: np.ndarray | None = None
    sub_diagonal: np.ndarray | None = None
    references: dict[str, int] = field(default_factory=dict)

    def prediction(self, model: np.ndarray, values: dict[int, float]) -> np.ndarray | None:
        if self.references:
            try:
                return transform_asymmetry_model_for_alpha(
                    model, values.get(self.references.get("alpha"), 1.0),
                    values.get(self.references.get("beta"), 1.0))
            except ValueError:
                return None
        if self.diagonal is None and (
            np.any(~np.isfinite(model)) or np.any(model < 0)
            or np.any(model[self.observed > 0] <= 0)
        ):
            return None
        return model

    def residuals(self, model: np.ndarray) -> np.ndarray:
        if self.diagonal is None:
            return np.sign(self.observed - model) * np.sqrt(
                _poisson_deviance_terms(self.observed, model))
        return _weighted_residual(self.observed - model, self.diagonal, self.sub_diagonal)

    def trace(self, fitted: np.ndarray, residuals: np.ndarray) -> FitTrace:
        # Compare likelihood inputs directly. Paths, labels, and model parameters
        # can differ while the observations and their weights are identical.
        hasher = sha256(f"pysrfit-fit-observations-v1:{self.data.kind}".encode())
        for array in (self.time, self.observed, self.diagonal, self.sub_diagonal):
            if array is None:
                hasher.update(b"-")
            else:
                canonical = np.asarray(array, dtype="<f8")
                hasher.update(f"{canonical.size}:".encode())
                hasher.update(canonical.tobytes())
        return FitTrace(
            hasher.hexdigest(), self.run.label or self.run.source,
            self.time.tolist(), residuals.tolist(),
            observed=self.observed.tolist(), fitted=fitted.tolist(), data_kind=self.data.kind,
        )


def fit_global(project: Project, datasets: Sequence[FitDataset]) -> FitResult:
    """Fit all datasets with one unique project parameter vector."""
    try:
        from iminuit import Minuit
    except ImportError as exc:
        raise RuntimeError("Fitting requires iminuit: pip install iminuit") from exc
    if not project.parameters:
        raise ValueError("No model parameters")
    if not datasets:
        raise ValueError("No fit-ready runs")
    if project.fit_method not in (FIT_CHI_SQUARE, FIT_POISSON):
        raise ValueError(f"Unknown fit method {project.fit_method!r}")
    poisson = project.fit_method == FIT_POISSON

    pars = sorted(project.parameters, key=lambda parameter: parameter.index)
    names = [f"p{parameter.index}" for parameter in pars]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate parameter indices")
    used_indices = used_parameter_indices(project, datasets)
    automatically_fixed = [
        parameter.index
        for parameter in pars
        if not parameter.fixed and parameter.index not in used_indices
    ]
    automatically_fixed_set = set(automatically_fixed)
    prepared = []
    total_points = 0
    parameter_by_index = {parameter.index: parameter for parameter in pars}
    for run, data in datasets:
        if poisson:
            start, stop = _fit_range(project, run)
            if not start < stop:
                raise ValueError(f"Invalid fit range for {run.label or run.source or 'run'}")
            mask = (data.time_us >= start) & (data.time_us <= stop)
            t, y = data.time_us[mask], data.values[mask]
            _poisson_counts(run, data, y)
            if not len(t):
                raise ValueError(f"No usable points for {run.label or run.source or 'run'}")
            prepared.append(_PreparedRun(run, data, t, y))
            total_points += len(t)
            continue
        indices, t, y, error = _usable_data(project, run, data)
        if not len(t):
            raise ValueError(f"No usable points for {run.label or run.source or 'run'}")
        has_components = isinstance(data, Spectrum) and "asymmetry_components" in data.metadata
        references = {}
        if isinstance(data, Spectrum):
            for key in ("alpha", "beta"):
                reference = run.asymmetry_parameter_index(key)
                if reference is None:
                    continue
                parameter = parameter_by_index.get(reference)
                if parameter is None:
                    raise ValueError(f"RUN {key} references missing parameter {reference}")
                if has_components:
                    references[key] = reference
                elif not parameter.fixed or (key == "beta" and parameter.value != 1.0):
                    raise ValueError(f"RUN {key} correction requires raw detector histograms")
        weights_alpha = float(data.metadata.get("alpha", 1.0))
        weights_beta = float(data.metadata.get("beta", 1.0))
        if references:
            # Keep the experimental values and statistical weights fixed
            # throughout minimization. Alpha and beta act on the model below.
            reference_y, reference_error = asymmetry_from_components(data, 1.0)
            y = reference_y[indices]
            error = reference_error[indices]
            weights_alpha = weights_beta = 1.0
        diagonal, sub_diagonal = _counting_error_factor(
            data, indices, error, weights_alpha, weights_beta)
        prepared.append(_PreparedRun(run, data, t, y, diagonal, sub_diagonal, references))
        total_points += len(t)
    def contributions(values, *, save_traces=False):
        parameter_values = {
            parameter.index: float(value)
            for parameter, value in zip(pars, values)
        }
        statistics, traces = [], []
        for dataset in prepared:
            model = evaluate_data_model(
                project, dataset.data, dataset.time, parameter_values, run=dataset.run)
            prediction = dataset.prediction(model, parameter_values)
            if prediction is None:
                statistics.append(_INVALID_OBJECTIVE)
                continue
            residuals = dataset.residuals(prediction)
            statistic = float(np.dot(residuals, residuals))
            statistics.append(statistic if np.isfinite(statistic) else _INVALID_OBJECTIVE)
            if save_traces and statistic < _INVALID_OBJECTIVE:
                traces.append(dataset.trace(prediction, residuals))
        return statistics, traces

    def objective(*values):
        return float(sum(contributions(values)[0]))

    minimizer = Minuit(objective, *[parameter.value for parameter in pars], name=names)
    # The Poisson deviance is -2 log L plus a constant, so a rise of one
    # corresponds to one standard error, as it does for the chi-square cost.
    minimizer.errordef = Minuit.LEAST_SQUARES
    for parameter, name in zip(pars, names):
        minimizer.fixed[name] = (
            parameter.fixed or parameter.index in automatically_fixed_set)
        if parameter.lower is not None or parameter.upper is not None:
            minimizer.limits[name] = (parameter.lower, parameter.upper)
        if parameter.step > 0:
            minimizer.errors[name] = parameter.step
    free_n = minimizer.nfit
    if total_points <= free_n:
        raise ValueError("Too few usable data points for the number of free parameters")
    minimizer.migrad()
    if minimizer.valid and free_n:
        minimizer.hesse()
    fitted_values = [float(minimizer.values[name]) for name in names]
    run_statistics, traces = contributions(fitted_values, save_traces=minimizer.valid)
    statistic = float(sum(run_statistics))
    return FitResult(
        values={parameter.index: value for parameter, value in zip(pars, fitted_values)},
        errors={
            parameter.index: (
                0.0 if minimizer.fixed[name]
                else float(minimizer.errors[name]))
            for parameter, name in zip(pars, names)
        },
        chi2=None if poisson else statistic,
        ndf=total_points - free_n,
        valid=bool(minimizer.valid and np.isfinite(statistic)
                   and all(value < _INVALID_OBJECTIVE for value in run_statistics)),
        run_chi2=[] if poisson else run_statistics,
        run_points=[len(item.time) for item in prepared],
        automatically_fixed=automatically_fixed,
        fit_method=project.fit_method,
        deviance=statistic if poisson else None,
        run_deviance=run_statistics if poisson else [],
        traces=traces if len(traces) == len(prepared) else [],
    )
