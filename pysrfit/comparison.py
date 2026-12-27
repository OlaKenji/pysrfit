"""Compare saved fits using their original observations and residuals."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, log
from pathlib import Path
from typing import Iterable

from .models import FIT_CHI_SQUARE, FIT_POISSON, FitTrace, Project


@dataclass(frozen=True)
class ComparedFit:
    path: Path
    traces: tuple[FitTrace, ...]
    points: int
    free_parameters: int
    ndf: int
    statistic: float
    aic: float
    aicc: float | None
    bic: float


def compare_fits(paths: Iterable[str | Path]) -> tuple[str, list[ComparedFit]]:
    """Return scores relative to a common likelihood constant, sorted by AIC."""
    paths = list(dict.fromkeys(Path(path).expanduser().resolve() for path in paths))
    if len(paths) < 2:
        raise ValueError("Select at least two different fitted projects.")
    reference_ids = None
    reference_path = None
    method = None
    fits = []
    for path in paths:
        try:
            record = Project.load(path).last_fit
            if record is None or not record.valid:
                raise ValueError("No successful saved fit. Fit and save the project first.")
            if not record.traces:
                raise ValueError("This fit predates comparison records. Fit and save it again.")
            if record.fit_method not in (FIT_CHI_SQUARE, FIT_POISSON):
                raise ValueError("Unknown fit method.")
            statistic = record.chi2 if record.fit_method == FIT_CHI_SQUARE else record.deviance
            ndf = record.ndf
            if [len(trace.time_us) for trace in record.traces] != record.run_points or any(
                len(trace.time_us) != len(trace.residuals) for trace in record.traces
            ):
                raise ValueError("Incomplete saved residuals. Fit and save the project again.")
            n = sum(record.run_points)
            if ndf is None or not 0 < ndf <= n or statistic is None or not isfinite(statistic):
                raise ValueError("The saved fit has incomplete statistics.")
            # Sort by likelihood inputs so run order in different projects is immaterial.
            traces = tuple(sorted(record.traces, key=lambda trace: trace.observation_id))
            observation_ids = tuple(trace.observation_id for trace in traces)
            if reference_ids is None:
                reference_ids, method, reference_path = observation_ids, record.fit_method, path
            if record.fit_method != method:
                raise ValueError(f"Fit method differs from {reference_path.name}. Select fits with one likelihood.")
            if observation_ids != reference_ids:
                raise ValueError(
                    f"Fit observations or weights differ from {reference_path.name}. "
                    "Use identical data, detector processing, packing and fit bins.")
            k = n - ndf
            aic = statistic + 2 * k
            aicc = aic + 2 * k * (k + 1) / (n - k - 1) if n > k + 1 else None
            fits.append(ComparedFit(
                path, traces, n, k, ndf, statistic, aic, aicc, statistic + k * log(n),
            ))
        except (ValueError, OSError, TypeError, KeyError) as exc:
            raise ValueError(f"{path.name} — {exc}") from exc
    return method, sorted(fits, key=lambda fit: fit.aic)
