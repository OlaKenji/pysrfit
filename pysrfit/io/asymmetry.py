"""Prepare aligned asymmetry or raw-count data from facility-neutral histograms.

The RUN vocabulary follows musrfit: detector numbers are one-based, detector
groups may use ranges, t0 values align grouped histograms, and fittype 0/2
select raw-histogram/asymmetry preparation respectively.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import zip_longest
import math
import re

import numpy as np

from .base import CountSpectrum, HistogramRun, Spectrum
from .dead_time import correct_detector_bins, dead_time_factors
from ..models import AddedRun, RunConfig


_INTEGER_RANGE = re.compile(r"^(\d+)-(\d+)$")

# Accelerator periods in ns from musrfit's PMusr.h.
_BEAM_PERIOD_NS = {"psi": 19.75, "triumf": 43.37}


def background_beam_period_ns(run: RunConfig, data: HistogramRun | None) -> float | None:
    facility = (data.metadata.get("facility") if data is not None else None) or run.facility
    return _BEAM_PERIOD_NS.get(str(facility).strip().casefold())


def default_background_alignment(run: RunConfig, data: HistogramRun | None = None) -> bool:
    return (run.fittype == 2 and not run.tokens("backgr.fix")
            and background_beam_period_ns(run, data) is not None)


def _background_period_ns(run: RunConfig, data: HistogramRun) -> float | None:
    if not run.align_background_to_beam_periods:
        return None
    period = background_beam_period_ns(run, data)
    if period is None:
        raise ValueError("Beam-period background alignment requires PSI or TRIUMF data")
    return period


def detector_group(data: HistogramRun, references: Sequence[str | int]) -> list[int]:
    """Resolve musrfit-style detector numbers/ranges or detector names to array indices."""
    expanded: list[str | int] = []
    for reference in references:
        match = _INTEGER_RANGE.match(str(reference).strip())
        if match:
            start, stop = map(int, match.groups())
            if stop < start:
                raise ValueError(f"Descending detector range {reference!r}")
            expanded.extend(range(start, stop + 1))
        else:
            expanded.append(reference)
    if not expanded:
        raise ValueError("At least one detector must be selected")
    indices = [data.detector_index(reference) for reference in expanded]
    if len(set(indices)) != len(indices):
        raise ValueError("A detector may appear only once in a group")
    return indices


def _numbers(run: RunConfig, key: str, length: int | None = None, *, default=None) -> list[float]:
    tokens = run.tokens(key)
    if not tokens:
        if default is not None:
            return list(default)
        raise ValueError(f"RUN requires '{key}'")
    values = [float(token) for token in tokens]
    if length is not None and len(values) < length:
        raise ValueError(f"RUN '{key}' requires at least {length} entries")
    return values


def _metadata_t0(data: HistogramRun, indices: Sequence[int]) -> list[float]:
    result = [data.detectors[index].t0_bin for index in indices]
    if any(value is None for value in result):
        missing = [data.detectors[index].name for index, value in zip(indices, result) if value is None]
        examples = ", ".join(missing[:3])
        suffix = f" and {len(missing) - 3} more" if len(missing) > 3 else ""
        raise ValueError(
            "No t0 supplied and detector metadata has no usable t0 for "
            f"{examples}{suffix}")
    return [float(value) for value in result]


def detector_order(forward_count: int, backward_count: int):
    """Alternate forward and backward detector positions, then list any remainder."""
    for forward, backward in zip_longest(range(forward_count), range(backward_count)):
        if forward is not None:
            yield "forward", forward
        if backward is not None:
            yield "backward", backward


def _t0_groups(
    data: HistogramRun,
    run: RunConfig,
    forward: Sequence[int],
    backward: Sequence[int] = (),
) -> tuple[list[float], list[float]]:
    tokens = _numbers(run, "t0", default=[])
    if not tokens:
        return _metadata_t0(data, forward), _metadata_t0(data, backward)
    if len(tokens) == 1:
        # A scalar time zero is a convenient override for detector banks whose
        # histograms share the same prompt channel.
        return [tokens[0]] * len(forward), [tokens[0]] * len(backward)
    if len(tokens) != len(forward) + len(backward):
        raise ValueError(
            "Enter one t0 for all detectors or one per detector. For asymmetry, "
            "alternate forward and backward, then list t0 for any remaining detectors.")
    groups = {"forward": [], "backward": []}
    for (role, _), value in zip(detector_order(len(forward), len(backward)), tokens):
        groups[role].append(value)
    return groups["forward"], groups["backward"]


def _bin_shift(value: float) -> tuple[int, float]:
    nearest = round(value)
    if abs(value - nearest) < 1e-8:
        return nearest, 0.0
    lower = math.floor(value)
    return lower, value - lower


@dataclass
class _DetectorGroup:
    data: HistogramRun
    indices: list[int]
    t0: list[float]
    factors: dict[int, float]


def _packed_group(
    data: HistogramRun,
    indices: Sequence[int],
    t0_values: Sequence[float],
    reference_t0: float,
    start: int,
    stop: int,
    packing: int,
    factors: dict[int, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rebin onto the reference histogram's grid using raw-bin overlaps."""
    if packing < 1:
        raise ValueError("packing must be at least one")
    points = (stop - start + 1) // packing
    if points < 1:
        raise ValueError("Packing is larger than the available data")
    count = points * packing
    result = np.zeros(points, dtype=float)
    variance = np.zeros_like(result)
    adjacent_covariance = np.zeros(points - 1, dtype=float)
    for index, detector_t0 in zip(indices, t0_values):
        shift, fraction = _bin_shift(detector_t0 - reference_t0)
        first = start + shift
        end = first + count + (fraction > 0)
        if first < 0 or end > data.counts.shape[1]:
            raise ValueError("Detector grouping/t0 alignment runs outside a histogram")
        channels = np.arange(first, end)
        values, variances = correct_detector_bins(
            data.counts[index, first:end], factors.get(index, 0.0),
            data.detectors[index].number, channels,
        )
        blocks = values[:count].reshape(-1, packing)
        variance_blocks = variances[:count].reshape(-1, packing)
        if fraction == 0:
            result += blocks.sum(axis=1)
            variance += variance_blocks.sum(axis=1)
            continue
        # Interior raw bins enter each packed point once. The two edge
        # bins contribute by overlap, and neighbors share one edge bin.
        right = values[packing::packing]
        right_variance = variances[packing::packing]
        left_weight = 1.0 - fraction
        result += (blocks[:, 1:].sum(axis=1)
                   + left_weight * blocks[:, 0] + fraction * right)
        variance += (variance_blocks[:, 1:].sum(axis=1)
                     + left_weight**2 * variance_blocks[:, 0]
                     + fraction**2 * right_variance)
        adjacent_covariance += fraction * left_weight * right_variance[:-1]
    return result, variance, adjacent_covariance


def _sum_groups(
    groups: list[_DetectorGroup], reference_t0: float, start: int, stop: int, packing: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    primary = groups[0]
    counts, variance, covariance = _packed_group(
        primary.data, primary.indices, primary.t0, reference_t0, start, stop, packing, primary.factors)
    for group in groups[1:]:
        added_counts, added_variance, added_covariance = _packed_group(
            group.data, group.indices, group.t0, reference_t0, start, stop, packing, group.factors)
        counts += added_counts
        variance += added_variance
        covariance += added_covariance
    return counts, variance, covariance


def _source_groups(
    data: HistogramRun, run: RunConfig, forward: list[int], backward: list[int],
    added: Sequence[tuple[AddedRun, HistogramRun]],
) -> tuple[list[_DetectorGroup], list[_DetectorGroup]]:
    f_t0, b_t0 = _t0_groups(data, run, forward, backward)
    factors = dead_time_factors(data, run, forward + backward)
    forward_groups = [_DetectorGroup(data, forward, f_t0, factors)]
    backward_groups = [_DetectorGroup(data, backward, b_t0, factors)] if backward else []
    for config, raw in added:
        try:
            for key in ("facility", "instrument", "format"):
                primary = str(data.metadata.get(key, "")).casefold()
                secondary = str(raw.metadata.get(key, "")).casefold()
                if primary and secondary and primary != secondary:
                    raise ValueError(f"{key} does not match the primary run")
            if not math.isclose(data.channel_width_us, raw.channel_width_us, rel_tol=1e-6):
                raise ValueError("raw time-bin width does not match the primary run")

            def matching_indices(indices: list[int]) -> list[int]:
                matched = [raw.detector_index(data.detectors[index].number) for index in indices]
                for primary_index, added_index in zip(indices, matched):
                    if (data.detectors[primary_index].name.strip().casefold()
                            != raw.detectors[added_index].name.strip().casefold()):
                        raise ValueError(
                            f"detector {data.detectors[primary_index].number} has a different layout")
                return matched

            added_forward = matching_indices(forward)
            added_backward = matching_indices(backward)
            added_config = RunConfig(
                options={"t0": config.t0},
                dead_time_enabled=run.dead_time_enabled,
                dead_time_table_us=run.dead_time_table_us,
            )
            f_t0, b_t0 = _t0_groups(raw, added_config, added_forward, added_backward)
            if run.dead_time_enabled and raw.metadata.get("good_frames") is None:
                raise ValueError("the data file must supply its own good-frame count for dead-time correction")
            factors = dead_time_factors(raw, added_config, added_forward + added_backward)
        except ValueError as exc:
            raise ValueError(f"Added run {config.source}: {exc}") from exc
        forward_groups.append(_DetectorGroup(raw, added_forward, f_t0, factors))
        if backward:
            backward_groups.append(_DetectorGroup(raw, added_backward, b_t0, factors))
    return forward_groups, backward_groups


def _reference_channel_bounds(
    data: HistogramRun,
    reference_t0: float,
    groups: list[_DetectorGroup],
) -> tuple[int, int]:
    if not math.isfinite(reference_t0):
        raise ValueError("t0 must be finite")
    lower, upper = math.floor(reference_t0), data.counts.shape[1] - 1
    for group in groups:
        maximum = group.data.counts.shape[1] - 1
        for value in group.t0:
            if not math.isfinite(value) or not 0 <= value <= maximum:
                raise ValueError(f"t0 must be a finite bin between 0 and {maximum}")
            shift, fraction = _bin_shift(value - reference_t0)
            lower = max(lower, -shift)
            upper = min(upper, maximum - shift - (fraction > 0))
    return lower, upper


def _range_from_metadata(data: HistogramRun, index: int) -> tuple[int, int] | None:
    detector = data.detectors[index]
    if detector.first_good_bin is None or detector.last_good_bin is None:
        return None
    return detector.first_good_bin, min(detector.last_good_bin, data.counts.shape[1] - 1)


def _background(
    groups: list[_DetectorGroup],
    start: int,
    stop: int,
    period_ns: float | None = None,
) -> tuple[float, float, list[int]]:
    reference = groups[0]
    if not 0 <= start <= stop < reference.data.counts.shape[1]:
        raise ValueError("Background bin range is outside the reference histogram")
    if len(groups) > 1 or period_ns is not None:
        # Find the common exposure before rounding the window to beam periods.
        for group in groups:
            for value in group.t0:
                shift, fraction = _bin_shift(value - reference.t0[0])
                start = max(start, -shift)
                stop = min(stop, group.data.counts.shape[1] - 1 - shift - (fraction > 0))
        if stop < start:
            raise ValueError("No common background bins after aligning the histograms")
    size = stop - start + 1
    if period_ns is not None:
        bins_per_period = period_ns / (1000.0 * reference.data.channel_width_us)
        periods = math.floor(size / bins_per_period + 1e-10)
        if periods:
            size = max(1, min(size, round(periods * bins_per_period)))
            stop = start + size - 1
    values, variances, _ = _sum_groups(groups, reference.t0[0], start, stop, size)
    return float(values[0]) / size, float(variances[0]) / size**2, [start, stop]


def asymmetry_from_components(
    spectrum: Spectrum,
    alpha: float,
    beta: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Recalculate asymmetry and uncertainty from cached detector components."""
    components = spectrum.metadata.get("asymmetry_components")
    if not isinstance(components, dict):
        raise ValueError("Asymmetry spectrum has no raw detector components")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Alpha must be positive")
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("Beta must be positive")
    forward = np.asarray(components["forward"], dtype=float)
    backward = np.asarray(components["backward"], dtype=float)
    forward_variance = np.asarray(components["forward_variance"], dtype=float)
    backward_variance = np.asarray(components["backward_variance"], dtype=float)
    denominator = alpha * beta * forward + backward
    if not np.all(np.isfinite(denominator)):
        raise ValueError("Nonfinite asymmetry denominator after background subtraction")
    nonzero = denominator != 0
    # musrfit uses A = 0 and uncertainty = 1 for an exactly zero sum.
    asymmetry = np.divide(
        alpha * forward - backward, denominator, out=np.zeros_like(denominator), where=nonzero)
    derivative_forward, derivative_backward = _asymmetry_derivatives(
        forward, backward, alpha, beta, denominator)
    variance = (
        derivative_forward**2 * forward_variance
        + derivative_backward**2 * backward_variance
    )
    variance[~nonzero] = 1.0
    if np.any(~np.isfinite(variance)) or np.any(variance <= 0):
        raise ValueError("Nonpositive asymmetry variance")
    return asymmetry, np.sqrt(variance)


def _asymmetry_derivatives(forward, backward, alpha, beta, denominator):
    factor = np.divide(
        alpha * (1.0 + beta), denominator**2,
        out=np.zeros_like(denominator), where=denominator != 0)
    return factor * backward, -factor * forward


def asymmetry_adjacent_covariance(
    spectrum: Spectrum, alpha: float, beta: float = 1.0,
) -> np.ndarray | None:
    """Counting covariance between neighboring asymmetry points."""
    components = spectrum.metadata.get("asymmetry_components", {})
    if "forward_adjacent_covariance" not in components:
        return None
    forward, backward = components["forward"], components["backward"]
    denominator = alpha * beta * forward + backward
    df, db = _asymmetry_derivatives(forward, backward, alpha, beta, denominator)
    return (df[:-1] * df[1:] * components["forward_adjacent_covariance"]
            + db[:-1] * db[1:] * components["backward_adjacent_covariance"])


def make_asymmetry(
    data: HistogramRun, run: RunConfig, alpha: float = 1.0, *,
    beta: float = 1.0,
    added: Sequence[tuple[AddedRun, HistogramRun]] = (),
) -> Spectrum:
    """Build a musrfit type-2 forward/backward asymmetry spectrum."""
    if run.fittype != 2:
        raise ValueError(f"Asymmetry preparation requires fittype 2, got {run.fittype}")
    forward = detector_group(data, run.tokens("forward"))
    backward = detector_group(data, run.tokens("backward"))
    if set(forward) & set(backward):
        raise ValueError("Forward and backward detector groups must not overlap")
    forward_groups, backward_groups = _source_groups(data, run, forward, backward, added)
    forward_t0, backward_t0 = forward_groups[0].t0, backward_groups[0].t0
    reference_t0 = forward_t0[0]
    lower, upper = _reference_channel_bounds(data, reference_t0, forward_groups + backward_groups)
    shift, fraction = _bin_shift(backward_t0[0] - reference_t0)
    data_range = [int(value) for value in _numbers(run, "data", default=[])]
    if data_range:
        if len(data_range) < 4:
            raise ValueError("Asymmetry data range needs forward-first/last and backward-first/last")
        lower = max(lower, data_range[0], data_range[2] - shift)
        upper = min(upper, data_range[1], data_range[3] - shift - (fraction > 0))
    else:
        forward_good = _range_from_metadata(data, forward[0])
        backward_good = _range_from_metadata(data, backward[0])
        if forward_good and backward_good:
            lower = max(lower, forward_good[0], backward_good[0] - shift)
            upper = min(upper, forward_good[1], backward_good[1] - shift - (fraction > 0))
    if upper < lower:
        raise ValueError("Empty overlap after applying t0 and data ranges")
    packing = int(_numbers(run, "packing", default=[1])[0])
    packed_forward, forward_variance, forward_cov = _sum_groups(
        forward_groups, reference_t0, lower, upper, packing)
    packed_backward, backward_variance, backward_cov = _sum_groups(
        backward_groups, reference_t0, lower, upper, packing)

    background_bins = {}
    fixed_background = _numbers(run, "backgr.fix", default=[])
    if fixed_background:
        if len(fixed_background) < 2:
            raise ValueError("backgr.fix needs forward and backward values")
        background_forward, background_backward = fixed_background[:2]
        variance_forward = variance_backward = 0.0
    else:
        ranges = [int(value) for value in _numbers(run, "background", 4)]
        period_ns = _background_period_ns(run, data)
        background_forward, variance_forward, background_bins["forward"] = _background(
            forward_groups, ranges[0], ranges[1], period_ns)
        background_backward, variance_backward, background_bins["backward"] = _background(
            backward_groups, ranges[2], ranges[3], period_ns)

    corrected_forward = packed_forward - packing * background_forward
    corrected_backward = packed_backward - packing * background_backward
    forward_variance += packing**2 * variance_forward
    backward_variance += packing**2 * variance_backward
    time = (lower - reference_t0 + (packing - 1) / 2
            + np.arange(len(packed_forward)) * packing) * data.channel_width_us
    t0_groups = {"forward": forward_t0, "backward": backward_t0}
    metadata = {
        **data.metadata,
        "derived": "asymmetry", "fit_type": 2, "alpha": alpha, "beta": beta, "packing": packing,
        "dead_time_corrected": run.dead_time_enabled,
        "forward": [data.detectors[index].number for index in forward],
        "backward": [data.detectors[index].number for index in backward],
        "t0": [t0_groups[role][position]
               for role, position in detector_order(len(forward), len(backward))],
        "background": [background_forward, background_backward],
        "background_bins_used": background_bins,
        "asymmetry_components": {
            "forward": corrected_forward,
            "backward": corrected_backward,
            "forward_variance": forward_variance,
            "backward_variance": backward_variance,
        },
    }
    if np.any(forward_cov) or np.any(backward_cov):
        metadata["asymmetry_components"].update(
            forward_adjacent_covariance=forward_cov, backward_adjacent_covariance=backward_cov)
    if added:
        metadata["summed_run_count"] = 1 + len(added)
    placeholder = Spectrum(
        time,
        np.zeros_like(time, dtype=float),
        np.ones_like(time, dtype=float),
        metadata,
    )
    asymmetry, error = asymmetry_from_components(placeholder, alpha, beta)
    placeholder.asymmetry = asymmetry
    placeholder.error = error
    return placeholder


def make_histogram(
    data: HistogramRun, run: RunConfig, *,
    added: Sequence[tuple[AddedRun, HistogramRun]] = (),
) -> CountSpectrum:
    """Build packed counts for a musrfit type-0 single-histogram fit."""
    if run.fittype != 0:
        raise ValueError(f"Histogram preparation requires fittype 0, got {run.fittype}")
    forward = detector_group(data, run.tokens("forward"))
    groups, _ = _source_groups(data, run, forward, [], added)
    forward_t0 = groups[0].t0
    reference_t0 = forward_t0[0]
    lower, upper = _reference_channel_bounds(data, reference_t0, groups)
    data_range = [int(value) for value in _numbers(run, "data", default=[])]
    if data_range:
        if len(data_range) < 2:
            raise ValueError("Single-histogram data range needs first and last channel")
        lower = max(lower, data_range[0])
        upper = min(upper, data_range[1])
    else:
        good = _range_from_metadata(data, forward[0])
        if good:
            lower = max(lower, good[0])
            upper = min(upper, good[1])
    if upper < lower:
        raise ValueError("Empty histogram range after applying t0 and data range")
    packing = int(_numbers(run, "packing", default=[1])[0])
    packed, packed_variance, adjacent_cov = _sum_groups(
        groups, reference_t0, lower, upper, packing)

    background_bins = {}
    fixed_background = _numbers(run, "backgr.fix", default=[])
    if fixed_background:
        background = fixed_background[0] * packing
    else:
        ranges = [int(value) for value in _numbers(run, "background", default=[])]
        background = 0.0
        if len(ranges) >= 2:
            background, _, background_bins["forward"] = _background(
                groups, ranges[0], ranges[1], _background_period_ns(run, data))
            background *= packing
    time = (lower - reference_t0 + (packing - 1) / 2
            + np.arange(len(packed)) * packing) * data.channel_width_us
    metadata = {
        **data.metadata,
        "derived": "histogram", "fit_type": 0, "packing": packing,
        "dead_time_corrected": run.dead_time_enabled,
        "fractional_bin_alignment": any(
            _bin_shift(t0 - reference_t0)[1] != 0.0 for group in groups for t0 in group.t0),
        "forward": [data.detectors[index].number for index in forward],
        "t0": forward_t0,
        "background_per_packed_bin": background,
        "background_bins_used": background_bins,
    }
    if np.any(adjacent_cov):
        metadata["adjacent_covariance"] = adjacent_cov
    if added:
        metadata["summed_run_count"] = 1 + len(added)
    return CountSpectrum(time, packed, np.sqrt(np.maximum(packed_variance, 1.0)), metadata)


def prepare_run_data(
    data: HistogramRun,
    run: RunConfig,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    added: Sequence[tuple[AddedRun, HistogramRun]] = (),
) -> Spectrum | CountSpectrum:
    if len(added) != len(run.added_runs):
        raise ValueError("Load all added run files before processing the sum")
    if run.fittype == 2:
        return make_asymmetry(data, run, alpha, beta=beta, added=added)
    if run.fittype == 0:
        return make_histogram(data, run, added=added)
    raise NotImplementedError(
        f"fittype {run.fittype} is not implemented; supported data fits are 0 and 2")

