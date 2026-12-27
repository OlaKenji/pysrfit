"""Detector calibration and count-loss correction for pulsed muon data."""
from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..models import RunConfig
from .base import HistogramRun


def read_dead_time_csv(path: Path) -> dict[str, float]:
    """Read detector numbers and dead times in microseconds."""
    table = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows, [])
        if [column.strip().lower() for column in header] != ["detector", "dead_time_us"]:
            raise ValueError("Calibration CSV needs the header: detector,dead_time_us")
        for row in rows:
            if not row or not any(column.strip() for column in row):
                continue
            try:
                number, dead_time = row
                detector = int(number)
                value = float(dead_time)
                if detector < 1 or not np.isfinite(value) or value < 0:
                    raise ValueError
            except ValueError as exc:
                raise ValueError(
                    f"Calibration CSV line {rows.line_num} needs a positive detector "
                    "number and a finite, nonnegative dead time in μs") from exc
            key = str(detector)
            if key in table:
                raise ValueError(f"Duplicate detector {detector} in calibration CSV")
            table[key] = value
    if not table:
        raise ValueError("Calibration CSV has no detector rows")
    return table


def dead_time_factors(
    data: HistogramRun, run: RunConfig, indices: Sequence[int],
) -> dict[int, float]:
    if not run.dead_time_enabled:
        return {}
    if data.metadata.get("explicit_detector_mapping"):
        raise ValueError("Dead-time correction requires raw spectra with one detector "
                         "per spectrum and matching detector and spectrum numbers.")

    frames = run.dead_time_good_frames
    if frames is None:
        frames = data.metadata.get("good_frames")
    if not isinstance(frames, (int, np.integer)) or isinstance(frames, bool) or frames <= 0:
        raise ValueError("Dead-time correction requires the number of good frames. "
                         "Enter it in the dead-time settings if the file lacks it.")

    exposure = frames * data.channel_width_us
    factors = {}
    for index in indices:
        detector = data.detectors[index]
        if run.dead_time_table_us:
            dead_time = run.dead_time_table_us.get(str(detector.number))
        else:
            dead_time = detector.metadata.get("dead_time_us")
        if dead_time is None:
            raise ValueError(f"No dead-time calibration for detector {detector.number}. "
                             "Load a calibration CSV covering all selected detectors.")
        if not np.isfinite(dead_time) or dead_time < 0:
            raise ValueError(f"Invalid dead-time calibration for detector {detector.number}")
        factors[index] = dead_time / exposure
    return factors


def correct_detector_bins(
    counts: np.ndarray, factor: float, detector: int, channels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return corrected counts and propagated counting variance."""
    if factor == 0:
        return counts, counts
    denominator = 1.0 - counts * factor
    saturated = np.flatnonzero(denominator <= 0)
    if saturated.size:
        channel = channels[saturated[0]]
        raise ValueError(
            f"Dead-time correction is saturated for detector {detector}, raw bin {channel}. "
            "Check the calibration and good-frame count, or exclude the saturated bins.")
    # d(M / (1 - k*M))/dM = (1 - k*M)^-2, with raw counting variance M.
    return counts / denominator, counts / denominator**4
