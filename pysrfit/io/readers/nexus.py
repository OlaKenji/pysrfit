"""Reader for NeXus muon histograms and generic NXdata spectra."""
from __future__ import annotations

from io import BytesIO
from operator import index
from pathlib import Path
from typing import Any

import numpy as np

from ..base import DetectorInfo, HistogramRun, Spectrum, UnsupportedFormatError


_HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
_HDF4_MAGIC = b"\x0e\x03\x13\x01"
_SUFFIXES = {".nxs", ".nexus", ".h5", ".hdf5"}


class _PeriodSelectionError(UnsupportedFormatError):
    """A recognized data group needs a valid period selection."""


def _text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode(errors="replace").rstrip("\x00")
    if isinstance(value, (list, tuple, np.ndarray)):
        array = np.asarray(value)
        return _text(array.flat[0]) if array.size else ""
    return str(value).rstrip("\x00")


def _scalar(value: Any, default=None):
    if value is None:
        return default
    array = np.asarray(value)
    return default if not array.size else array.flat[0].item()


def _nx_class(obj) -> str:
    return _text(obj.attrs.get("NX_class", obj.attrs.get("NXclass", "")))


def _scale_to_us(unit: str) -> float | None:
    normalized = unit.casefold().replace("µ", "u")
    normalized = "".join(character for character in normalized if character.isalnum())
    return {
        "us": 1.0,
        "microsecond": 1.0,
        "microseconds": 1.0,
        "ns": 1e-3,
        "nanosecond": 1e-3,
        "nanoseconds": 1e-3,
        "ps": 1e-6,
        "picosecond": 1e-6,
        "picoseconds": 1e-6,
        "ms": 1e3,
        "millisecond": 1e3,
        "milliseconds": 1e3,
        "s": 1e6,
        "second": 1e6,
        "seconds": 1e6,
    }.get(normalized)


def _entry_for(group):
    current = group
    while current.name != "/":
        if _nx_class(current) == "NXentry":
            return current
        current = current.parent
    return group.parent


def _first_group_by_class(group, wanted: str):
    import h5py

    matches = []

    def collect(_, obj):
        if isinstance(obj, h5py.Group) and _nx_class(obj) == wanted:
            matches.append(obj)

    group.visititems(collect)
    return matches[0] if matches else None


def _child(entry, path: str):
    if entry is None:
        return None
    try:
        return entry[path]
    except KeyError:
        return None


def _value(entry, path: str, default=None):
    dataset = _child(entry, path)
    return default if dataset is None else _scalar(dataset[()], default)


def _string(entry, path: str, default="") -> str:
    value = _value(entry, path, None)
    return default if value is None else _text(value).strip()


def _quantity(entry, path: str, *, default_unit: str = "") -> str:
    dataset = _child(entry, path)
    if dataset is None:
        return ""
    value = _scalar(dataset[()], None)
    if value is None:
        return ""
    unit = _text(dataset.attrs.get("units", default_unit)).strip()
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = f"{float(value):g}"
    else:
        number = _text(value).strip()
    return f"{number} {unit}".strip()


def _signal_dataset(group):
    import h5py

    signal_name = _text(group.attrs.get("signal", "")).strip()
    if signal_name and signal_name in group and isinstance(group[signal_name], h5py.Dataset):
        return group[signal_name]
    for obj in group.values():
        if isinstance(obj, h5py.Dataset) and _scalar(obj.attrs.get("signal"), 0) == 1:
            return obj
    if "counts" in group and isinstance(group["counts"], h5py.Dataset):
        return group["counts"]
    return None


def _time_dataset(group):
    import h5py

    for name in ("raw_time", "time", "time_us", "time_centers", "time_bins"):
        if name in group and isinstance(group[name], h5py.Dataset):
            return group[name]
    return None


def _period_count(entry, signal) -> int:
    if signal.ndim == 3:
        return signal.shape[0]
    if signal.ndim == 2:
        count = _value(entry, "switching_states", 1)
        if (isinstance(count, int) and count > 0
                and signal.shape[0] % count == 0):
            return count
        raise UnsupportedFormatError("NeXus switching states do not match the histogram shape")
    return 1


def _period_labels(entry, group, count: int) -> tuple[str, ...]:
    for location, path in ((group, "period_labels"), (entry, "periods/labels"),
                           (entry, "run/period_labels"),
                           (entry, "instrument/beam/period_labels")):
        dataset = _child(location, path)
        if dataset is None:
            continue
        values = np.asarray(dataset)
        if values.dtype.kind == "S" and values.dtype.itemsize == 1:
            if values.ndim == 1:
                values = np.asarray(values.tobytes())
            elif values.ndim == 2:
                values = np.asarray([row.tobytes() for row in values])
        if values.shape == (count,):
            labels = [_text(value).strip() for value in values]
        else:
            separator = _text(dataset.attrs.get("separator", ";")) or ";"
            labels = [label.strip() for label in _text(values).split(separator)]
        if len(labels) == count:
            return tuple(labels)
    return ("",) * count


def _select_period(path: Path, period: int | None, count: int) -> int:
    if period is None:
        if count == 1:
            return 0
        raise _PeriodSelectionError(
            f"{path.name} contains {count} NeXus periods. Select a period to load.")
    try:
        if isinstance(period, (bool, np.bool_)):
            raise TypeError
        selected = index(period) - 1
    except TypeError as exc:
        raise _PeriodSelectionError("NeXus period must be a one-based integer") from exc
    if not 0 <= selected < count:
        raise _PeriodSelectionError(
            f"NeXus period {period} is out of range for {path.name} (1–{count})")
    return selected


def _period_array(source, selected: int, periods: int, *, flattened_width=None):
    if source is None:
        return None
    values = np.asarray(source)
    if values.ndim == 2 and values.shape[0] in (1, periods):
        return values[0 if values.shape[0] == 1 else selected]
    if (periods > 1 and flattened_width is not None
            and values.shape == (periods * flattened_width,)):
        return values.reshape(periods, flattened_width)[selected]
    return values


def _per_detector(source, count: int) -> list[Any] | None:
    if source is None:
        return None
    values = np.asarray(source).reshape(-1)
    if len(values) == 1:
        return [values[0].item()] * count
    if len(values) == count:
        return [value.item() for value in values]
    return None


def _bin_value(value, maximum: int, *, fractional: bool = False) -> int | float | None:
    if value is None or not np.isfinite(float(value)):
        return None
    if fractional:
        return min(max(float(value), 0.0), float(maximum))
    return min(max(int(round(float(value))), 0), maximum)


def _grouping_configuration(grouping_set, numbers: list[int], selected: int, periods: int):
    if grouping_set is None or not bool(_scalar(grouping_set.attrs.get("available"), 1)):
        return {}, {}
    grouping = _period_array(grouping_set, selected, periods, flattened_width=len(numbers))
    if grouping.shape != (len(numbers),):
        return {}, {}
    names = [name.strip() for name in _text(
        grouping_set.attrs.get("name_groups", "")).split(";")]
    unique = sorted({int(value) for value in grouping if int(value) > 0})
    if not unique or max(unique) > len(names):
        return {}, {}

    labels: dict[int, str] = {}
    members: dict[str, list[int]] = {}
    counters: dict[str, int] = {}
    for number, group_number in zip(numbers, grouping):
        group_number = int(group_number)
        if group_number <= 0:
            continue
        label = names[group_number - 1]
        normalized = label.casefold()
        counters[normalized] = counters.get(normalized, 0) + 1
        labels[number] = f"{label} {counters[normalized]}"
        members.setdefault(normalized, []).append(number)

    forward = members.get("fwd", members.get("forward", []))
    backward = members.get("bwd", members.get("backward", []))
    if (len(members) == 2 and forward and backward
            and len(forward) == len(backward)):
        suggestion = {
            "fittype": 2,
            "forward": forward,
            "backward": backward,
            "packing": 1,
            "data_stop_us": 8.0,
        }
    else:
        suggestion = {}
    return labels, suggestion


def _known_instrument_configuration(
    facility: str,
    instrument: str,
    numbers: list[int],
) -> dict:
    # Complete detector layout from the bundled EMU NeXus-2 reference and
    # musrfit's matching example. A changed count/numbering is left untouched.
    if (facility.casefold() == "isis" and instrument.casefold() == "emu"
            and numbers == list(range(1, 65))):
        return {
            "fittype": 2,
            "forward": list(range(1, 17)),
            "backward": list(range(17, 33)),
            "backgr.fix": [0.0, 0.0],
            "packing": 1,
            "data_stop_us": 14.0,
        }
    if (facility.casefold() == "isis" and instrument.casefold() == "emu"
            and numbers == list(range(1, 97))):
        # Mantid's default for the full, ungrouped EMU detector bank.
        return {
            "fittype": 2,
            "forward": list(range(1, 49)),
            "backward": list(range(49, 97)),
            "packing": 1,
            "data_stop_us": 14.0,
        }
    return {}


def _configuration_has_usable_start(
    signal: np.ndarray,
    detectors: list[DetectorInfo],
    suggestion: dict,
) -> bool:
    """Reject file-supplied grouping when its good-bin metadata points at zeros."""
    if not suggestion:
        return False
    by_number = {detector.number: position for position, detector in enumerate(detectors)}
    for role in ("forward", "backward"):
        numbers = suggestion.get(role, [])
        if not numbers or any(number not in by_number for number in numbers):
            return False
        selected = [detectors[by_number[number]] for number in numbers]
        start = selected[0].first_good_bin
        if start is None:
            return False
        stop = min(start + 15, signal.shape[1] - 1)
        indices = [by_number[number] for number in numbers]
        if float(np.sum(signal[indices, start:stop + 1])) <= 0:
            return False
    return True


def _discard_unusable_timing(
    detectors: list[DetectorInfo],
) -> list[DetectorInfo]:
    """Keep a trusted layout while preventing fallback to bad timing metadata."""
    result = []
    for detector in detectors:
        metadata = dict(detector.metadata)
        if detector.t0_bin is not None:
            metadata["reported_t0_bin"] = detector.t0_bin
        if detector.first_good_bin is not None:
            metadata["reported_first_good_bin"] = detector.first_good_bin
        result.append(DetectorInfo(
            number=detector.number,
            name=detector.name,
            t0_bin=None,
            first_good_bin=None,
            last_good_bin=detector.last_good_bin,
            metadata=metadata,
        ))
    return result


def _good_frames(entry, selected: int, periods: int) -> int | None:
    paths = ["run/good_frames_period", "periods/good_frames",
             "instrument/beam/frames_period_daq", "instrument/beam/frames_period",
             "good_frames"]
    if periods == 1:
        paths += ["run/good_total_frames", "instrument/beam/frames_good"]
    for path in paths:
        dataset = _child(entry, path)
        if dataset is not None:
            values = np.asarray(dataset).reshape(-1)
            if values.size == periods and values.dtype.kind in "iu" and values[selected] > 0:
                return int(values[selected])
    return None


def _dead_time_by_number(detector_group, numbers: list[int], selected: int,
                         periods: int, *, legacy: bool) -> dict[int, float]:
    dataset = _child(detector_group, "deadtimes" if legacy else "dead_time")
    if dataset is None or not bool(_scalar(dataset.attrs.get("available"), 1)):
        return {}
    # The ISIS definition indexes the calibration by detector number (1-based).
    scale = _scale_to_us(_text(dataset.attrs.get("units", "micro.second")))
    values = _period_array(dataset, selected, periods,
                           flattened_width=len(numbers) if legacy else None)
    if scale is None or values.ndim != 1 or values.dtype.kind not in "iuf":
        return {}
    return {
        number: float(values[number - 1]) * scale
        for number in numbers
        if number <= len(values) and np.isfinite(values[number - 1])
        and values[number - 1] >= 0
    }


def _detector_metadata(entry, group, signal, time: np.ndarray, count: int, selected: int,
                       periods: int, *, legacy: bool):
    target = _text(signal.attrs.get("target", ""))
    detector_group = None
    if target.startswith("/") and _child(entry.file, target) is not None:
        parent = entry.file[target].parent
        if _nx_class(parent) == "NXdetector":
            detector_group = parent
    if detector_group is None and _nx_class(signal.parent) == "NXdetector":
        detector_group = signal.parent
    if detector_group is None:
        for candidate in (f"instrument/{group.name.rsplit('/', 1)[-1]}", "instrument/detector_1"):
            detector_group = _child(entry, candidate)
            if detector_group is not None:
                break
    if detector_group is None:
        detector_group = _first_group_by_class(entry, "NXdetector")

    spectrum_set = _child(group, "spectrum_index")
    if spectrum_set is None and detector_group is not None:
        spectrum_set = _child(detector_group, "spectrum_index")
    numbers_raw = _per_detector(
        _period_array(spectrum_set, selected, periods,
                      flattened_width=count if legacy else None), count)
    if numbers_raw is None:
        numbers = list(range(1, count + 1))
    else:
        numbers = [int(value) for value in numbers_raw]
        if min(numbers, default=0) < 1 or len(set(numbers)) != count:
            numbers = list(range(1, count + 1))

    def detector_values(name: str):
        dataset = _child(detector_group, name)
        source = dataset if dataset is not None else signal.attrs.get(name)
        if source is None:
            return None
        return _per_detector(_period_array(
            source, selected, periods, flattened_width=count if legacy else None), count)

    t0 = detector_values("time_zero_bin") or detector_values("t0_bin")
    first = detector_values("first_good_bin")
    last = detector_values("last_good_bin")
    if legacy:
        # ISIS IDF1 counts attributes use one-based channel numbers.
        t0 = [value - 1 if value > 0 else None for value in t0] if t0 is not None else None
        first = [value - 1 if value > 0 else None for value in first] if first is not None else None
        last = [value - 1 if value > 0 else None for value in last] if last is not None else None
    if legacy or t0 is None:
        time_zero = _child(group, "time_zero")
        if time_zero is None:
            time_zero = _child(detector_group, "time_zero")
        if time_zero is not None and bool(_scalar(time_zero.attrs.get("available"), 1)):
            scale = _scale_to_us(_text(time_zero.attrs.get("units", "")))
            zeros = _per_detector(_period_array(
                time_zero, selected, periods, flattened_width=count if legacy else None), count)
            if scale is not None and zeros is not None:
                spacing = (time[-1] - time[0]) / (len(time) - 1)
                positions = [((value * scale - time[0]) / spacing) for value in zeros]
                # Prefer the exact time when it agrees with the reported bin.
                t0 = [position if np.isfinite(position) and (
                    channel is None or abs(position - channel) <= 0.5001)
                    else channel
                    for position, channel in zip(positions, t0 or [None] * count)]
    grouping_set = _child(detector_group, "grouping")
    if grouping_set is None:
        grouping_set = _child(group, "grouping")
    labels, grouping_suggestion = _grouping_configuration(
        grouping_set, numbers, selected, periods)
    # Explicit mappings can describe pre-grouped spectra or detector IDs that
    # differ from the displayed spectrum numbers. Both need separate handling.
    explicit_mapping = any(
        _child(location, name) is not None
        for location in (group, detector_group) if location is not None
        for name in ("detector_count", "detector_index", "detector_list")
    )
    detector_counts = _child(detector_group, "counts") if detector_group is not None else None
    same_bank = detector_counts is None or detector_counts.id == signal.id
    dead_times = (
        _dead_time_by_number(detector_group, numbers, selected, periods, legacy=legacy)
        if same_bank and not explicit_mapping else {}
    )
    maximum = signal.shape[-1] - 1
    detectors = [
        DetectorInfo(
            number=number,
            name=labels.get(number, f"Spectrum {number}"),
            t0_bin=_bin_value(None if t0 is None else t0[position], maximum, fractional=True),
            first_good_bin=_bin_value(
                None if first is None else first[position], maximum),
            last_good_bin=_bin_value(
                None if last is None else last[position], maximum),
            metadata={"dead_time_us": dead_times[number]} if number in dead_times else {},
        )
        for position, number in enumerate(numbers)
    ]
    return detectors, numbers, grouping_suggestion, explicit_mapping


def _read_nxdata(group, path: Path, period: int | None, *, inspect: bool):
    signal_set = _signal_dataset(group)
    time_set = _time_dataset(group)
    if signal_set is None or time_set is None:
        return None
    scale = _scale_to_us(_text(time_set.attrs.get("units", "")).strip())
    if scale is None:
        raise UnsupportedFormatError(
            f"NeXus '{time_set.name}' time unit "
            f"{_text(time_set.attrs.get('units', ''))!r} is absent or unknown")

    entry = _entry_for(group)
    if not (signal_set.ndim in (2, 3) or
            (signal_set.ndim == 1 and "asym" in signal_set.name.casefold())):
        return None
    period_count = _period_count(entry, signal_set)
    if period_count < 1:
        raise UnsupportedFormatError("NeXus counts contain no periods")
    bins = signal_set.shape[-1]
    time_lengths = (bins, bins + 1)
    column_time = (time_set.ndim == 2 and time_set.shape[1] == 1
                   and time_set.shape[0] in time_lengths)
    if not column_time and (time_set.ndim not in (1, 2)
                            or time_set.shape[-1] not in time_lengths
                            or (time_set.ndim == 2 and time_set.shape[0] not in (1, period_count))):
        return None
    labels = _period_labels(entry, group, period_count)
    if inspect:
        return labels
    selected = _select_period(path, period, period_count)
    if signal_set.ndim == 3:
        signal = signal_set[selected]
    elif signal_set.ndim == 2:
        spectra = signal_set.shape[0] // period_count
        signal = signal_set[selected * spectra:(selected + 1) * spectra]
    else:
        signal = signal_set[()]

    axis = time_set[:, 0] if column_time else _period_array(time_set, selected, period_count)
    raw_time = axis.astype(float) * scale
    if raw_time.ndim != 1:
        return None
    if len(raw_time) >= 2:
        # Facility files commonly store an exactly uniform axis as float32,
        # whose quantization makes late-bin differences appear irregular.
        # Reconstruct the intended uniform grid only when every interval is
        # already close to the endpoint-derived spacing.
        width = (raw_time[-1] - raw_time[0]) / (len(raw_time) - 1)
        differences = np.diff(raw_time)
        if width > 0 and np.allclose(differences, width, rtol=1e-3, atol=1e-12):
            raw_time = raw_time[0] + np.arange(len(raw_time), dtype=float) * width
    if len(raw_time) == bins + 1:
        time = (raw_time[:-1] + raw_time[1:]) / 2.0
    elif len(raw_time) == bins:
        time = raw_time
    else:
        return None
    if len(time) < 2 or not np.all(np.isfinite(time)) or np.any(np.diff(time) <= 0):
        raise UnsupportedFormatError("NeXus raw time axis is not strictly increasing")

    if signal.ndim == 1 and "asym" in signal_set.name.casefold():
        error_name = _text(group.attrs.get("errors", ""))
        if error_name in group:
            return Spectrum(time, signal, np.asarray(group[error_name]), {
                "source": str(path), "reader": NexusLoader.name,
                "nxdata": group.name, "signal": signal_set.name,
                "format": "NEXUS",
            })
        raise UnsupportedFormatError("NeXus asymmetry lacks an error array")
    if signal.ndim != 2:
        return None

    legacy = _child(entry, "switching_states") is not None
    detectors, numbers, grouping_suggestion, explicit_mapping = _detector_metadata(
        entry, group, signal_set, time, signal.shape[0], selected, period_count, legacy=legacy)
    instrument = _string(entry, "instrument/name") or _string(entry, "beamline")
    facility = _string(entry, "instrument/source/name") or _string(entry, "lab")
    if not facility and instrument.casefold() in {"emu", "hifi", "musr", "argus"}:
        facility = "ISIS"
    suggestion = grouping_suggestion or _known_instrument_configuration(
        facility, instrument, numbers)
    if grouping_suggestion and not _configuration_has_usable_start(
            signal, detectors, grouping_suggestion):
        # The grouping itself is still useful. Keep it, but do not let the
        # session silently fall back to t0/first-good metadata whose proposed
        # data region contains no counts.
        suggestion = dict(grouping_suggestion)
        suggestion.pop("data_stop_us", None)
        suggestion["manual_timing_required"] = True
        detectors = _discard_unusable_timing(detectors)
    default_temperature_unit = "K" if facility.casefold() == "j-parc" else ""
    default_field_unit = "G" if facility.casefold() == "j-parc" else ""
    temperature_path = (
        "sample/temperature" if _child(entry, "sample/temperature") is not None
        else "sample/temperature_1")
    field_path = (
        "sample/magnetic_field" if _child(entry, "sample/magnetic_field") is not None
        else "sample/magnetic_field_1")
    metadata = {
        "source": str(path),
        "reader": NexusLoader.name,
        "facility": facility,
        "instrument": instrument,
        "format": "NEXUS",
        "definition": _string(entry, "definition"),
        "run_number": _value(entry, "run_number", _value(entry, "number")),
        "title": _string(entry, "title"),
        "sample": _string(entry, "sample/name"),
        "temperature": _quantity(
            entry, temperature_path, default_unit=default_temperature_unit),
        "field": _quantity(entry, field_path, default_unit=default_field_unit),
        "start_time": _string(entry, "start_time"),
        "end_time": _string(entry, "end_time") or _string(entry, "stop_time"),
        "experiment_identifier": (_string(entry, "experiment_identifier")
                                  or _string(entry, "user/experiment_number")),
        "nxdata": group.name,
        "signal": signal_set.name,
        "periods": period_count,
        "time_resolution_us": float(np.median(np.diff(time))),
        "suggested_run_configuration": suggestion,
    }
    if period_count > 1:
        metadata["period"] = selected + 1
        if labels[selected]:
            metadata["period_label"] = labels[selected]
    good_frames = _good_frames(entry, selected, period_count)
    if good_frames is not None:
        metadata["good_frames"] = good_frames
    if explicit_mapping:
        metadata["explicit_detector_mapping"] = True
    return HistogramRun(time, signal.astype(float, copy=False), metadata, detectors)


class NexusLoader:
    name = "NeXus NXdata"

    @staticmethod
    def can_load(path: Path) -> bool:
        return path.suffix.lower() in _SUFFIXES

    @staticmethod
    def load(path: Path, *, period: int | None = None) -> Spectrum | HistogramRun:
        return NexusLoader._read(path, period, inspect=False)

    @staticmethod
    def period_labels(path: Path) -> tuple[str, ...]:
        return NexusLoader._read(path, None, inspect=True)

    @staticmethod
    def _read(path: Path, period: int | None, *, inspect: bool):
        with path.open("rb") as stream:
            signature = stream.read(8)
        legacy = signature.startswith(_HDF4_MAGIC)
        if not legacy and signature != _HDF5_MAGIC:
            raise UnsupportedFormatError(f"{path.name} is not an HDF4 or HDF5 NeXus file")
        try:
            import h5py
        except (ImportError, ValueError) as exc:
            raise UnsupportedFormatError(
                "NeXus support requires a compatible h5py installation; "
                "reinstall PySRFit with 'python -m pip install --force-reinstall pysrfit'") from exc

        try:
            if legacy:
                from .nexus_hdf4 import copy_hdf4_nexus

                with h5py.File(BytesIO(), "w") as root:
                    copy_hdf4_nexus(path, root, inspect=inspect)
                    return _read_root(root, path, period, inspect=inspect)
            with h5py.File(path, "r") as root:
                return _read_root(root, path, period, inspect=inspect)
        except UnsupportedFormatError:
            raise
        except Exception as exc:
            raise UnsupportedFormatError(
                f"Cannot read NeXus file {path.name}: {exc}") from exc


def _read_root(root, path: Path, period: int | None, *, inspect: bool):
    import h5py

    groups = []

    def collect(_, obj):
        if isinstance(obj, h5py.Group) and _nx_class(obj) == "NXdata":
            groups.append(obj)

    root.visititems(collect)
    errors = []
    for group in groups:
        try:
            loaded = _read_nxdata(group, path, period, inspect=inspect)
        except _PeriodSelectionError:
            raise
        except UnsupportedFormatError as exc:
            errors.append(str(exc))
            continue
        if loaded is not None:
            return loaded
    if errors:
        raise UnsupportedFormatError(errors[0])
    raise UnsupportedFormatError(
        "No recognized NXdata counts or asymmetry with explicit time units")
