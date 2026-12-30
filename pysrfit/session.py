"""Stateful multi-run analysis session, independent of Qt widgets."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Union

import numpy as np

from .io.asymmetry import (
    asymmetry_from_components, default_background_alignment, detector_order, prepare_run_data,
)
from .io.base import CountSpectrum, HistogramRun, Spectrum
from .io.loaders import load_data
from .models import AddedRun, DEFAULT_PACKING, Parameter, Project, RunConfig, demo_project


PreparedData = Union[Spectrum, CountSpectrum]
DataLoaderFunction = Callable[..., Union[Spectrum, HistogramRun]]
SourceSignature = tuple[str, int, int]
AddedSource = tuple[AddedRun, Path, SourceSignature]

_RUNTIME_METADATA_KEYS = {
    "source", "reader", "derived", "fit_type", "alpha", "beta", "packing",
    "forward", "backward", "t0", "background", "asymmetry_components",
    "background_per_packed_bin", "facility", "instrument", "format",
    "adjacent_covariance",
    "suggested_run_configuration",
}


def _metadata_value(value):
    """Convert small metadata values to JSON-compatible Python objects."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)) and len(value) <= 100:
        return [_metadata_value(item) for item in value]
    if isinstance(value, dict) and len(value) <= 100:
        return {str(key): _metadata_value(item) for key, item in value.items()}
    return None


def persistent_file_metadata(metadata: dict) -> dict:
    """Keep file-header metadata while excluding derived/runtime arrays."""
    result = {}
    for key, value in metadata.items():
        if key in _RUNTIME_METADATA_KEYS:
            continue
        converted = _metadata_value(value)
        if converted is not None:
            result[str(key)] = converted
    return result


@dataclass(frozen=True)
class LoadOutcome:
    loaded: bool
    reloaded: bool = False
    processing_error: str = ""
    added_parameters: tuple[int, ...] = ()


@dataclass
class RunDataState:
    """Runtime arrays and cache metadata for one persistent RUN block."""

    source_path: Path | None = None
    data: PreparedData | None = None
    raw_data: HistogramRun | None = None
    source_signature: tuple[SourceSignature, int | None] | None = None
    added_data: dict[Path, tuple[SourceSignature, HistogramRun]] = field(default_factory=dict)
    added_signature: tuple[tuple[SourceSignature, tuple[str, ...]], ...] | None = None
    loading: bool = False
    settings_error: str = ""

    def clear_arrays(self) -> None:
        self.data = None
        self.raw_data = None
        self.source_signature = None
        self.added_data.clear()
        self.added_signature = None


class AnalysisSession:
    """Own a project and independent runtime caches for all of its runs."""

    DATA_SUFFIXES = (".bin", ".BIN", ".mdu", ".nxs", ".nexus", ".h5", ".hdf5",
                     ".root", ".mud", ".dat")

    def __init__(
        self,
        project: Project | None = None,
        *,
        loader: DataLoaderFunction = load_data,
    ):
        self.project = project or demo_project()
        self.selected_run_index = 0
        self._states = [RunDataState() for _ in self.project.runs] or [RunDataState()]
        self._loader = loader

    def _ensure_state_count(self) -> None:
        wanted = max(1, len(self.project.runs))
        while len(self._states) < wanted:
            self._states.append(RunDataState())
        if len(self._states) > wanted:
            del self._states[wanted:]
        self.selected_run_index = min(self.selected_run_index, wanted - 1)

    def state(self, index: int | None = None) -> RunDataState:
        self._ensure_state_count()
        selected = self.selected_run_index if index is None else index
        if not 0 <= selected < len(self._states):
            raise IndexError(f"Run index {selected} is out of range")
        return self._states[selected]

    @property
    def data(self) -> PreparedData | None:
        return self.state().data

    @data.setter
    def data(self, value: PreparedData | None) -> None:
        self.state().data = value

    @property
    def raw_data(self) -> HistogramRun | None:
        return self.state().raw_data

    @raw_data.setter
    def raw_data(self, value: HistogramRun | None) -> None:
        self.state().raw_data = value

    @property
    def source_path(self) -> Path | None:
        return self.state().source_path

    @source_path.setter
    def source_path(self, value: Path | None) -> None:
        self.state().source_path = value

    @property
    def current_run(self) -> RunConfig | None:
        if not self.project.runs:
            return None
        return self.project.runs[self.selected_run_index]

    @property
    def run_count(self) -> int:
        return len(self.project.runs)

    def select_run(self, index: int) -> None:
        self._ensure_state_count()
        if not self.project.runs:
            self.selected_run_index = 0
            return
        if not 0 <= index < len(self.project.runs):
            raise IndexError(f"Run index {index} is out of range")
        self.selected_run_index = index

    def replace_project(self, project: Project) -> None:
        self.project = project
        self.selected_run_index = 0
        self._states = [RunDataState() for _ in project.runs] or [RunDataState()]

    def clear_runtime_data(self) -> None:
        self._states = [RunDataState() for _ in self.project.runs] or [RunDataState()]
        self.selected_run_index = min(self.selected_run_index, len(self._states) - 1)

    @staticmethod
    def source_signature(path: Path) -> SourceSignature:
        stat = path.stat()
        return str(path), stat.st_mtime_ns, stat.st_size

    def attach_data_source(
        self,
        path: str | Path,
        *,
        persist: bool = True,
        new_run: bool = False,
        period: int | None = None,
    ) -> Path:
        source = Path(path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Data file not found: {source}")

        if new_run and self.project.runs:
            self.project.runs.append(RunConfig(source=str(source), label=source.stem))
            self._states.append(RunDataState())
            self.selected_run_index = len(self.project.runs) - 1
        elif not self.project.runs:
            self.project.runs.append(RunConfig(source=str(source), label=source.stem))
            self._ensure_state_count()
            self.selected_run_index = 0

        run = self.project.runs[self.selected_run_index]
        if run.dead_time_good_frames is not None:
            previous_source = self._resolve_run_source(self.selected_run_index)
            if previous_source is not None and (previous_source != source or run.period != period):
                run.dead_time_good_frames = None
        run.source = str(source)
        run.period = period
        if not run.label:
            run.label = source.stem
        state = self.state()
        state.source_path = source
        state.clear_arrays()
        if persist and self.selected_run_index == 0:
            self.project.data_override = str(source)
        return source

    def remove_run(self, index: int | None = None) -> None:
        if not self.project.runs:
            return
        selected = self.selected_run_index if index is None else index
        if not 0 <= selected < len(self.project.runs):
            raise IndexError(f"Run index {selected} is out of range")
        self.project.runs.pop(selected)
        self._states.pop(selected)
        if selected == 0:
            self.project.data_override = ""
            self.project.spectrum_path = ""
        if not self._states:
            self._states = [RunDataState()]
        self.selected_run_index = min(selected, max(0, len(self.project.runs) - 1))

    def _resolve_run_source(self, index: int) -> Path | None:
        run = self.project.runs[index]
        reference = run.source
        if index == 0 and self.project.data_override:
            reference = self.project.data_override
        if not reference and index == 0 and self.project.spectrum_path:
            reference = self.project.spectrum_path
        if not reference:
            return None
        return self._resolve_data_reference(reference)

    def _resolve_data_reference(self, reference: str) -> Path:
        base = self.project.resolve(reference)
        candidates = [base]
        relative = Path(reference)
        if self.project.source_msr and self.project.location is not None and not relative.is_absolute():
            # musrfit projects commonly ship their histograms beside the project
            # or in a Data directory, even when the RUN names use the other layout.
            directory = self.project.location.parent
            if len(relative.parts) == 1:
                candidates.extend(directory / name / relative for name in ("Data", "data"))
            elif len(relative.parts) == 2 and relative.parts[0].casefold() == "data":
                candidates.append(directory / relative.name)
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
            for suffix in self.DATA_SUFFIXES:
                with_suffix = Path(str(candidate) + suffix)
                if with_suffix.is_file():
                    return with_suffix.resolve()
        return base

    def _added_run_sources(self, added_runs: list[AddedRun], primary: Path) -> list[AddedSource]:
        seen = {primary}
        sources = []
        for config in added_runs:
            path = self._resolve_data_reference(config.source)
            if path in seen:
                raise ValueError(f"{path.name} is already included in this run sum")
            seen.add(path)
            if not path.is_file():
                raise FileNotFoundError(f"Added run file not found: {path}")
            sources.append((config, path, self.source_signature(path)))
        return sources

    def _load_added_runs(self, state: RunDataState, sources: list[AddedSource], *, force=False):
        cache = {}
        for _config, path, signature in sources:
            cached = state.added_data.get(path)
            if not force and cached is not None and cached[0] == signature:
                cache[path] = cached
                continue
            try:
                data = self._loader(path)
            except Exception as exc:
                raise ValueError(f"Cannot load added run {path.name}: {exc}") from exc
            if not isinstance(data, HistogramRun):
                raise ValueError(f"Added run {path.name} must contain raw detector histograms")
            cache[path] = (signature, data)
        state.added_data = cache

    def _prepare_data(self, index: int, run: RunConfig) -> PreparedData:
        state = self.state(index)
        added = []
        for config in run.added_runs:
            path = self._resolve_data_reference(config.source)
            if path not in state.added_data:
                raise ValueError(f"Added run is not loaded: {config.source}")
            added.append((config, state.added_data[path][1]))
        alpha, beta = self._asymmetry_calibration(index)
        return prepare_run_data(state.raw_data, run, alpha=alpha, beta=beta, added=added)

    def discover_project_data_sources(self) -> list[Path | None]:
        """Resolve configured sources without reading histogram arrays."""
        if not self.project.runs and (self.project.data_override or self.project.spectrum_path):
            reference = self.project.data_override or self.project.spectrum_path
            candidate = self.project.resolve(reference)
            self.project.runs.append(RunConfig(source=str(candidate), label=candidate.stem))
            self._ensure_state_count()
        self._ensure_state_count()
        sources = []
        for index in range(len(self.project.runs)):
            candidate = self._resolve_run_source(index)
            self._states[index].source_path = candidate
            sources.append(candidate)
        return sources

    def discover_project_data_source(self) -> Path | None:
        sources = self.discover_project_data_sources()
        return sources[self.selected_run_index] if sources else None

    def ensure_data_loaded(
        self,
        *,
        force: bool = False,
        index: int | None = None,
    ) -> LoadOutcome:
        selected = self.selected_run_index if index is None else index
        state = self.state(selected)
        if state.source_path is None and selected < len(self.project.runs):
            state.source_path = self._resolve_run_source(selected)
        if state.loading or state.source_path is None:
            return LoadOutcome(state.data is not None or state.raw_data is not None)
        try:
            if not state.source_path.is_file():
                raise FileNotFoundError(f"Data file not found: {state.source_path}")
            run = self.project.runs[selected] if selected < len(self.project.runs) else RunConfig()
            signature = self.source_signature(state.source_path), run.period
        except OSError:
            state.data = None
            raise
        added_error = ""
        added_signature = None
        try:
            sources = self._added_run_sources(run.added_runs, state.source_path)
            added_signature = tuple((sig, tuple(config.t0)) for config, _path, sig in sources)
        except (ValueError, OSError) as exc:
            added_error = str(exc)
        if (not force and signature == state.source_signature
                and added_signature is not None
                and added_signature == state.added_signature
                and (state.data is not None or state.raw_data is not None)):
            return LoadOutcome(False)
        reloaded = state.source_signature is not None
        state.loading = True
        try:
            if not force and signature == state.source_signature and state.raw_data is not None:
                loaded = state.raw_data
            elif run.period is None:
                loaded = self._loader(state.source_path)
            else:
                loaded = self._loader(state.source_path, period=run.period)
            if not added_error:
                try:
                    self._load_added_runs(state, sources, force=force)
                except Exception as exc:
                    added_error = str(exc)
                    added_signature = None
            if added_error:
                state.added_data.clear()
            processing_error, added_parameters = self._accept_loaded_data(selected, loaded, added_error)
            state.source_signature = signature
            state.added_signature = added_signature
        except Exception:
            state.data = None
            state.raw_data = None
            state.source_signature = None
            state.added_signature = None
            raise
        finally:
            state.loading = False
        return LoadOutcome(True, reloaded, processing_error, added_parameters)

    def ensure_all_data_loaded(self, *, force: bool = False) -> list[tuple[int, LoadOutcome]]:
        outcomes = []
        for index, _run in enumerate(self.project.runs):
            outcomes.append((index, self.ensure_data_loaded(force=force, index=index)))
        return outcomes

    def _accept_loaded_data(
        self,
        index: int,
        loaded: Spectrum | HistogramRun,
        added_error: str = "",
    ) -> tuple[str, tuple[int, ...]]:
        state = self.state(index)
        run = self.project.runs[index]
        if isinstance(loaded, Spectrum):
            state.data, state.raw_data = loaded, None
            if run.align_background_to_beam_periods is None:
                run.align_background_to_beam_periods = False
            run.file_metadata = persistent_file_metadata(loaded.metadata)
            if not run.format_hint:
                run.format_hint = str(loaded.metadata.get("reader", "spectrum"))
            if run.added_runs:
                state.data = None
                return "Summing runs requires raw detector histograms", ()
            if run.dead_time_enabled:
                state.data = None
                return "Dead-time correction requires raw detector histograms", ()
            return "", ()

        state.raw_data, state.data = loaded, None
        if not run.tokens("forward") and not run.tokens("backward"):
            default = self.default_run_for_raw_data(
                state.source_path or run.source, index=index)
            default.options.update(run.options)
            default.dead_time_enabled = run.dead_time_enabled
            default.dead_time_table_us = dict(run.dead_time_table_us)
            default.dead_time_good_frames = run.dead_time_good_frames
            default.align_background_to_beam_periods = run.align_background_to_beam_periods
            default.added_runs = run.added_runs
            self.project.runs[index] = run = default
        else:
            run.source = str(state.source_path or run.source)
            run.instrument = run.instrument or str(loaded.metadata.get("instrument", ""))
            run.facility = run.facility or str(loaded.metadata.get("facility", ""))
            run.format_hint = run.format_hint or str(
                loaded.metadata.get("format", loaded.metadata.get("reader", "")))
            run.file_metadata = persistent_file_metadata(loaded.metadata)
        if run.align_background_to_beam_periods is None:
            run.align_background_to_beam_periods = default_background_alignment(run, loaded)
        if added_error:
            return added_error, ()
        try:
            added_parameters = self.process_raw_data(index=index)
        except Exception as exc:
            state.data = None
            return str(exc), ()
        return "", added_parameters

    def set_added_runs(self, added_runs: list[AddedRun]) -> tuple[int, ...]:
        """Replace one run's sum after validating and preparing every member."""
        state = self.state()
        run = self.current_run
        if run is None or state.raw_data is None or state.source_path is None:
            raise ValueError("Load a primary raw histogram run first")
        sources = self._added_run_sources(added_runs, state.source_path)
        previous_runs, previous_data = run.added_runs, state.added_data
        self._load_added_runs(state, sources)
        run.added_runs = added_runs
        try:
            parameters = self.process_raw_data()
        except Exception:
            run.added_runs, state.added_data = previous_runs, previous_data
            raise
        state.added_signature = tuple((sig, tuple(config.t0)) for config, _path, sig in sources)
        self.project.last_fit = None
        return parameters

    def default_run_for_raw_data(
        self,
        path: str | Path,
        *,
        index: int | None = None,
    ) -> RunConfig:
        selected = self.selected_run_index if index is None else index
        data = self.state(selected).raw_data
        if data is None:
            raise ValueError("No raw histogram data loaded")
        suggestion = data.metadata.get("suggested_run_configuration", {})
        if not isinstance(suggestion, dict):
            suggestion = {}
        fittype = int(suggestion.get("fittype", 2))
        if fittype not in (0, 2):
            fittype = 2

        def suggested_detectors(key: str) -> list:
            references = suggestion.get(key, [])
            if not isinstance(references, (list, tuple)):
                return []
            return [data.detectors[data.detector_index(reference)]
                    for reference in references]

        forward = suggested_detectors("forward")
        backward = suggested_detectors("backward") if fittype == 2 else []
        if not suggestion:
            named_forward = [
                detector for detector in data.detectors
                if detector.name.strip().casefold() in {"forw", "forward"}
            ]
            named_backward = [
                detector for detector in data.detectors
                if detector.name.strip().casefold() in {"back", "backward"}
            ]
            if len(named_forward) == len(named_backward) == 1:
                forward, backward = named_forward, named_backward
        source = Path(path).expanduser().resolve()
        old = self.project.runs[selected] if selected < len(self.project.runs) else None
        run = RunConfig(
            source=str(source),
            label=(old.label if old and old.label else source.stem),
            plot_enabled=old.plot_enabled if old else True,
            instrument=str(data.metadata.get("instrument", "")),
            facility=str(data.metadata.get("facility", "")),
            format_hint=str(data.metadata.get("format", data.metadata.get("reader", ""))),
            fittype=fittype,
            file_metadata=persistent_file_metadata(data.metadata),
            user_metadata=dict(old.user_metadata) if old else {},
            period=old.period if old else None,
        )

        def detector_tokens(detectors) -> list[str]:
            numbers = [detector.number for detector in detectors]
            tokens: list[str] = []
            start = stop = None
            for number in numbers + [None]:
                if start is None:
                    start = stop = number
                elif number is not None and number == stop + 1:
                    stop = number
                else:
                    tokens.append(str(start) if start == stop else f"{start}-{stop}")
                    start = stop = number
            return tokens

        if forward:
            run.options["forward"] = detector_tokens(forward)
        if backward:
            run.options["backward"] = detector_tokens(backward)
        all_t0_available = bool(forward) and all(
            detector.t0_bin is not None for detector in forward + backward)
        # Large NeXus detector banks use the per-detector metadata directly.
        # Writing hundreds of identical t0 values into the editable RUN field
        # makes the project needlessly unwieldy.
        if all_t0_available and len(forward) + len(backward) <= 64:
            groups = {"forward": forward, "backward": backward}
            run.options["t0"] = [
                str(groups[role][position].t0_bin)
                for role, position in detector_order(len(forward), len(backward))
            ]
        fixed_background = suggestion.get("backgr.fix")
        if (forward and backward and isinstance(fixed_background, (list, tuple))
                and len(fixed_background) >= 2):
            run.options["backgr.fix"] = [
                str(fixed_background[0]), str(fixed_background[1])]
        elif (forward and backward and all(
                key in detector.metadata
                for detector in (forward[0], backward[0])
                for key in ("background_start", "background_end"))):
            run.options["background"] = [
                str(forward[0].metadata["background_start"]),
                str(forward[0].metadata["background_end"]),
                str(backward[0].metadata["background_start"]),
                str(backward[0].metadata["background_end"]),
            ]
        elif backward and all_t0_available:
            run.options["background"] = [
                "0", str(max(0, int(forward[0].t0_bin) - 100)),
                "0", str(max(0, int(backward[0].t0_bin) - 100)),
            ]
        if forward and backward and None not in (
            forward[0].first_good_bin, forward[0].last_good_bin,
            backward[0].first_good_bin, backward[0].last_good_bin,
        ):
            forward_stop = forward[0].last_good_bin
            backward_stop = backward[0].last_good_bin
            suggested_stop_us = suggestion.get("data_stop_us")
            if suggested_stop_us is not None and all_t0_available:
                span = max(float(suggested_stop_us), data.channel_width_us)
                forward_stop = min(
                    forward_stop,
                    int(forward[0].t0_bin + span / data.channel_width_us),
                )
                backward_stop = min(
                    backward_stop,
                    int(backward[0].t0_bin + span / data.channel_width_us),
                )
            run.options["data"] = [
                str(forward[0].first_good_bin), str(forward_stop),
                str(backward[0].first_good_bin), str(backward_stop),
            ]
        elif forward and not backward and None not in (
            forward[0].first_good_bin, forward[0].last_good_bin,
        ):
            forward_stop = forward[0].last_good_bin
            suggested_stop_us = suggestion.get("data_stop_us")
            if suggested_stop_us is not None and all_t0_available:
                span = max(float(suggested_stop_us), data.channel_width_us)
                forward_stop = min(
                    forward_stop,
                    int(forward[0].t0_bin + span / data.channel_width_us),
                )
            run.options["data"] = [
                str(forward[0].first_good_bin),
                str(forward_stop),
            ]
        packing = int(suggestion.get("packing", DEFAULT_PACKING))
        run.options["packing"] = [str(max(1, packing))]
        if old:
            for key in ("map", "alpha", "beta", "fit"):
                if old.tokens(key):
                    run.options[key] = list(old.tokens(key))
        return run

    def ensure_alpha_parameter(self, index: int) -> int | None:
        """Ensure a type-2 run references a positive, floating alpha parameter."""
        run = self.project.runs[index]
        if run.fittype != 2:
            return None
        parameter_index = run.asymmetry_parameter_index("alpha")
        if parameter_index is not None:
            if any(parameter.index == parameter_index
                   for parameter in self.project.parameters):
                return None
            # Repair a valid numeric reference left dangling by an interrupted
            # or older detector-processing attempt.
            base_name = f"alpha_run{index + 1}"
            existing_names = {parameter.name for parameter in self.project.parameters}
            name = (
                base_name if base_name not in existing_names
                else f"{base_name}_parameter{parameter_index}"
            )
            self.project.parameters.append(Parameter(
                parameter_index, name, 1.0, 0.01, 0.01, 10.0))
            return parameter_index
        name = f"alpha_run{index + 1}"
        existing = next(
            (parameter for parameter in self.project.parameters if parameter.name == name),
            None,
        )
        if existing is None:
            parameter_index = max(
                (parameter.index for parameter in self.project.parameters), default=0) + 1
            self.project.parameters.append(Parameter(
                parameter_index, name, 1.0, 0.01, 0.01, 10.0))
            added = parameter_index
        else:
            parameter_index = existing.index
            added = None
        run.options["alpha"] = [str(parameter_index)]
        return added

    def alpha_parameter(self, index: int) -> Parameter | None:
        """Return the parameter referenced by a type-2 RUN's alpha setting."""
        return self.asymmetry_parameter(index, "alpha")

    def asymmetry_parameter(self, index: int, key: str) -> Parameter | None:
        parameter_index = self.project.runs[index].asymmetry_parameter_index(key)
        if parameter_index is None:
            return None
        parameter = next(
            (item for item in self.project.parameters if item.index == parameter_index),
            None,
        )
        if parameter is None:
            raise ValueError(
                f"{key} references missing fit parameter {parameter_index}")
        return parameter

    def _asymmetry_calibration(self, index: int) -> tuple[float, float]:
        alpha = self.asymmetry_parameter(index, "alpha")
        beta = self.asymmetry_parameter(index, "beta")
        return alpha.value if alpha is not None else 1.0, beta.value if beta is not None else 1.0

    def refresh_parameter_dependent_data(self) -> int:
        """Refresh calibrated asymmetry from cached detector components."""
        refreshed = 0
        for index, run in enumerate(self.project.runs):
            data = self.state(index).data
            if run.fittype != 2 or not isinstance(data, Spectrum):
                continue
            if "asymmetry_components" not in data.metadata:
                continue
            alpha, beta = self._asymmetry_calibration(index)
            if alpha == data.metadata.get("alpha", 1.0) and beta == data.metadata.get("beta", 1.0):
                continue
            asymmetry, error = asymmetry_from_components(data, alpha, beta)
            data.asymmetry = asymmetry
            data.error = error
            data.metadata.update(alpha=alpha, beta=beta)
            refreshed += 1
        return refreshed

    def ensure_histogram_parameters(self, index: int) -> list[int]:
        """Ensure a type-0 run has normalization and fitted-background parameters."""
        run = self.project.runs[index]
        data = self.state(index).data
        if run.fittype != 0 or not isinstance(data, CountSpectrum):
            return []

        background = float(data.metadata.get("background_per_packed_bin", 0.0))
        estimates = {
            "norm": (
                f"N0_run{index + 1}",
                max(float(np.max(data.counts)) - background, 1.0),
                0.0,
            ),
            "backgr.fit": (
                f"background_run{index + 1}",
                max(background, 0.0),
                0.0,
            ),
        }
        added = []
        for option, (name, estimate, lower) in estimates.items():
            if run.tokens(option):
                continue
            existing = next(
                (parameter for parameter in self.project.parameters
                 if parameter.name == name),
                None,
            )
            if existing is None:
                parameter_index = max(
                    (parameter.index for parameter in self.project.parameters),
                    default=0,
                ) + 1
                self.project.parameters.append(Parameter(
                    parameter_index,
                    name,
                    estimate,
                    max(np.sqrt(max(estimate, 1.0)), 1.0),
                    lower,
                    None,
                ))
                added.append(parameter_index)
            else:
                parameter_index = existing.index
            run.options[option] = [str(parameter_index)]
        return added

    def process_raw_data(self, *, index: int | None = None) -> tuple[int, ...]:
        selected = self.selected_run_index if index is None else index
        state = self.state(selected)
        if state.raw_data is None or selected >= len(self.project.runs):
            raise ValueError("No raw histogram data and RUN configuration are available")
        run = self.project.runs[selected]
        if not run.tokens("forward"):
            raise ValueError(
                "Select a fit type and detector(s) for this unrecognized layout")
        if run.fittype == 2 and not run.tokens("backward"):
            raise ValueError(
                "Forward/backward asymmetry requires a backward detector group")
        parameters_before = list(self.project.parameters)
        options_before = copy.deepcopy(run.options)
        data_before = state.data
        try:
            added_parameters = []
            added_alpha = self.ensure_alpha_parameter(selected)
            if added_alpha is not None:
                added_parameters.append(added_alpha)
            state.data = self._prepare_data(selected, run)
            added_parameters.extend(self.ensure_histogram_parameters(selected))
            return tuple(added_parameters)
        except Exception:
            # Parameter creation is part of successful detector preparation.
            # Do not leave invisible parameters or dangling RUN references
            # behind when t0/range validation fails.
            self.project.parameters[:] = parameters_before
            run.options = options_before
            state.data = data_before
            raise

    def prepare_view_data(
        self,
        packing: int,
        *,
        index: int | None = None,
    ) -> PreparedData:
        """Prepare display-only data without changing the fitted spectrum.

        Raw histogram runs can be prepared again at any requested packing.
        Already processed spectrum files have no underlying histogram bins, so
        their stored packing is retained.
        """
        selected = self.selected_run_index if index is None else index
        state = self.state(selected)
        if state.data is None or selected >= len(self.project.runs):
            raise ValueError("No fit-ready data are available")
        view_packing = int(packing)
        if view_packing < 1:
            raise ValueError("View packing must be at least one")
        fit_packing = int(state.data.metadata.get("packing", 1))
        if state.raw_data is None or view_packing == fit_packing:
            return state.data

        run = copy.deepcopy(self.project.runs[selected])
        run.options["packing"] = [str(view_packing)]
        return self._prepare_data(selected, run)

    def prepared_runs(
        self,
        *,
        plotted_only: bool = False,
    ) -> list[tuple[int, RunConfig, PreparedData]]:
        self._ensure_state_count()
        result = []
        for index, run in enumerate(self.project.runs):
            if plotted_only and not run.plot_enabled:
                continue
            data = self._states[index].data
            if data is not None:
                result.append((index, run, data))
        return result
