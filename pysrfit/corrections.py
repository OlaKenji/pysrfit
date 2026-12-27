"""Editable run-correction state shared by the GUI and data processing."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .io.asymmetry import detector_group
from .io.base import HistogramRun
from .models import RunConfig


@dataclass(frozen=True)
class HistogramTarget:
    """One raw detector histogram selectable in the correction editor."""

    role: str
    position: int
    detector_index: int
    detector_number: int
    label: str


class RunCorrectionState:
    """Hold visual t0/data/background selections before applying them to a RUN."""

    # A small bank is practical to configure histogram-by-histogram. Large
    # NeXus banks normally share corrections, so broadcasting is the useful
    # default. The GUI still lets the user override either choice.
    BROADCAST_TARGET_THRESHOLD = 8

    MARKERS = {
        "t": ("t0", None),
        "d": ("data", 0),
        "D": ("data", 1),
        "b": ("background", 0),
        "B": ("background", 1),
    }

    def __init__(self, data: HistogramRun, run: RunConfig):
        if run.fittype not in (0, 2):
            raise ValueError("Visual corrections currently support fittype 0 and 2")
        self.data = data
        self.fittype = run.fittype
        self._has_fixed_background = bool(run.tokens("backgr.fix"))
        self._has_fitted_background = bool(run.tokens("backgr.fit"))
        self._indices = {"forward": detector_group(data, run.tokens("forward"))}
        if run.fittype == 2:
            self._indices["backward"] = detector_group(data, run.tokens("backward"))
            if len(self._indices["forward"]) != len(self._indices["backward"]):
                raise ValueError("Asymmetry detector groups must have the same size")

        self.targets = self._make_targets()
        self.t0 = self._initial_t0(run)
        self.ranges = {
            "data": self._initial_ranges(run, "data"),
            "background": self._initial_ranges(run, "background"),
        }

    @property
    def roles(self) -> tuple[str, ...]:
        return ("forward", "backward") if self.fittype == 2 else ("forward",)

    @property
    def background_editable(self) -> bool:
        return not (self.fittype == 0 and self._has_fitted_background)

    @property
    def default_apply_all(self) -> bool:
        return len(self.targets) > self.BROADCAST_TARGET_THRESHOLD

    def _make_targets(self) -> list[HistogramTarget]:
        targets = []
        for position in range(len(self._indices["forward"])):
            for role in self.roles:
                index = self._indices[role][position]
                detector = self.data.detectors[index]
                targets.append(HistogramTarget(
                    role=role,
                    position=position,
                    detector_index=index,
                    detector_number=detector.number,
                    label=f"{role.title()} {position + 1}: {detector.number} — {detector.name}",
                ))
        return targets

    def _initial_t0(self, run: RunConfig) -> dict[tuple[str, int], float | None]:
        tokens = run.tokens("t0")
        expected = len(self._indices["forward"]) * len(self.roles)
        if len(tokens) == 1:
            configured = [float(tokens[0])] * expected
        elif len(tokens) == expected:
            configured = [float(value) for value in tokens]
        else:
            configured = []
        result = {}
        for position in range(len(self._indices["forward"])):
            for role_index, role in enumerate(self.roles):
                if configured:
                    value = configured[position * len(self.roles) + role_index]
                else:
                    detector = self.data.detectors[self._indices[role][position]]
                    value = detector.t0_bin
                result[(role, position)] = None if value is None else float(value)
        return result

    def _initial_ranges(self, run: RunConfig, name: str) -> dict[str, list[int | None]]:
        tokens = run.tokens(name)
        expected = 2 * len(self.roles)
        if len(tokens) >= expected:
            values = [int(float(value)) for value in tokens[:expected]]
            return {
                role: values[2 * role_index:2 * role_index + 2]
                for role_index, role in enumerate(self.roles)
            }
        result = {}
        for role in self.roles:
            detector = self.data.detectors[self._indices[role][0]]
            if name == "data" and None not in (detector.first_good_bin, detector.last_good_bin):
                result[role] = [int(detector.first_good_bin), int(detector.last_good_bin)]
            else:
                result[role] = [None, None]
        return result

    def counts(self, target_index: int) -> np.ndarray:
        return self.data.counts[self.targets[target_index].detector_index]

    def marker_values(self, target_index: int) -> dict[str, float | None | list[int | None]]:
        target = self.targets[target_index]
        return {
            "t0": self.t0[(target.role, target.position)],
            "data": list(self.ranges["data"][target.role]),
            "background": list(self.ranges["background"][target.role]),
        }

    def set_marker(
        self,
        target_index: int,
        key: str,
        channel: float,
        *,
        apply_all: bool = True,
    ) -> None:
        if key not in self.MARKERS:
            raise ValueError(f"Unknown correction key {key!r}")
        if not 0 <= channel <= self.data.counts.shape[1] - 1:
            raise ValueError(f"Channel must be between 0 and {self.data.counts.shape[1] - 1}")
        target = self.targets[target_index]
        name, endpoint = self.MARKERS[key]
        if name == "background" and not self.background_editable:
            raise ValueError("Background limits are ignored when backgr.fit is used")
        if name == "t0":
            channel = float(channel)
            if apply_all:
                for detector_key in self.t0:
                    self.t0[detector_key] = channel
            else:
                self.t0[(target.role, target.position)] = channel
        elif name in {"data", "background"}:
            roles = self.roles if apply_all else (target.role,)
            for role in roles:
                self.ranges[name][role][endpoint] = int(round(channel))

    @staticmethod
    def _validate_pair(name: str, role: str, pair: list[int | None]) -> None:
        if pair == [None, None]:
            return
        if None in pair:
            raise ValueError(f"Set both {name} limits for {role}")
        if pair[0] > pair[1]:
            raise ValueError(f"{name.title()} start exceeds end for {role}")

    def validate(self) -> None:
        if any(value is None for value in self.t0.values()):
            raise ValueError("Set t0 once for the selected detector groups")
        if any(not 0 <= value <= self.data.counts.shape[1] - 1 for value in self.t0.values()):
            raise ValueError("t0 is outside the raw histogram")
        range_names = ("data", "background") if self.background_editable else ("data",)
        for name in range_names:
            for role in self.roles:
                self._validate_pair(name, role, self.ranges[name][role])
            present = [self.ranges[name][role] != [None, None] for role in self.roles]
            if any(present) and not all(present):
                raise ValueError(f"Set {name} limits for both forward and backward")
        if (self.fittype == 2 and not self._has_fixed_background
                and all(self.ranges["background"][role] == [None, None] for role in self.roles)):
            raise ValueError("Set background limits for both forward and backward")

    def apply_to(self, run: RunConfig) -> None:
        self.validate()
        t0_values = []
        for position in range(len(self._indices["forward"])):
            for role in self.roles:
                value = self.t0[(role, position)]
                t0_values.append(str(int(value)) if value.is_integer() else repr(value))
        run.options["t0"] = (
            [t0_values[0]]
            if len(set(t0_values)) == 1
            else t0_values
        )
        range_names = ("data", "background") if self.background_editable else ("data",)
        for name in range_names:
            values = [
                value
                for role in self.roles
                for value in self.ranges[name][role]
            ]
            if all(value is None for value in values):
                run.options.pop(name, None)
            else:
                run.options[name] = [str(value) for value in values]
        if not self.background_editable:
            run.options.pop("background", None)
