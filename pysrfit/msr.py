"""Conservative musrfit .msr importer for pysrfit; unsupported sections are retained."""
from __future__ import annotations
from pathlib import Path
import re
from .io.asymmetry import default_background_alignment
from .models import FIT_CHI_SQUARE, FIT_POISSON, AddedRun, Parameter, Project, RunConfig
from .parameters import format_parameter_text

HEADERS = {"TITLE", "FITPARAMETER", "THEORY", "FUNCTIONS", "GLOBAL",
           "RUN", "COMMANDS", "FOURIER", "PLOT", "STATISTIC"}


def _body(line: str) -> str:
    """Remove common MSR inline comments, not arbitrary expression syntax."""
    return line.split("#", 1)[0].split("(", 1)[0].strip()


def _split_sections(raw: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {"PREAMBLE": []}
    section = "PREAMBLE"
    for line in raw.splitlines():
        stripped = line.strip()
        # musrfit section headers are uppercase. Keep this case-sensitive so
        # directives such as FOURIER's ``plot POWER`` are not mistaken for a
        # new PLOT section.
        first = stripped.split(None, 1)[0] if stripped else ""
        if first in HEADERS and not stripped.startswith("#"):
            section = first
            sections.setdefault(section, [])
            # Preserve RUN and PLOT etc header arguments within their blocks.
            sections[section].append(line)
        else:
            sections[section].append(line)
    return sections


def _dead_time_mode(values: list[str]) -> str:
    if len(values) != 1 or values[0].lower() not in {"no", "file", "estimate"}:
        raise ValueError("deadtime-cor expects no, file, or estimate")
    return values[0].lower()


def parse_msr(text: str, *, source: str | Path | None = None) -> Project:
    sections = _split_sections(text)
    title = next((line.strip() for line in sections["PREAMBLE"] if line.strip() and not line.lstrip().startswith("#")), "Untitled")
    parameters: list[Parameter] = []
    for line in sections.get("FITPARAMETER", [])[1:]:
        parts = _body(line).split()
        if not parts or not re.fullmatch(r"\d+", parts[0]):
            continue
        if len(parts) < 4:
            raise ValueError(f"Incomplete FITPARAMETER line: {line}")
        def boundary(i: int):
            if i >= len(parts) or parts[i].lower() == "none":
                return None
            return float(parts[i])
        parameters.append(Parameter(
            index=int(parts[0]), name=parts[1], value=float(parts[2]),
            step=float(parts[3]), pos_error=parts[4] if len(parts) > 4 else "none",
            lower=boundary(5), upper=boundary(6)))
    global_dead_time = "no"
    for line in sections.get("GLOBAL", []):
        bits = _body(line).split()
        if bits and bits[0].lower() == "deadtime-cor":
            global_dead_time = _dead_time_mode(bits[1:])

    runs: list[RunConfig] = []
    run_dead_time_modes: list[str] = []
    current: RunConfig | None = None
    added_t0_index = 0
    for line in sections.get("RUN", []):
        bits = _body(line).split()
        if not bits:
            continue
        if bits[0].upper() == "RUN":
            current = RunConfig(source=bits[1] if len(bits) > 1 else "",
                                instrument=bits[2] if len(bits) > 2 else "",
                                facility=bits[3] if len(bits) > 3 else "",
                                format_hint=bits[4] if len(bits) > 4 else "")
            runs.append(current)
            run_dead_time_modes.append("no")
            added_t0_index = 0
        elif current is not None:
            key = bits[0].lower()
            if key == "addrun":
                if len(bits) < 2:
                    raise ValueError("ADDRUN requires a data file")
                current.added_runs.append(AddedRun(bits[1]))
                continue
            if key == "addt0":
                if len(bits) < 2 or added_t0_index >= len(current.added_runs):
                    raise ValueError("Each addt0 line needs a matching ADDRUN and t0 values")
                current.added_runs[added_t0_index].t0 = bits[1:]
                added_t0_index += 1
                continue
            if key == "deadtime-cor":
                run_dead_time_modes[-1] = _dead_time_mode(bits[1:])
                continue
            current.options[key] = bits[1:]
            if key == "fittype" and len(bits) > 1:
                current.fittype = int(bits[1])
    for run, mode in zip(runs, run_dead_time_modes):
        if run.facility:
            run.align_background_to_beam_periods = default_background_alignment(run)
        # A GLOBAL file directive applies to each RUN in musrfit.
        run.dead_time_enabled = "file" in (global_dead_time, mode)
        if not run.dead_time_enabled and "estimate" in (global_dead_time, mode):
            raise ValueError(
                "deadtime-cor estimate is unsupported. Use deadtime-cor file with "
                "a calibrated NeXus file, or import a calibration CSV in Runs / Data.")

    def block(name):
        return "\n".join(sections.get(name, [])[1:]).strip()
    parameter_template = "\n".join(sections.get("FITPARAMETER", [])[1:]).strip("\n")
    parameter_template = "\n".join(
        "# number name value step min max"
        if "pos_error" in line.casefold() and "boundar" in line.casefold()
        else line
        for line in parameter_template.splitlines()
    )
    commands = {_body(line).upper() for line in sections.get("COMMANDS", [])[1:]}
    project = Project(title=title, parameters=parameters,
                      # Import without losing digits from the source. The GUI's
                      # four-digit default applies when the user formats or fits.
                      parameter_text=format_parameter_text(
                          parameters, parameter_template, significant_digits=15),
                      theory=block("THEORY"),
                      functions_text=block("FUNCTIONS"), runs=runs,
                      fit_method=FIT_POISSON if "MAX_LIKELIHOOD" in commands else FIT_CHI_SQUARE,
                      source_msr=text, msr_sections=sections)
    if source is not None:
        project.location = Path(source).resolve()
    if "PLOT" in sections:
        for line in sections["PLOT"]:
            items = _body(line).split()
            if items and items[0].lower() == "range" and len(items) >= 3:
                start, stop = float(items[1]), float(items[2])
                if stop <= start:
                    raise ValueError("PLOT time range must have increasing limits")
                project.display.update(t_start=start, t_stop=stop)
                if len(items) >= 5:
                    y_min, y_max = float(items[3]), float(items[4])
                    if y_max > y_min:
                        project.display.update(
                            y_min=y_min, y_max=y_max, y_auto=False)
                break
        for line in sections["PLOT"]:
            items = _body(line).split()
            if items and items[0].lower() == "view_packing" and len(items) >= 2:
                packing = int(float(items[1]))
                if packing < 1:
                    raise ValueError("PLOT view_packing must be positive")
                project.display["view_packing"] = packing
                break
    return project


def read_msr(path: str | Path) -> Project:
    path = Path(path)
    return parse_msr(path.read_text(encoding="utf-8-sig"), source=path)
