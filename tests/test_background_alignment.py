import numpy as np
import pytest

from pysrfit.io.asymmetry import make_asymmetry
from pysrfit.io.base import DetectorInfo, HistogramRun
from pysrfit.models import Project, RunConfig
from pysrfit.msr import parse_msr
from pysrfit.session import AnalysisSession


def _raw(facility="PSI"):
    counts = np.full((2, 360), 200.0)
    counts[0, :310] = 4
    counts[1, :310] = 8
    counts[:, 273:310] = 24
    return HistogramRun(np.arange(360) * 0.000390625, counts, {"facility": facility})


def _run():
    return RunConfig(options={
        "forward": ["1"], "backward": ["2"], "t0": ["312"],
        "background": ["20", "299", "25", "300"],
        "data": ["312", "351", "312", "351"],
    })


def test_aligns_each_window_in_raw_bins_and_preserves_background_variance(tmp_path):
    raw, run = _raw(), _run()
    original = make_asymmetry(raw, run)
    assert original.metadata["background_bins_used"] == {"forward": [20, 299], "backward": [25, 300]}

    run.align_background_to_beam_periods = True
    for packing in (1, 20):
        run.options["packing"] = [str(packing)]
        data = make_asymmetry(raw, run)
        assert data.metadata["background_bins_used"] == {"forward": [20, 272], "backward": [25, 277]}
        np.testing.assert_allclose(data.metadata["background"], [4, (248 * 8 + 5 * 24) / 253])
        variance = data.metadata["asymmetry_components"]["forward_variance"]
        np.testing.assert_allclose(variance, 200 * packing + packing**2 * (4 / 253))
    assert run.tokens("background") == ["20", "299", "25", "300"]

    path = tmp_path / "aligned.pysrfit"
    Project(runs=[run]).save(path)
    assert Project.load(path).runs[0].align_background_to_beam_periods


def test_keeps_short_window_and_uses_facility_period():
    raw, run = _raw("TRIUMF"), _run()
    run.align_background_to_beam_periods = True
    run.options["background"] = ["0", "49", "0", "280"]
    data = make_asymmetry(raw, run)
    assert data.metadata["background_bins_used"] == {"forward": [0, 49], "backward": [0, 221]}


def test_checks_supported_facility_and_leaves_fixed_background_alone():
    raw, run = _raw("ISIS"), _run()
    run.align_background_to_beam_periods = True
    with pytest.raises(ValueError, match="requires PSI or TRIUMF"):
        make_asymmetry(raw, run)
    run.options["backgr.fix"] = ["4", "8"]
    data = make_asymmetry(raw, run)
    assert data.metadata["background"] == [4, 8]
    assert data.metadata["background_bins_used"] == {}


@pytest.mark.parametrize(("facility", "expected"), [("PSI", True), ("TRIUMF", True), ("ISIS", False)])
def test_new_raw_run_defaults_to_alignment_only_for_supported_facilities(tmp_path, facility, expected):
    source = tmp_path / "run.bin"
    source.touch()
    raw = _raw(facility)
    raw.detectors = [DetectorInfo(1, "Forw", 312, 312, 351),
                     DetectorInfo(2, "Back", 312, 312, 351)]
    session = AnalysisSession(Project(), loader=lambda _: raw)
    session.attach_data_source(source)

    outcome = session.ensure_data_loaded()

    assert not outcome.processing_error
    assert session.current_run.align_background_to_beam_periods is expected


@pytest.mark.parametrize(("facility", "options", "expected"), [
    ("PSI", "", True),
    ("TRIUMF", "", True),
    ("ISIS", "", False),
    ("PSI", "backgr.fix 4 8", False),
    ("PSI", "fittype 0", False),
])
def test_msr_import_defaults_to_alignment_for_estimated_asymmetry_background(
        facility, options, expected):
    project = parse_msr(f"Beam alignment\nRUN run GPS {facility} PSI-BIN\n{options}\n")
    assert project.runs[0].align_background_to_beam_periods is expected


@pytest.mark.parametrize("saved_value", [False, True, "missing"])
def test_opening_native_projects_preserves_effective_alignment_setting(tmp_path, saved_value):
    source = tmp_path / "run.bin"
    source.touch()
    run = _run()
    run.source = source.name
    saved = Project(runs=[run]).to_dict()
    if saved_value == "missing":
        saved["runs"][0].pop("align_background_to_beam_periods")
    else:
        saved["runs"][0]["align_background_to_beam_periods"] = saved_value
    project = Project.from_dict(saved)
    project.location = tmp_path / "saved.pysrfit"
    session = AnalysisSession(project, loader=lambda _: _raw())

    assert not session.ensure_data_loaded().processing_error
    assert session.current_run.align_background_to_beam_periods is (saved_value is True)
    assert session.data.metadata["background_bins_used"]["forward"] == [
        20, 272 if saved_value is True else 299]
