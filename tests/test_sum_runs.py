import numpy as np
import pytest

from pysrfit.io.asymmetry import prepare_run_data
from pysrfit.io.base import DetectorInfo, HistogramRun
from pysrfit.models import AddedRun, Project, RunConfig
from pysrfit.msr import read_msr
from pysrfit.session import AnalysisSession


def _raw(counts, t0, width=0.1):
    return HistogramRun(
        np.arange(len(counts[0])) * width, counts,
        detectors=[DetectorInfo(i, f"Detector {i}", bin) for i, bin in enumerate(t0, 1)],
    )


def test_sum_aligns_counts_before_background_and_asymmetry():
    primary = _raw([[2, 2, 32, 22, 12], [1, 21, 11, 6, 6]], [2, 1])
    secondary = _raw([[4, 4, 4, 64, 44, 24], [3, 3, 43, 23, 13, 13]], [3, 2])
    member = AddedRun("extra")
    run = RunConfig(added_runs=[member], options={
        "forward": ["1"], "backward": ["2"], "packing": ["1"],
        "data": ["2", "4", "1", "3"], "background": ["0", "1", "0", "0"],
    })
    result = prepare_run_data(primary, run, added=[(member, secondary)])
    np.testing.assert_allclose(result.time_us, [0, .1, .2])
    np.testing.assert_allclose(result.metadata["background"], [6, 4])
    components = result.metadata["asymmetry_components"]
    np.testing.assert_allclose(components["forward"], [90, 60, 30])
    np.testing.assert_allclose(components["backward"], [60, 30, 15])
    np.testing.assert_allclose(components["forward_variance"], [99, 69, 39])
    np.testing.assert_allclose(components["backward_variance"], [68, 38, 23])
    assert result.metadata["summed_run_count"] == 2


def test_sum_with_fractional_addt0_and_own_dead_time_frame_count():
    primary = _raw([[10, 10, 10, 10, 10]], [1])
    primary.metadata["good_frames"] = 100
    secondary = _raw([[20, 20, 20, 20, 20]], [1])
    secondary.metadata["good_frames"] = 200
    member = AddedRun("extra", ["1.5"])
    run = RunConfig(fittype=0, added_runs=[member], dead_time_enabled=True,
                    dead_time_table_us={"1": .1}, options={
                        "forward": ["1"], "packing": ["1"], "data": ["1", "4"],
                    })
    result = prepare_run_data(primary, run, added=[(member, secondary)])
    np.testing.assert_allclose(result.time_us, [0, .1, .2])
    np.testing.assert_allclose(result.counts, np.full(3, 30 / .9))
    np.testing.assert_allclose(result.error**2, np.full(3, 20 / .9**4))
    np.testing.assert_allclose(result.metadata["adjacent_covariance"], np.full(2, 5 / .9**4))


def test_sum_import_reload_and_invalid_member_leave_no_partial_sum(tmp_path):
    primary = tmp_path / "main.bin"
    secondary = tmp_path / "extra.bin"
    incompatible = tmp_path / "bad.bin"
    for path in (primary, secondary, incompatible):
        path.write_text("data")
    msr = tmp_path / "sum.msr"
    msr.write_text(
        "Sum\nRUN main GPS PSI PSI-BIN\nADDRUN extra GPS PSI PSI-BIN\n"
        "fittype 0\nforward 1\nt0 1\naddt0 2\ndata 1 4\npacking 2\n")
    project = read_msr(msr)
    project.save(tmp_path / "sum.pysrfit")
    project = Project.load(tmp_path / "sum.pysrfit")
    assert project.runs[0].added_runs == [AddedRun("extra", ["2"])]

    calls = []

    def loader(path):
        calls.append(path)
        if path == primary:
            return _raw([[10] * 6], [1])
        if path == secondary:
            value = 20 if path.stat().st_size == 4 else 30
            return _raw([[value] * 6], [1])
        return _raw([[20] * 6], [1], width=.2)

    session = AnalysisSession(project, loader=loader)
    assert not session.ensure_data_loaded().processing_error
    np.testing.assert_allclose(session.data.counts, [60, 60])
    np.testing.assert_allclose(session.prepare_view_data(1).counts, [30] * 4)
    assert calls == [primary, secondary]
    with pytest.raises(ValueError, match="bin width"):
        session.set_added_runs([AddedRun(str(incompatible))])
    assert session.current_run.added_runs == [AddedRun("extra", ["2"])]
    np.testing.assert_allclose(session.data.counts, [60, 60])
    secondary.write_text("updated")
    assert session.ensure_data_loaded().reloaded
    np.testing.assert_allclose(session.data.counts, [80, 80])
    assert calls.count(primary) == 1
    secondary.unlink()
    assert "Added run file not found" in session.ensure_data_loaded().processing_error
    assert session.data is None
    session.set_added_runs([])
    np.testing.assert_allclose(session.data.counts, [20, 20])
