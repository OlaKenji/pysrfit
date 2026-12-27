from pathlib import Path

import numpy as np
import pytest

from pysrfit.io.base import UnsupportedFormatError
from pysrfit.io.loaders import load_data
from pysrfit.io.readers.nexus import NexusLoader
from pysrfit.models import Project, RunConfig
from pysrfit.session import AnalysisSession


@pytest.fixture
def multiperiod_nexus(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "EMU00000001.nxs"
    with h5py.File(path, "w") as nexus:
        entry = nexus.create_group("raw_data_1")
        entry.attrs["NX_class"] = "NXentry"
        entry["periods/labels"] = b"light off|light on"
        entry["periods/labels"].attrs["separator"] = "|"
        entry["periods/good_frames"] = [101, 202]
        entry["good_frames"] = 303
        detector = entry.create_group("instrument/detector_1")
        detector.attrs["NX_class"] = "NXdetector"
        detector["counts"] = [[[20, 40, 35, 30], [20, 25, 30, 25]],
                              [[10, 30, 60, 50], [10, 25, 35, 30]]]
        detector["raw_time"] = np.arange(5) * 0.1
        detector["raw_time"].attrs["units"] = "us"
        detector["spectrum_index"] = [2, 1]
        detector["time_zero_bin"] = [[0.5, 0.5], [1.5, 1.5]]
        detector["first_good_bin"] = [[1, 1], [2, 2]]
        detector["last_good_bin"] = [[2, 2], [3, 3]]
        detector["dead_time"] = [[10.0, 20.0], [15.0, 30.0]]
        detector["dead_time"].attrs["units"] = "ns"
        detector["grouping"] = [[1, 2], [1, 2]]
        detector["grouping"].attrs["name_groups"] = "Fwd;Bwd"
        data = entry.create_group("detector_1")
        data.attrs["NX_class"] = "NXdata"
        data["counts"] = detector["counts"]
        data["raw_time"] = detector["raw_time"]
    return path


def test_modern_period_selection_uses_period_specific_metadata(multiperiod_nexus):
    assert NexusLoader.period_labels(multiperiod_nexus) == ("light off", "light on")
    with pytest.raises(UnsupportedFormatError, match="contains 2 NeXus periods"):
        load_data(multiperiod_nexus)
    for invalid in (0, 3):
        with pytest.raises(UnsupportedFormatError, match="out of range"):
            load_data(multiperiod_nexus, period=invalid)
    for invalid in (1.0, True):
        with pytest.raises(UnsupportedFormatError, match="one-based integer"):
            load_data(multiperiod_nexus, period=invalid)
    for period, frames, t0, first, last, dead_time, counts in (
        (1, 101, 0.5, 1, 2, 0.02, [20, 40, 35, 30]),
        (2, 202, 1.5, 2, 3, 0.03, [10, 30, 60, 50]),
    ):
        data = load_data(multiperiod_nexus, period=period)
        assert data.metadata["period"] == period
        assert data.metadata["good_frames"] == frames
        info = data.detectors[0]
        assert (info.number, info.t0_bin, info.first_good_bin, info.last_good_bin) == (
            2, t0, first, last)
        assert info.metadata["dead_time_us"] == pytest.approx(dead_time)
        np.testing.assert_array_equal(data.counts[0], counts)
        np.testing.assert_allclose(data.time_us, [0.05, 0.15, 0.25, 0.35])


def test_multiperiod_reader_does_not_use_total_good_frames(multiperiod_nexus):
    import h5py

    with h5py.File(multiperiod_nexus, "r+") as nexus:
        del nexus["raw_data_1/periods/good_frames"]
    assert "good_frames" not in load_data(multiperiod_nexus, period=2).metadata


def test_hdf5_legacy_flattened_periods(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "legacy.nxs"
    with h5py.File(path, "w") as nexus:
        entry = nexus.create_group("run")
        entry.attrs["NX_class"] = "NXentry"
        entry["switching_states"] = 2
        entry["instrument/beam/frames_period"] = [100, 200]
        group = entry.create_group("histogram_data_1")
        group.attrs["NX_class"] = "NXdata"
        group["counts"] = np.arange(16).reshape(4, 4)
        group["counts"].attrs.update(t0_bin=[1, 1, 2, 2], first_good_bin=2, last_good_bin=4)
        group["raw_time"] = (np.arange(4) + 0.5) * 0.1
        group["raw_time"].attrs["units"] = "microseconds"
        detector = entry.create_group("instrument/detector")
        detector.attrs["NX_class"] = "NXdetector"
        detector["deadtimes"] = [0.01, 0.02, 0.03, 0.04]
    data = load_data(path, period=2)
    np.testing.assert_array_equal(data.counts, [[8, 9, 10, 11], [12, 13, 14, 15]])
    assert data.metadata["good_frames"] == 200
    assert [detector.t0_bin for detector in data.detectors] == [1, 1]
    assert [detector.last_good_bin for detector in data.detectors] == [3, 3]
    assert [detector.metadata["dead_time_us"] for detector in data.detectors] == [0.03, 0.04]


def test_periods_survive_project_reload_and_use_separate_cache(multiperiod_nexus, tmp_path):
    project = Project(runs=[RunConfig(
        source=str(multiperiod_nexus), period=period,
        fittype=0, options={"forward": ["2"], "packing": ["1"]})
        for period in (1, 2)])
    path = tmp_path / "periods.pysrfit"
    project.save(path)
    session = AnalysisSession(Project.load(path))
    assert all(not outcome.processing_error for _, outcome in session.ensure_all_data_loaded())
    assert [run.period for run in session.project.runs] == [1, 2]
    assert [session.state(i).raw_data.counts[0, 2] for i in (0, 1)] == [35, 60]
    assert not session.ensure_data_loaded(index=0).loaded
    session.project.runs[0].period = 2
    assert session.ensure_data_loaded(index=0).reloaded
    assert session.raw_data.counts[0, 2] == 60


def test_gui_imports_all_periods_and_can_replace_one(multiperiod_nexus, tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    widgets = pytest.importorskip("PyQt5.QtWidgets")
    from pysrfit.gui.main_window import MainWindow

    app = widgets.QApplication.instance() or widgets.QApplication([])
    window = MainWindow()
    pick = widgets.QInputDialog
    try:
        def all_periods(*args):
            assert args[3] == ["Period 1 — light off", "Period 2 — light on",
                               "All periods as separate runs"]
            return args[3][-1], True

        monkeypatch.setattr(pick, "getItem", all_periods)
        analysis = window.add_analysis(data_path=multiperiod_nexus)
        assert [run.period for run in analysis.project.runs] == [1, 2]
        assert "P1 (light off)" in analysis.run_combo.itemText(0)
        assert "P2 (light on)" in analysis.run_combo.itemText(1)
        assert len(analysis.session.prepared_runs()) == 2
        path = tmp_path / "periods.pysrfit"
        analysis.project.save(path)
        reopened = window.add_analysis(path=path)
        assert [run.period for run in reopened.project.runs] == [1, 2]
        assert len(reopened.session.prepared_runs()) == 2

        monkeypatch.setattr(pick, "getItem", lambda *args: (args[3][1], True))
        reopened._run_selected(0)
        monkeypatch.setattr(widgets.QFileDialog, "getOpenFileName",
                            lambda *args: (str(multiperiod_nexus), ""))
        reopened.change_data_source_dialog()
        assert reopened.project.runs[0].period == 2
        assert reopened.raw_data.metadata["period_label"] == "light on"

        monkeypatch.setattr(pick, "getItem", lambda *args: ("", False))
        reopened.add_run_files([multiperiod_nexus])
        assert len(reopened.project.runs) == 2
    finally:
        window.close()
        app.processEvents()


def test_legacy_emu_114189_real_periods():
    from pysrfit.core.fit import fit_global

    pytest.importorskip("pyhdf.V")
    path = Path(__file__).parent / "data/isis/emu/EMU00114189.nxs"
    if not path.is_file():
        pytest.skip("Local ISIS EMU fixture unavailable")
    assert NexusLoader.period_labels(path) == ("light off", "light on")
    session = AnalysisSession()
    for period, frames, total in ((1, 162500, 90191374), (2, 162502, 90184603)):
        session.attach_data_source(path, period=period, new_run=period > 1)
        assert not session.ensure_data_loaded().processing_error
        data = session.raw_data
        assert data.counts.shape == (96, 2048)
        assert data.counts.sum() == total
        assert data.metadata["run_number"] == 114189
        assert data.metadata["good_frames"] == frames
        assert data.detectors[0].t0_bin == pytest.approx(9.5, abs=1e-5)
        assert data.detectors[0].first_good_bin == 23
        assert session.current_run.period == period
        assert session.data.kind == "asymmetry"
    result = fit_global(session.project, [
        (run, data) for _, run, data in session.prepared_runs()])
    assert result.valid
    assert result.run_points == [862, 862]
