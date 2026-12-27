import numpy as np
import pytest

from pysrfit.io.asymmetry import make_asymmetry, make_histogram
from pysrfit.io.base import HistogramRun
from pysrfit.io.dead_time import read_dead_time_csv
from pysrfit.io.loaders import load_data
from pysrfit.models import Project, RunConfig
from pysrfit.msr import read_msr
from pysrfit.session import AnalysisSession


def test_nexus_dead_time_by_detector_id_and_histogram_view_packing(tmp_path):
    h5py = pytest.importorskip("h5py")
    source = tmp_path / "run.nxs"
    with h5py.File(source, "w") as nexus:
        entry = nexus.create_group("raw_data_1")
        entry.attrs["NX_class"] = "NXentry"
        entry["good_frames"] = [100]
        detector = entry.create_group("instrument/detector_1")
        detector.attrs["NX_class"] = "NXdetector"
        detector["dead_time"] = [[10.0, 20.0]]
        detector["dead_time"].attrs["units"] = "ns"
        detector["spectrum_index"] = [2, 1]
        detector["counts"] = [[100, 25, 50, 25], [0, 100, 50, 25]]
        detector["raw_time"] = np.arange(4) * 0.1
        detector["raw_time"].attrs["units"] = "us"
        group = entry.create_group("detector_1")
        group.attrs["NX_class"] = "NXdata"
        group.attrs["signal"] = "counts"
        group["counts"] = detector["counts"]
        group["raw_time"] = detector["raw_time"]

    raw = load_data(source)
    assert raw.metadata["good_frames"] == 100
    assert [(d.number, d.metadata["dead_time_us"]) for d in raw.detectors] == [
        (2, 0.02), (1, 0.01)]
    msr = tmp_path / "run.msr"
    msr.write_text(
        "Calibrated run\nRUN run.nxs EMU ISIS NEXUS\n"
        "fittype 0\nforward 2 1\nt0 0 1\ndata 0 1\npacking 2\n"
        "deadtime-cor file\n"
    )
    session = AnalysisSession(read_msr(msr))
    assert session.current_run.dead_time_enabled
    assert not session.ensure_data_loaded().processing_error
    counts = np.array([[100, 25], [100, 50]])
    denominators = 1 - counts * np.array([[0.002], [0.001]])
    expected = (counts / denominators).sum(axis=0)
    variance = (counts / denominators**4).sum(axis=0)
    np.testing.assert_allclose(session.data.counts, [expected.sum()])
    np.testing.assert_allclose(session.data.error**2, [variance.sum()])
    view = session.prepare_view_data(1)
    np.testing.assert_allclose(view.counts, expected)
    np.testing.assert_allclose(view.error**2, variance)
    np.testing.assert_array_equal(session.raw_data.counts, raw.counts)


def test_dead_time_csv_and_frame_override_survive_save_and_background(tmp_path):
    csv = tmp_path / "calibration.csv"
    csv.write_text("detector,dead_time_us\n1,0.02\n2,0\n")
    run = RunConfig(
        dead_time_enabled=True,
        dead_time_table_us=read_dead_time_csv(csv),
        dead_time_good_frames=100,
        options={"forward": ["1"], "backward": ["2"], "t0": ["1"],
                 "background": ["0", "0", "0", "0"], "packing": ["2"]},
    )
    path = tmp_path / "run.pysrfit"
    Project(runs=[run]).save(path)
    run = Project.load(path).runs[0]
    raw = HistogramRun(
        [0, 0.1, 0.2], [[20, 100, 100], [10, 70, 70]], {"good_frames": 200})
    result = make_asymmetry(raw, run)
    forward = 2 * (100 / 0.8 - 20 / 0.96)
    backward = 120
    components = result.metadata["asymmetry_components"]
    assert result.asymmetry[0] == pytest.approx((forward - backward) / (forward + backward))
    assert components["forward_variance"][0] == pytest.approx(
        2 * 100 / 0.8**4 + 4 * 20 / 0.96**4)
    assert components["backward_variance"][0] == pytest.approx(180)


def test_enabled_correction_reports_missing_inputs_and_saturated_bins():
    raw = HistogramRun([0, 1, 2], [[200, 1, 2]])
    run = RunConfig(fittype=0, options={"forward": ["1"], "t0": ["0"]})
    np.testing.assert_array_equal(make_histogram(raw, run).counts, [200, 1, 2])
    run.dead_time_enabled = True
    with pytest.raises(ValueError, match="requires the number of good frames"):
        make_histogram(raw, run)
    run.dead_time_good_frames = 10
    with pytest.raises(ValueError, match="No dead-time calibration for detector 1"):
        make_histogram(raw, run)
    run.dead_time_table_us = {"1": 0.1}
    with pytest.raises(ValueError, match="saturated for detector 1, raw bin 0"):
        make_histogram(raw, run)
    run.options["data"] = ["1", "2"]
    np.testing.assert_allclose(make_histogram(raw, run).counts, [1 / 0.99, 2 / 0.98])


def test_switching_files_clears_run_specific_frame_override(tmp_path):
    reference = tmp_path / "run1.nxs"
    following = tmp_path / "run2.nxs"
    for path in (reference, following):
        path.touch()
    run = RunConfig(
        source=str(reference), dead_time_enabled=True,
        dead_time_good_frames=100, dead_time_table_us={"1": 0.02},
    )
    session = AnalysisSession(Project(runs=[run]))
    session.attach_data_source(reference)
    assert run.dead_time_good_frames == 100
    session.attach_data_source(following)
    assert run.dead_time_good_frames is None
    assert run.dead_time_enabled
    assert run.dead_time_table_us == {"1": 0.02}
