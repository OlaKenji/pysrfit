import numpy as np
import pytest

from pysrfit.core.fit import fit_global
from pysrfit.corrections import RunCorrectionState
from pysrfit.io.asymmetry import make_asymmetry, make_histogram
from pysrfit.io.base import HistogramRun
from pysrfit.io.loaders import load_data
from pysrfit.models import AddedRun, Parameter, Project, RunConfig


def test_shared_fractional_t0_shifts_time_without_rebinning_counts():
    time = np.arange(8) * 0.1
    raw = HistogramRun(time, [np.arange(10, 18), np.arange(20, 28)])
    run = RunConfig(options={
        "forward": ["1"], "backward": ["2"], "t0": ["2"], "packing": ["2"],
        "data": ["2", "7", "2", "7"], "backgr.fix": ["0", "0"],
    })
    integer = make_asymmetry(raw, run)
    run.options["t0"] = ["2.25"]
    fractional = make_asymmetry(raw, run)
    np.testing.assert_array_equal(fractional.values, integer.values)
    np.testing.assert_array_equal(fractional.error, integer.error)
    np.testing.assert_allclose(fractional.time_us, integer.time_us - 0.025)


def test_fractional_histogram_packing_combines_weights_before_squaring():
    raw = HistogramRun(np.arange(7) * 0.1, [[10] * 7, [4, 8, 12, 16, 20, 24, 28]])
    run = RunConfig(fittype=0, options={
        "forward": ["1", "2"], "t0": ["1.25", "1.75"], "packing": ["2"],
        "data": ["1", "6"],
    })
    result = make_histogram(raw, run)
    # The shifted detector contributes 0.5 of each boundary bin and all
    # of each interior bin. The last raw bin cannot serve as a left edge.
    np.testing.assert_allclose(result.time_us, [0.025, 0.225])
    np.testing.assert_allclose(result.counts, [44, 60])
    np.testing.assert_allclose(result.error**2, [38, 50])
    np.testing.assert_allclose(result.metadata["adjacent_covariance"], [4])


def test_fractional_asymmetry_fit_matches_dense_covariance():
    raw = HistogramRun(np.arange(8) * 0.1, [
        [100, 98, 96, 93, 91, 87, 86, 84],
        [76, 75, 74, 73, 72, 71, 70, 69],
    ])
    run = RunConfig(options={
        "forward": ["1"], "backward": ["2"], "t0": ["1.25", "1.75"],
        "data": ["2", "7", "2", "6"], "backgr.fix": ["0", "0"],
        "fit": ["0.1", "0.39"],
    })
    data = make_asymmetry(raw, run)
    project = Project(theory="asymmetry 1", parameters=[Parameter(1, "A", 0.1)], runs=[run])
    fit = fit_global(project, [(run, data)])
    # Independently build the overlap matrix for backward raw bins 3 through 6.
    weights = np.array([[.5, .5, 0, 0], [0, .5, .5, 0], [0, 0, .5, .5]])
    f = raw.counts[0, 3:6]
    b = weights @ raw.counts[1, 3:7]
    df = 2 * b / (f + b)**2
    db = -2 * f / (f + b)**2
    covariance = np.diag(df**2 * f) + (
        db[:, None] * (weights * raw.counts[1, 3:7])) @ (db[:, None] * weights).T
    values = (f - b) / (f + b)
    unit_weights = np.linalg.solve(covariance, np.ones(3))
    expected = values @ unit_weights / unit_weights.sum()
    residual = values - expected
    assert fit.valid
    assert fit.ndf == 2
    assert fit.values[1] == pytest.approx(expected, abs=1e-7)
    assert fit.chi2 == pytest.approx(residual @ np.linalg.solve(covariance, residual), abs=1e-9)


def test_visual_corrections_preserve_fractional_t0_and_integer_ranges():
    raw = HistogramRun(np.arange(10), [[10] * 10, [10] * 10])
    run = RunConfig(options={
        "forward": ["1"], "backward": ["2"], "t0": ["2.25", "3.5"],
        "data": ["4", "8", "4", "8"], "backgr.fix": ["0", "0"],
    })
    state = RunCorrectionState(raw, run)
    assert state.marker_values(0)["t0"] == 2.25
    state.set_marker(1, "t", 3.75, apply_all=False)
    state.set_marker(0, "d", 5.2, apply_all=False)
    state.apply_to(run)
    assert run.tokens("t0") == ["2.25", "3.75"]
    assert run.tokens("data") == ["5", "8", "4", "8"]


@pytest.mark.parametrize(("forward", "backward", "counts"), [
    (["1", "3", "4"], ["2"], ([100, 110, 120], [20, 20, 20])),
    (["1"], ["2", "3", "4"], ([50, 50, 50], [70, 80, 90])),
])
def test_unequal_groups_preserve_and_align_every_detector(forward, backward, counts):
    raw = HistogramRun(np.arange(8), [
        [50] * 8, [20] * 8, [10, 20, 30, 40, 50, 60, 70, 80], [5] * 8,
    ])
    run = RunConfig(options={
        "forward": forward, "backward": backward, "t0": ["0", "1", "2.5", "3"],
        "data": ["1", "3", "2", "4"], "backgr.fix": ["0", "0"],
    })
    data = make_asymmetry(raw, run)
    np.testing.assert_array_equal(data.metadata["t0"], [0, 1, 2.5, 3])
    components = data.metadata["asymmetry_components"]
    np.testing.assert_allclose(components["forward"], counts[0])
    np.testing.assert_allclose(components["backward"], counts[1])

    state = RunCorrectionState(raw, run)
    assert [target.detector_number for target in state.targets] == [1, 2, 3, 4]
    assert [state.marker_values(i)["t0"] for i in range(4)] == [0, 1, 2.5, 3]
    state.set_marker(3, "t", 3.25, apply_all=False)
    state.apply_to(run)
    assert run.tokens("t0") == ["0", "1", "2.5", "3.25"]


def test_unequal_groups_with_individual_added_run_time_zero():
    raw = HistogramRun(np.arange(6), [[10] * 6, [20] * 6, [5, 10, 15, 20, 25, 30]])
    member = AddedRun("other", ["1", "1", "2"])
    run = RunConfig(added_runs=[member], options={
        "forward": ["1"], "backward": ["2-3"], "t0": ["1"],
        "data": ["1", "3", "1", "3"], "backgr.fix": ["0", "0"],
    })
    data = make_asymmetry(raw, run, added=[(member, raw)])
    components = data.metadata["asymmetry_components"]
    np.testing.assert_allclose(components["forward"], [20, 20, 20])
    np.testing.assert_allclose(components["backward"], [65, 75, 85])


def test_nexus_retains_fractional_bin_metadata(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "fractional.nxs"
    with h5py.File(path, "w") as nexus:
        entry = nexus.create_group("entry")
        entry.attrs["NX_class"] = "NXentry"
        detector = entry.create_group("instrument/detector_1")
        detector["time_zero_bin"] = [2.25, 2.75]
        group = entry.create_group("detector_1")
        group.attrs["NX_class"] = "NXdata"
        group["counts"] = [[10] * 8, [12] * 8]
        group["raw_time"] = np.arange(8) * 0.1
        group["raw_time"].attrs["units"] = "us"
    assert [det.t0_bin for det in load_data(path).detectors] == [2.25, 2.75]
