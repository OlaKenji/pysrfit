from pathlib import Path
import struct
import numpy as np
import pytest
from pysrfit.io.base import DetectorInfo, UnsupportedFormatError, HistogramRun
from pysrfit.io.loaders import LOADERS, load_data
from pysrfit.io.readers.musrroot import (
    _hal_layout,
    _lem_layout,
    _suggested_run_configuration,
)
from pysrfit.io.asymmetry import (
    asymmetry_from_components,
    detector_group,
    make_asymmetry,
    make_histogram,
)
from pysrfit.models import Project, RunConfig
from pysrfit.session import AnalysisSession


DATA_DIR = Path(__file__).parent / "data"


def local_fixture(*parts: str) -> Path:
    """Return an optional, locally held test-data file or skip its test."""
    path = DATA_DIR.joinpath(*parts)
    if not path.is_file():
        pytest.skip(f"Local test fixture is unavailable: {path.name}")
    return path


def write_minimal_psi_bin(path: Path) -> None:
    """Create a small redistributable PSI-BIN fixture from the public layout."""
    header = bytearray(1024)
    header[:2] = b"1N"

    def integer(offset: int, value: int, size: int = 2) -> None:
        struct.pack_into("<h" if size == 2 else "<i", header, offset, value)

    def real(offset: int, value: float) -> None:
        struct.pack_into("<f", header, offset, value)

    def text(offset: int, length: int, value: str) -> None:
        encoded = value.encode("ascii")[:length]
        header[offset:offset + length] = encoded.ljust(length, b" ")

    integer(2, 0)
    integer(6, 42)
    integer(28, 8)
    integer(30, 2)
    integer(128, 2)
    integer(130, 128)
    integer(132, 1)
    integer(134, 1)
    text(138, 10, "Sample")
    text(148, 10, "5.0K")
    text(158, 10, "25G")
    text(168, 10, "long")
    text(178, 10, "GPS")
    text(218, 9, "01-JAN-26")
    text(227, 9, "01-JAN-26")
    text(236, 8, "10:00:00")
    text(244, 8, "10:10:00")
    text(860, 62, "Synthetic PSI-BIN fixture")
    text(948, 4, "Forw")
    text(952, 4, "Back")
    for position, (t0, first, last) in enumerate(((2, 3, 7), (3, 4, 7))):
        integer(458 + 2 * position, t0)
        integer(490 + 2 * position, first)
        integer(522 + 2 * position, last)
    real(716, 5.0)
    real(738, 0.1)
    real(1012, 0.01)

    records = np.zeros((2, 128), dtype="<i4")
    records[0, :8] = [1, 2, 10, 20, 18, 12, 8, 4]
    records[1, :8] = [2, 1, 3, 12, 21, 17, 9, 5]
    for position in range(2):
        integer(296 + 4 * position, int(records[position, :8].sum()), size=4)
    integer(424, int(records.sum()), size=4)
    path.write_bytes(header + records.tobytes())


def test_csv_3col_and_uncertainty_guard(tmp_path):
    file = tmp_path / "data.csv"
    np.savetxt(file, [[0, .2, .01], [1, .1, .01]], delimiter=",")
    s = load_data(file)
    assert np.allclose(s.asymmetry, [.2, .1])
    np.savetxt(file, [[0, .2], [1, .1]], delimiter=",")
    with pytest.raises(UnsupportedFormatError, match="no uncertainties"):
        load_data(file)


def test_histogram_asymmetry_and_alignment():
    t = np.arange(50) * 0.01
    counts = np.vstack([np.zeros_like(t), np.zeros_like(t),
                        np.full_like(t, 110.), np.full_like(t, 90.)])
    data = HistogramRun(t, counts)
    run = RunConfig(options={"forward": ["3"], "backward": ["4"],
                             "t0": ["10", "12"], "background": ["0", "5", "0", "5"],
                             "data": ["14", "30", "16", "32"], "packing": ["2"]})
    # Constant histograms subtract to zero and receive the musrfit fallback.
    zero = make_asymmetry(data, run)
    np.testing.assert_array_equal(zero.asymmetry, np.zeros(8))
    np.testing.assert_array_equal(zero.error, np.ones(8))
    counts[2, :6] = 10
    counts[3, :6] = 10
    s = make_asymmetry(HistogramRun(t, counts), run)
    assert len(s.time_us) == 8
    assert np.allclose(s.asymmetry, (100 - 80)/(100 + 80))
    assert np.all(s.error > 0)
    changed, changed_error = asymmetry_from_components(s, 2.0)
    assert np.allclose(changed, (2 * 100 - 80) / (2 * 100 + 80))
    assert np.all(changed_error > 0)
    assert not np.allclose(changed, s.asymmetry)
    assert np.all(changed > s.asymmetry)


def test_asymmetry_keeps_negative_and_zero_denominators_in_prepared_data():
    raw = HistogramRun(np.arange(5) * 0.01, [[10, 10, 8, 8, 14], [10, 10, 9, 12, 12]])
    run = RunConfig(options={
        "forward": ["1"], "backward": ["2"], "t0": ["2"],
        "background": ["0", "1", "0", "1"], "data": ["2", "4", "2", "4"],
    })

    spectrum = make_asymmetry(raw, run)

    np.testing.assert_allclose(spectrum.time_us, [0.0, 0.01, 0.02])
    np.testing.assert_allclose(spectrum.asymmetry, [1 / 3, 0, 1 / 3])
    # The first bin has corrected counts (-2, -1) and counting variances (13, 14).
    np.testing.assert_allclose(spectrum.error[:2], [2 * np.sqrt(13 + 4 * 14) / 9, 1])


def test_detector_groups_align_each_histogram_by_its_t0():
    time = np.arange(30) * 0.01
    counts = np.zeros((4, 30))
    # The same signal begins at a different raw channel in each detector.
    for detector, t0 in enumerate((5, 7, 6, 8)):
        counts[detector, :] = 2
        counts[detector, t0:t0 + 10] = 12 + detector
    detectors = [DetectorInfo(i + 1, name, t0) for i, (name, t0) in enumerate(
        zip(("F1", "F2", "B1", "B2"), (5, 7, 6, 8)))]
    raw = HistogramRun(time, counts, detectors=detectors)
    run = RunConfig(fittype=2, options={
        "forward": ["1-2"], "backward": ["3", "4"],
        "background": ["0", "3", "0", "3"], "data": ["5", "14", "6", "15"],
        "packing": ["1"],
    })
    spectrum = make_asymmetry(raw, run)
    assert detector_group(raw, ["F1", "2"]) == [0, 1]
    assert len(spectrum.time_us) == 10
    assert spectrum.metadata["t0"] == [5.0, 6.0, 7.0, 8.0]
    assert np.all(np.isfinite(spectrum.asymmetry))


def test_one_t0_value_applies_to_every_detector():
    time = np.arange(30) * 0.01
    counts = np.full((4, 30), 2.0)
    counts[:, 5:20] = np.asarray([[12], [14], [10], [11]])
    raw = HistogramRun(
        time,
        counts,
        detectors=[DetectorInfo(i + 1, name) for i, name in enumerate(
            ("F1", "F2", "B1", "B2"))],
    )
    run = RunConfig(fittype=2, options={
        "forward": ["1-2"], "backward": ["3-4"], "t0": ["5"],
        "background": ["0", "3", "0", "3"],
        "data": ["5", "19", "5", "19"], "packing": ["1"],
    })

    spectrum = make_asymmetry(raw, run)

    assert spectrum.metadata["t0"] == [5.0, 5.0, 5.0, 5.0]
    assert np.all(np.isfinite(spectrum.asymmetry))


def test_single_histogram_preparation_keeps_raw_counts():
    time = np.arange(20) * 0.1
    counts = np.full((1, 20), 4.0)
    counts[0, 5:] = np.arange(15) + 20
    raw = HistogramRun(time, counts, detectors=[DetectorInfo(1, "Forward", 5, 6, 15)])
    run = RunConfig(fittype=0, options={
        "forward": ["1"], "background": ["0", "3"],
        "data": ["6", "15"], "packing": ["2"],
    })
    spectrum = make_histogram(raw, run)
    assert spectrum.kind == "histogram"
    assert np.allclose(spectrum.counts, [43, 47, 51, 55, 59])
    assert spectrum.metadata["background_per_packed_bin"] == 8
    assert np.allclose(spectrum.error, np.sqrt(spectrum.counts))


def test_unrecognized_binary_does_not_get_misread(tmp_path):
    p = tmp_path / "raw.bin"
    p.write_bytes(b"\x00\x01\x02\x03")
    with pytest.raises(UnsupportedFormatError, match="No reader"):
        load_data(p)


def test_minimal_psi_bin_is_loaded_and_configured(tmp_path):
    path = tmp_path / "deltat_tdc_gps_0042.bin"
    write_minimal_psi_bin(path)

    raw = load_data(path)

    assert raw.counts.shape == (2, 8)
    assert raw.metadata["facility"] == "PSI"
    assert raw.metadata["instrument"] == "GPS"
    assert raw.metadata["format"] == "PSI-BIN"
    assert raw.metadata["run_number"] == 42
    assert raw.channel_width_us == pytest.approx(0.01)
    assert [detector.name for detector in raw.detectors] == ["Forw", "Back"]
    assert [detector.t0_bin for detector in raw.detectors] == [2, 3]
    assert np.array_equal(raw.counts[0], [1, 2, 10, 20, 18, 12, 8, 4])
    assert raw.metadata["suggested_run_configuration"]["forward"] == [2]
    assert raw.metadata["suggested_run_configuration"]["backward"] == [1]


def test_psi_bin_rejects_truncated_payload(tmp_path):
    path = tmp_path / "run.bin"
    write_minimal_psi_bin(path)
    path.write_bytes(path.read_bytes()[:-512])

    with pytest.raises(UnsupportedFormatError, match="truncated"):
        load_data(path)


def test_instrument_suggestions_require_the_complete_expected_layout():
    hal = [
        DetectorInfo(number, name)
        for number, name in _hal_layout().items()
    ]
    assert _suggested_run_configuration(
        "LMU_BULKMUSR_HAL9500", hal)["forward"] == [2]
    hal[-1] = DetectorInfo(9, "New F8 hardware")
    assert not _suggested_run_configuration("LMU_BULKMUSR_HAL9500", hal)

    lem = [
        DetectorInfo(number, name)
        for number, name in _lem_layout().items()
    ]
    assert _suggested_run_configuration("LEM", lem)["forward"] == [1, 5]
    lem[16] = DetectorInfo(41, "Updated LEM detector")
    assert not _suggested_run_configuration("LEM", lem)


def test_hdf5_nxdata_subset(tmp_path):
    try:
        import h5py
    except (ImportError, ValueError) as exc:
        pytest.skip(f"h5py is unavailable or binary-incompatible: {exc}")
    path = tmp_path / "run.nxs"
    with h5py.File(path, "w") as f:
        g = f.create_group("entry/data")
        g.attrs["NX_class"] = "NXdata"
        g.attrs["signal"] = "counts"
        time = g.create_dataset("time", data=np.arange(8))
        time.attrs["units"] = "ns"
        g.create_dataset("counts", data=np.ones((4, 8)))
    r = load_data(path)
    assert r.counts.shape == (4, 8)
    assert np.isclose(r.time_us[1], .001)


def test_psi_gps_bin_fixture_is_fit_ready():
    path = local_fixture("psi", "gps", "deltat_tdc_gps_4473.bin")
    raw = load_data(path)

    assert raw.counts.shape == (6, 24320)
    assert raw.metadata["facility"] == "PSI"
    assert raw.metadata["instrument"] == "GPS"
    assert raw.metadata["run_number"] == 4473
    assert raw.metadata["sample"] == "PrAlGe"
    assert raw.channel_width_us == pytest.approx(0.000390625)
    assert [detector.name for detector in raw.detectors] == [
        "Forw", "Back", "Up", "Down", "Righ", "Left"]
    assert [detector.t0_bin for detector in raw.detectors] == [
        401, 400, 399, 400, 358, 400]

    session = AnalysisSession(
        Project(runs=[RunConfig(source=str(path))]), loader=load_data)
    session.attach_data_source(path)
    outcome = session.ensure_data_loaded()

    assert not outcome.processing_error
    assert session.current_run.tokens("forward") == ["2"]
    assert session.current_run.tokens("backward") == ["1"]
    assert session.current_run.tokens("packing") == ["20"]
    assert session.data is not None
    assert session.data.kind == "asymmetry"


def test_psi_gps_musrroot_fixture():
    pytest.importorskip("uproot")
    path = local_fixture("psi", "gps", "deltatbc_tdc_gps_2025_3092.root")
    run = load_data(path)
    assert [loader.name for loader in LOADERS][:3] == [
        "MusrRoot", "PSI-BIN", "NeXus NXdata"]
    assert run.counts.shape == (15, 102401)
    assert run.metadata["facility"] == "PSI"
    assert run.metadata["run_number"] == 3092
    assert run.metadata["sample"] == "KCoAsO4-R3"
    assert run.channel_width_us == pytest.approx(0.00009765625)
    assert [(detector.number, detector.name) for detector in run.detectors[:2]] == [
        (1, "Forw"), (2, "Back")]
    assert [detector.t0_bin for detector in run.detectors[:2]] == [1610.0, 1602.0]

    config = RunConfig(fittype=2, options={
        "forward": ["1"], "backward": ["2"],
        "background": ["0", "1400", "0", "1400"],
        "data": ["1621", "50000", "1613", "49992"], "packing": ["16"],
    })
    spectrum = make_asymmetry(run, config)
    assert len(spectrum.time_us) > 1000
    assert np.all(np.isfinite(spectrum.asymmetry))
    assert np.all(spectrum.error > 0)


@pytest.mark.parametrize(("relative", "shape", "instrument", "run_number"), [
    ("flame/flame26_his_00019.root", (8, 102401), "flame", 19),
    ("gpd/deltatbc_tdc_gpd_2026_0001.root", (16, 102401),
     "LMU_BULKMUSR_GPD", 1),
    ("hal/deltat_tdc_hifi_2026_0017.root", (9, 409601),
     "LMU_BULKMUSR_HAL9500", 17),
    ("lem/lem26_his_0377.root", (32, 66601), "LEM", 377),
])
def test_other_psi_musrroot_instrument_fixtures(
        relative, shape, instrument, run_number):
    pytest.importorskip("uproot")
    run = load_data(local_fixture("psi", relative))

    assert run.counts.shape == shape
    assert run.metadata["facility"] == "PSI"
    assert run.metadata["instrument"] == instrument
    assert run.metadata["run_number"] == run_number
    assert len({detector.number for detector in run.detectors}) == shape[0]

    if instrument == "flame":
        assert [detector.t0_bin for detector in run.detectors[:2]] == [2001.0, 2000.0]
        assert run.detectors[0].metadata["Time Zero Source"] == "histogram maximum"
    if instrument == "LEM":
        assert [detector.number for detector in run.detectors[16:24]] == list(range(41, 49))


@pytest.mark.parametrize(("relative", "fittype", "forward", "backward", "kind"), [
    ("flame/flame26_his_00019.root", 2, ["2"], ["1"], "asymmetry"),
    ("gpd/deltatbc_tdc_gpd_2026_0001.root", 2, ["5"], ["1"], "asymmetry"),
    ("gps/deltatbc_tdc_gps_2025_3092.root", 2, ["2"], ["1"], "asymmetry"),
    ("hal/deltat_tdc_hifi_2026_0017.root", 0, ["2"], [], "histogram"),
    ("lem/lem26_his_0377.root", 2, ["1", "5"], ["3", "7"], "asymmetry"),
])
def test_psi_musrroot_default_configuration_is_fit_ready(
        relative, fittype, forward, backward, kind):
    pytest.importorskip("uproot")
    path = local_fixture("psi", relative)
    session = AnalysisSession(
        Project(runs=[RunConfig(source=str(path))]), loader=load_data)
    session.attach_data_source(path)

    outcome = session.ensure_data_loaded()
    run = session.current_run

    assert not outcome.processing_error
    assert run.fittype == fittype
    assert run.tokens("forward") == forward
    assert run.tokens("backward") == backward
    assert session.data is not None
    assert session.data.kind == kind


@pytest.mark.parametrize(("relative", "shape", "instrument", "run_number"), [
    ("isis/emu/EMU00005989_v2.nxs", (64, 2000), "EMU", 5989),
    ("jparc/md1/016752.nxs", (640, 8000), "MD1", 16752),
    ("jparc/ms1/154519.nxs", (640, 8000), "MS1", 154519),
])
def test_modern_hdf5_nexus_facility_fixtures(
        relative, shape, instrument, run_number):
    pytest.importorskip("h5py")
    run = load_data(local_fixture(relative))

    assert run.counts.shape == shape
    assert run.metadata["instrument"] == instrument
    assert run.metadata["run_number"] == run_number
    assert run.metadata["format"] == "NEXUS"
    assert run.channel_width_us > 0
    if instrument == "MD1":
        assert all(detector.t0_bin is None for detector in run.detectors)
    else:
        assert all(detector.t0_bin is not None for detector in run.detectors)


def test_isis_emu_and_jparc_ms1_default_configurations_are_fit_ready():
    pytest.importorskip("h5py")
    fixtures = [
        ("isis/emu/EMU00005989_v2.nxs", ["1-16"], ["17-32"]),
        ("jparc/ms1/154519.nxs", ["1-320"], ["321-640"]),
    ]
    for relative, forward, backward in fixtures:
        path = local_fixture(relative)
        session = AnalysisSession(
            Project(runs=[RunConfig(source=str(path))]), loader=load_data)
        session.attach_data_source(path)

        outcome = session.ensure_data_loaded()

        assert not outcome.processing_error
        assert session.current_run.tokens("forward") == forward
        assert session.current_run.tokens("backward") == backward
        assert session.data is not None
        assert session.data.kind == "asymmetry"


def test_jparc_bad_timing_keeps_groups_but_requires_manual_timing():
    pytest.importorskip("h5py")
    path = local_fixture("jparc", "md1", "016752.nxs")
    raw = load_data(path)

    suggestion = raw.metadata["suggested_run_configuration"]
    assert suggestion["manual_timing_required"]
    assert suggestion["forward"] == list(range(1, 321))
    assert suggestion["backward"] == list(range(321, 641))
    assert raw.detectors[0].name == "fwd 1"
    assert raw.detectors[-1].name == "bwd 320"
    assert raw.detectors[0].t0_bin is None
    assert raw.detectors[0].first_good_bin is None
    assert raw.detectors[0].metadata["reported_t0_bin"] == 935
    assert raw.detectors[0].metadata["reported_first_good_bin"] == 945

    session = AnalysisSession(
        Project(runs=[RunConfig(source=str(path))]), loader=load_data)
    session.attach_data_source(path)
    outcome = session.ensure_data_loaded()
    run = session.current_run

    assert "No t0 supplied" in outcome.processing_error
    assert run.tokens("forward") == ["1-320"]
    assert run.tokens("backward") == ["321-640"]
    assert not run.tokens("t0")
    assert not run.tokens("background")
    assert not run.tokens("data")

    run.options.update({
        "t0": ["1452"],
        "background": ["1000", "1200", "1000", "1200"],
        "data": ["1462", "2450", "1462", "2450"],
        "packing": ["20"],
    })
    session.process_raw_data()
    assert session.data is not None
    assert session.data.kind == "asymmetry"


def test_nexus_suggests_unequal_forward_and_backward_groups(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "unequal.nxs"
    with h5py.File(path, "w") as nexus:
        entry = nexus.create_group("entry")
        entry.attrs["NX_class"] = "NXentry"
        detector = entry.create_group("instrument/detector_1")
        detector["time_zero_bin"] = [2, 3, 4]
        detector["first_good_bin"] = [5, 6, 7]
        detector["last_good_bin"] = [14, 15, 16]
        detector["grouping"] = [1, 2, 2]
        detector["grouping"].attrs["name_groups"] = "fwd;bwd"
        data = entry.create_group("detector_1")
        data.attrs["NX_class"] = "NXdata"
        data["counts"] = [[10, 10, 10, 100, 100] + [100] * 15] * 3
        data["raw_time"] = np.arange(20) * 0.1
        data["raw_time"].attrs["units"] = "us"

    session = AnalysisSession()
    session.attach_data_source(path)
    assert not session.ensure_data_loaded().processing_error
    run = session.current_run
    assert run.tokens("forward") == ["1"]
    assert run.tokens("backward") == ["2-3"]
    assert run.tokens("t0") == ["2.0", "3.0", "4.0"]
    assert session.data.metadata["backward"] == [2, 3]


def test_legacy_hdf4_nexus_has_an_explicit_error_without_pyhdf(tmp_path, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "pyhdf.V", None)
    path = tmp_path / "legacy.nxs"
    path.write_bytes(b"\x0e\x03\x13\x01")
    with pytest.raises(UnsupportedFormatError, match=r'pip install "pysrfit\[legacy-nexus\]"'):
        load_data(path)


@pytest.mark.parametrize("suffix", [".mud", ".msr"])
def test_triumf_mud_has_an_explicit_error_without_mud_py(tmp_path, monkeypatch, suffix):
    import sys

    monkeypatch.setitem(sys.modules, "mudpy", None)
    path = tmp_path / f"triumf{suffix}"
    path.write_bytes(bytes.fromhex("00 00 00 00 03 00 01 01 00 00 01 02"))
    with pytest.raises(UnsupportedFormatError, match=r'pip install "pysrfit\[triumf\]"'):
        load_data(path)


@pytest.mark.parametrize(("relative", "shape", "instrument", "run_number"), [
    ("triumf/m15/006311.msr", (4, 25600), "M15", 6311),
    ("triumf/m20/025559.msr", (4, 26112), "M20D", 25559),
])
def test_triumf_mud_fixtures(relative, shape, instrument, run_number):
    try:
        import mudpy  # noqa: F401
    except (ImportError, OSError) as exc:
        pytest.skip(f"mud-py is unavailable or architecture-incompatible: {exc}")
    path = local_fixture(relative)
    run = load_data(path)

    assert run.counts.shape == shape
    assert run.metadata["facility"] == "TRIUMF"
    assert run.metadata["instrument"] == instrument
    assert run.metadata["run_number"] == run_number
    assert run.metadata["format"] == "MUD"
    assert [(detector.number, detector.name) for detector in run.detectors[:2]] == [
        (1, "Back"), (2, "Forw")]

    session = AnalysisSession(
        Project(runs=[RunConfig(source=str(path))]), loader=load_data)
    session.attach_data_source(path)
    outcome = session.ensure_data_loaded()
    assert not outcome.processing_error
    assert session.current_run.tokens("forward") == ["2"]
    assert session.current_run.tokens("backward") == ["1"]
    assert session.data is not None
