import csv
from math import log

import numpy as np
import pytest

from pysrfit.comparison import compare_fits
from pysrfit.core.fit import fit_global
from pysrfit.io.base import CountSpectrum, Spectrum
from pysrfit.models import FIT_CHI_SQUARE, FIT_POISSON, Parameter, Project, RunConfig


@pytest.fixture
def candidates(tmp_path):
    pytest.importorskip("iminuit")
    time = np.linspace(0, 5, 51)
    observed = 0.21 * np.exp(-0.4 * time) + 0.002 * np.sin(20 * time)

    def save(name, theory, *, sigma=0.01, shift=0.0, bounds=(None, None), runs=1):
        run_configs = [RunConfig(label=f"run_{number}.nxs") for number in range(1, runs + 1)]
        project = Project(
            theory=theory, runs=run_configs,
            parameters=[Parameter(1, "A", 0.2, 0.01),
                        Parameter(2, "Lambda", 0.3, 0.01, *bounds)],
        )
        datasets = [
            (run, Spectrum(time + shift, observed + index * 0.001, np.full_like(time, sigma)))
            for index, run in enumerate(run_configs)
        ]
        project.last_fit = fit_global(project, datasets).to_record()
        assert project.last_fit.valid
        path = tmp_path / f"{name}.pysrfit"
        project.save(path)
        return path

    return save


def test_comparison_ranks_models_and_counts_fitted_parameters(candidates):
    constant = candidates("Constant", "asymmetry 1")
    decay = candidates("Decay", "asymmetry 1\nsimplExpo 2")
    fixed = candidates("Fixed", "asymmetry 1\nsimplExpo 2", bounds=(0.4, 0.4))
    method, fits = compare_fits([constant, decay, fixed])
    assert method == FIT_CHI_SQUARE
    by_path = {fit.path: fit for fit in fits}
    assert fits[-1].path == constant
    assert [by_path[path].free_parameters for path in (constant, decay, fixed)] == [1, 2, 1]
    fitted = by_path[decay]
    assert fitted.points == 51 and fitted.ndf == 49
    assert fitted.aic == pytest.approx(fitted.statistic + 4)
    assert fitted.aicc == pytest.approx(fitted.aic + 12 / 48)
    assert fitted.bic == pytest.approx(fitted.statistic + 2 * log(51))
    assert np.sum(np.square(fitted.traces[0].residuals)) == pytest.approx(fitted.statistic)
    trace = fitted.traces[0]
    np.testing.assert_allclose(trace.residuals, (np.array(trace.observed) - trace.fitted) / 0.01)


@pytest.mark.parametrize("difference", [{"sigma": .02}, {"shift": .01}])
def test_comparison_rejects_different_observations_and_weights(candidates, difference):
    reference = candidates("Reference", "asymmetry 1")
    different = candidates("Different", "asymmetry 1", **difference)
    with pytest.raises(ValueError, match="observations or weights differ"):
        compare_fits([reference, different])


def test_comparison_rejects_missing_traces_and_different_methods(candidates, tmp_path):
    reference = candidates("Reference", "asymmetry 1")
    old = Project.load(reference)
    old.last_fit.traces.clear()
    legacy = tmp_path / "Old.pysrfit"
    old.save(legacy)
    with pytest.raises(ValueError, match="Fit and save it again"):
        compare_fits([reference, legacy])

    run = RunConfig(fittype=0, options={"norm": ["2"]})
    project = Project(
        theory="asymmetry 1", fit_method=FIT_POISSON, runs=[run],
        parameters=[Parameter(1, "A", 0, 0), Parameter(2, "N0", 2, 0, 0)],
    )
    data = CountSpectrum([0, 1, 2], [0, 1, 3], [1, 1, 2])
    paths = []
    for norm in (2, 3):
        project.parameters[1].value = norm
        project.last_fit = fit_global(project, [(run, data)]).to_record()
        path = tmp_path / f"Poisson{norm}.pysrfit"
        project.save(path)
        paths.append(path)
    method, fits = compare_fits(paths)
    assert method == FIT_POISSON
    assert fits[0].aic == fits[0].statistic
    for fit in fits:
        fitted_norm = Project.load(fit.path).last_fit.values[2]
        assert fit.traces[0].residuals[0] == pytest.approx(-np.sqrt(2 * fitted_norm))
        assert fit.traces[0].fitted[0] == fitted_norm
        assert fit.traces[0].observed == [0, 1, 3]
        assert fit.traces[0].data_kind == "histogram"
        assert np.sum(np.square(fit.traces[0].residuals)) == pytest.approx(fit.statistic)
    with pytest.raises(ValueError, match="Fit method differs"):
        compare_fits([reference, paths[0]])


def test_compare_dialog_shows_and_exports_saved_fits(candidates, tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PyQt5.QtWidgets")
    from pysrfit.gui.compare_fits import CompareFitsDialog
    from pysrfit.gui.main_window import MainWindow

    app = qt.QApplication.instance() or qt.QApplication([])
    files = [candidates("Constant", "asymmetry 1", runs=2),
             candidates("Decay", "asymmetry 1\nsimplExpo 2", runs=2)]
    output = tmp_path / "scores.csv"
    monkeypatch.setattr(qt.QFileDialog, "getOpenFileNames", lambda *_: ([str(path) for path in files], ""))
    monkeypatch.setattr(qt.QFileDialog, "getSaveFileName", lambda *_: (str(output), ""))

    def show(dialog):
        assert dialog.table.rowCount() == 2
        assert dialog.table.item(0, 0).text() == "Decay.pysrfit"
        assert [dialog.project_combo.itemText(i) for i in range(2)] == [
            "Decay.pysrfit", "Constant.pysrfit"]
        assert dialog.run_combo.count() == 2
        assert dialog.fit_axes.get_shared_x_axes().joined(dialog.fit_axes, dialog.residual_axes)
        assert [line.get_label() for line in dialog.fit_axes.lines] == ["Data", "Fit"]
        decay = dialog.fit_axes.lines[1].get_ydata().copy()
        dialog.project_combo.setCurrentIndex(1)
        assert not np.allclose(dialog.fit_axes.lines[1].get_ydata(), decay)
        assert np.allclose(np.diff(dialog.fit_axes.lines[1].get_ydata()), 0)
        first_observed = dialog.fit_axes.lines[0].get_ydata().copy()
        first_residuals = dialog.residual_axes.lines[-1].get_ydata().copy()
        dialog.run_combo.setCurrentIndex(1)
        assert not np.allclose(dialog.fit_axes.lines[0].get_ydata(), first_observed)
        assert not np.allclose(dialog.residual_axes.lines[-1].get_ydata(), first_residuals)
        trace = dialog.fits[1].traces[1]
        np.testing.assert_array_equal(dialog.residual_axes.lines[-1].get_ydata(), trace.residuals)
        dialog._export_csv()

    monkeypatch.setattr(CompareFitsDialog, "exec_", show)
    window = MainWindow()
    try:
        window.compare_fits_dialog()
        with output.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert rows[0]["ΔAIC"] == "0.0"
        assert float(rows[1]["ΔAIC"]) > 0
    finally:
        window.close()
        app.processEvents()
