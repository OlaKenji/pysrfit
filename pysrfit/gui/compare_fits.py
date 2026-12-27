"""Fit comparison table and plots for native projects."""
from __future__ import annotations

import csv
from pathlib import Path

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PyQt5.QtCore import QSignalBlocker, Qt
from PyQt5.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QFileDialog, QHBoxLayout, QHeaderView,
    QLabel, QMessageBox, QPushButton, QSplitter, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from ..comparison import ComparedFit
from ..models import FIT_CHI_SQUARE


class CompareFitsDialog(QDialog):
    def __init__(self, method: str, fits: list[ComparedFit], parent=None):
        super().__init__(parent)
        self.fits = fits
        self.setWindowTitle("Compare fits")
        self.resize(990, 650)
        layout = QVBoxLayout(self)
        gaussian = method == FIT_CHI_SQUARE
        statistic = "χ²" if gaussian else "Poisson deviance"
        self.headers = [
            "Project", "Points", "Free parameters", statistic, f"{statistic}/NDF",
            "AIC", "ΔAIC", "AICc", "BIC",
        ]
        best_aic = min(fit.aic for fit in fits)
        self.rows = [
            (fit.path.name, fit.points, fit.free_parameters, fit.statistic, fit.statistic / fit.ndf,
             fit.aic, fit.aic - best_aic, fit.aicc, fit.bic)
            for fit in fits
        ]
        note = QLabel(
            "Sorted by AIC. Information criteria omit a likelihood constant common to all fits.")
        note.setWordWrap(True)
        layout.addWidget(note)
        splitter = QSplitter(Qt.Vertical)
        layout.addWidget(splitter, 1)
        self.table = QTableWidget(len(fits), len(self.headers))
        self.table.setHorizontalHeaderLabels(self.headers)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        for row, (fit, values) in enumerate(zip(fits, self.rows)):
            for column, value in enumerate(values):
                text = "—" if value is None else f"{value:.8g}" if isinstance(value, float) else str(value)
                item = QTableWidgetItem(text)
                if column == 0:
                    item.setToolTip(str(fit.path))
                else:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(row, column, item)
        splitter.addWidget(self.table)

        plot = QWidget()
        plot_layout = QVBoxLayout(plot)
        selectors = QHBoxLayout()
        selectors.addWidget(QLabel("Project file"))
        self.project_combo = QComboBox()
        for index, fit in enumerate(fits):
            self.project_combo.addItem(fit.path.name)
            self.project_combo.setItemData(index, str(fit.path), Qt.ToolTipRole)
        selectors.addWidget(self.project_combo, 1)
        self.run_label = QLabel("Run")
        selectors.addWidget(self.run_label)
        self.run_combo = QComboBox()
        selectors.addWidget(self.run_combo, 1)
        plot_layout.addLayout(selectors)
        self.canvas = FigureCanvasQTAgg(Figure(constrained_layout=True))
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        plot_layout.addWidget(self.toolbar)
        plot_layout.addWidget(self.canvas, 1)
        self.fit_axes, self.residual_axes = self.canvas.figure.subplots(
            2, 1, sharex=True, gridspec_kw={"height_ratios": [2, 1]})
        self.residual_label = "Standardized residual" if gaussian else "Signed deviance residual"
        splitter.addWidget(plot)
        splitter.setStretchFactor(1, 2)
        self.project_combo.currentIndexChanged.connect(self._select_project)
        self.run_combo.currentIndexChanged.connect(self._plot_selected_run)
        self._select_project(0)

        buttons = QHBoxLayout()
        export = QPushButton("Export CSV…")
        export.clicked.connect(self._export_csv)
        buttons.addWidget(export)
        buttons.addStretch()
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        buttons.addWidget(close)
        layout.addLayout(buttons)

    def _select_project(self, index: int):
        traces = self.fits[index].traces
        previous_run = max(0, self.run_combo.currentIndex())
        with QSignalBlocker(self.run_combo):
            self.run_combo.clear()
            for number, trace in enumerate(traces, 1):
                name = Path(trace.label).name if trace.label else ""
                self.run_combo.addItem(f"{number} · {name}" if name else str(number))
            self.run_combo.setCurrentIndex(min(previous_run, len(traces) - 1))
        self.run_label.setVisible(len(traces) > 1)
        self.run_combo.setVisible(len(traces) > 1)
        self._plot_selected_run(self.run_combo.currentIndex())

    def _plot_selected_run(self, index: int):
        trace = self.fits[self.project_combo.currentIndex()].traces[index]
        self.fit_axes.clear()
        self.residual_axes.clear()
        if len(trace.observed) == len(trace.fitted) == len(trace.time_us):
            self.fit_axes.plot(
                trace.time_us, trace.observed, "o", markersize=4, color="tab:blue",
                markeredgecolor="black", markeredgewidth=0.5, label="Data")
            self.fit_axes.plot(trace.time_us, trace.fitted, color="tab:red", linewidth=1.5, label="Fit")
            self.fit_axes.set_ylabel("Counts" if trace.data_kind == "histogram" else "Asymmetry")
            self.fit_axes.legend(fontsize="small")
        else:
            self.fit_axes.text(
                0.5, 0.5, "Refit and save this project to show its data and fitted curve.",
                ha="center", va="center", transform=self.fit_axes.transAxes)
        self.fit_axes.tick_params(labelbottom=False)
        self.residual_axes.axhline(0, color="grey", linewidth=0.8)
        self.residual_axes.plot(trace.time_us, trace.residuals, ".", color="tab:blue", markersize=4)
        self.residual_axes.set(xlabel="Time (μs)", ylabel=self.residual_label)
        self.toolbar.update()
        self.canvas.draw_idle()

    def _export_csv(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export fit comparison",
            str(self.fits[0].path.parent / "fit_comparison.csv"), "CSV (*.csv)")
        if path:
            try:
                with Path(path).with_suffix(".csv").open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(self.headers)
                    writer.writerows(self.rows)
            except OSError as exc:
                QMessageBox.warning(self, "Cannot export comparison", str(exc))
