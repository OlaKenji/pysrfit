"""Edit the raw-data files included in one run sum."""
from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QAbstractItemView, QDialog, QDialogButtonBox, QFileDialog, QHeaderView,
    QHBoxLayout, QLabel, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from ..models import AddedRun


class SumRunsDialog(QDialog):
    def __init__(self, source: Path, added_runs: list[AddedRun], parent=None):
        super().__init__(parent)
        self.source = source
        self.setWindowTitle("Sum runs")
        self.resize(690, 350)
        layout = QVBoxLayout(self)
        info = QLabel(
            f"Primary run: {source.name}\n"
            "Added files use the primary run’s detectors, ranges and packing. "
            "Leave t0 blank to use each file’s metadata, or enter one bin for "
            "all detectors or individual values in the same order as the primary run.")
        info.setWordWrap(True)
        info.setTextFormat(Qt.PlainText)
        layout.addWidget(info)

        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Data file", "t0 override (raw bins)"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        layout.addWidget(self.table)
        for added in added_runs:
            self._append(added)

        row = QHBoxLayout()
        add_button = QPushButton("Add files…")
        add_button.clicked.connect(self._browse)
        row.addWidget(add_button)
        remove_button = QPushButton("Remove selected")
        remove_button.clicked.connect(self._remove_selected)
        row.addWidget(remove_button)
        row.addStretch()
        layout.addLayout(row)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _append(self, added: AddedRun):
        row = self.table.rowCount()
        self.table.insertRow(row)
        path = QTableWidgetItem(added.source)
        path.setFlags(path.flags() & ~Qt.ItemIsEditable)
        path.setToolTip(added.source)
        self.table.setItem(row, 0, path)
        self.table.setItem(row, 1, QTableWidgetItem(" ".join(added.t0)))

    def _browse(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add raw histograms to the run sum", str(self.source.parent),
            "Raw data (*.bin *.root *.nxs *.nexus *.h5 *.hdf5 *.mud *.msr);;All files (*)",
        )
        current = {added.source for added in self.added_runs()}
        for path in paths:
            if path not in current:
                self._append(AddedRun(path))
                current.add(path)

    def _remove_selected(self):
        for index in sorted(self.table.selectionModel().selectedRows(),
                            key=lambda item: item.row(), reverse=True):
            self.table.removeRow(index.row())

    def added_runs(self) -> list[AddedRun]:
        return [
            AddedRun(self.table.item(row, 0).text(),
                     self.table.item(row, 1).text().replace(",", " ").split())
            for row in range(self.table.rowCount())
        ]
