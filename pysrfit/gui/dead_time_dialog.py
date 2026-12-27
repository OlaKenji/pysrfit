"""Per-run settings for pulsed-source dead-time correction."""
from pathlib import Path

from PyQt5.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QVBoxLayout,
)

from ..io.dead_time import read_dead_time_csv


class DeadTimeDialog(QDialog):
    def __init__(self, run, raw_data, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Dead-time correction")
        self.table = dict(run.dead_time_table_us)
        self.good_frames = run.dead_time_good_frames
        layout = QVBoxLayout(self)
        help_label = QLabel(
            "The calibration gives one dead time per detector. Good frames is one "
            "count for the whole run. Leave it blank to use the data file's value.")
        help_label.setWordWrap(True)
        layout.addWidget(help_label)

        self.enabled = QCheckBox("Apply dead-time correction to this run")
        self.enabled.setChecked(run.dead_time_enabled and raw_data is not None)
        self.enabled.setEnabled(raw_data is not None)
        layout.addWidget(self.enabled)

        file_frames = raw_data.metadata.get("good_frames") if raw_data is not None else None
        self.file_detectors = sum(
            "dead_time_us" in detector.metadata for detector in raw_data.detectors
        ) if raw_data is not None else 0
        self.frames_edit = QLineEdit(
            "" if self.good_frames is None else str(self.good_frames))
        self.frames_edit.setPlaceholderText(
            f"From data file ({file_frames:,})" if file_frames is not None else "Enter the run's good-frame count")
        self.frames_edit.setToolTip("Optional override of the run's good-frame count in the data file.")
        form = QFormLayout()
        form.addRow("Good frames (positive integer)", self.frames_edit)
        self.calibration_label = QLabel()
        form.addRow("Detector calibration (μs per detector)", self.calibration_label)
        layout.addLayout(form)

        calibration_buttons = QHBoxLayout()
        load_table = QPushButton("Import calibration CSV…")
        load_table.setToolTip(
            "CSV header: detector,dead_time_us. Include one row per selected detector.")
        load_table.clicked.connect(self._load_table)
        calibration_buttons.addWidget(load_table)
        use_file = QPushButton("Use data file calibration")
        use_file.clicked.connect(self._use_file_calibration)
        calibration_buttons.addWidget(use_file)
        layout.addLayout(calibration_buttons)
        self._refresh_calibration_label()

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _refresh_calibration_label(self):
        if self.table:
            text = f"Imported CSV ({len(self.table)} detectors)"
        elif self.file_detectors:
            text = f"Data file ({self.file_detectors} detectors)"
        else:
            text = "Unavailable in data file"
        self.calibration_label.setText(text)

    def _use_file_calibration(self):
        self.table.clear()
        self._refresh_calibration_label()

    def _load_table(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, "Import dead-time calibration", "", "CSV files (*.csv);;All files (*)")
        if not filename:
            return
        try:
            self.table = read_dead_time_csv(Path(filename))
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Invalid calibration", str(exc))
            return
        self._refresh_calibration_label()

    def accept(self):
        text = self.frames_edit.text().strip()
        try:
            frames = int(text) if text else None
            if frames is not None and frames <= 0:
                raise ValueError
        except ValueError:
            QMessageBox.warning(self, "Invalid good-frame count", "Enter a positive integer or leave it blank.")
            return
        self.good_frames = frames
        super().accept()
