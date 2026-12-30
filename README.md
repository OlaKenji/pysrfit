# pySRFit

A modern, interactive GUI application for analysing muon spin rotation, relaxation and resonance (μSR) data. pySRFit is inspired by musrfit and uses a similar parameter and THEORY style.

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![PyQt5](https://img.shields.io/badge/PyQt5-5.15+-green.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

## Features

### Core Capabilities
- **Multi-beamline support**: Load raw μSR data from PSI, ISIS, J-PARC and TRIUMF.
- **Fitting engine** uses MINUIT2 via `iminuit` χ² fits, with Poisson likelihood also available for single histograms.
- **musrfit compatibility** lets you open existing text `.msr` projects and reuse supported THEORY functions, parameters, detector groups and run settings in the familiar musrfit workflow.
- **Fourier transform**: Display data and fits in the time domain or as Fourier transforms.
- **Save dataset**: Save complete analyses as `.pysrfit` projects.
- **Generate a tabulated result table**: Collect fitted projects into CSV result tables.
- **Custom relaxation functions**: Add custom Python relaxation functions.

---

## Installation

```bash
python -m pip install pysrfit

# Launch the GUI
pysrfit
```

The standard install includes the GUI, fitting, PSI ROOT and PSI-BIN readers,
and modern HDF5 NeXus support for ISIS and J-PARC. You can add either reader later in the same Python environment. 

| Optional data format | Install command |
|---|---|
| TRIUMF MUD (`.mud` and binary `.msr`) | `python -m pip install "pysrfit[triumf]"` |
| Legacy HDF4 NeXus | `python -m pip install "pysrfit[legacy-nexus]"` |
| Both | `python -m pip install "pysrfit[triumf,legacy-nexus]"` |

## Usage

If you already use musrfit, the same analysis workflow applies in PySRFit.
Define the model in **Theory**, set values and bounds in **Parameters**, and
configure detector groups, time zero, fit ranges, and parameter maps in
**Runs / Data**. Use the musrfit documentation as a reference for these
conventions and for the syntax supported by PySRFit.
[musrfit user manual](https://lmu.pages.psi.ch/musrfit-docu/user-manual.html#description-of-the-msr-file-format) · [musrfit tutorials](https://musruser.psi.ch/Tutorial/Tutorial1.html)

### Basic Workflow

1. **Launch the application**:
   ```bash
   pysrfit
   ```

2. **Load data**:
   - Configure the selected run in **Runs / Data**.

3. **Model**:
   - Define the parameters and THEORY model.

4. **Fit and visualise**:
   - Apply the parameters, fit the data, and save the `.pysrfit` project.

### Supported Facilities

- **PSI:** MusrRoot `.root` files and legacy PSI-BIN `.bin` files, tested with GPS, GPD, FLAME, HAL and LEM.
- **ISIS:** NeXus `.nxs` files, including multi-period runs. Legacy HDF4 files require the `legacy-nexus` extra.
- **J-PARC:** NeXus `.nxs` files, tested with MS1 and MD1. Legacy PSI-BIN `.bin` files are also supported. 
- **TRIUMF:** binary MUD `.msr` and `.mud` files via the `triumf` extra, tested with M20 and M15.

When opening or adding a multi-period NeXus file, choose one period or
**All periods as separate runs** to configure, plot and fit them in the same
analysis. The `.pysrfit` project remembers each selection. **File → Change
data source** can select a different period for an existing run. 

For pulsed-source data, open **Runs / Data → Dead-time correction…** after
applying the detector and range settings to enable the correction for the selected
run. PySRFit uses the NeXus calibration and good-frame count when available in the data metadata.
If needed, import a calibration CSV with the header `detector,dead_time_us`
and one row per selected detector, and enter the run's good-frame count.
The project stores imported calibration values. A manual frame count applies
only to that data file.

Use **Runs / Data → Sum runs…** to combine repeated measurements into one
dataset. Select a primary run, then add compatible raw histogram files. Each
file uses its own time zero unless you enter an override. The detector counts
are aligned and summed before preparing the fit, using only overlapping bins.

Time zero accepts fractional raw-bin positions, such as `400.25`, in
**Runs / Data**. Use one value for all selected detectors or enter individual
values. Forward and backward groups can contain different numbers of detectors.
For individual values, alternate forward and backward (`F1 B1 F2 B2 …`).
Differences in fractional offsets are aligned by bin overlap, assuming
uniform counts within each raw bin. The fit includes correlations between
neighboring points from shared raw bins. Data and background limits use integer bins.

For PSI and TRIUMF asymmetry runs, **Runs / Data → Align to beam periods**
optionally shortens each estimated-background window to approximately whole
accelerator periods (19.75 ns at PSI and 43.37 ns at TRIUMF). PySRFit uses the
raw bin width and rounds to the nearest whole bin. A window shorter than one
period keeps its original limits. The effective limits appear below the
background field when the setting changes. Alignment is enabled by default for
new PSI and TRIUMF asymmetry runs with an estimated background, including runs
imported from musrfit projects. Saved projects retain each run's setting.

For forward/backward asymmetry, enter a fit parameter number in **Beta** to
use a detector amplitude ratio from a weak transverse-field calibration.
Beta is the backward-to-forward initial asymmetry ratio. To calibrate it,
fit the two detector histograms separately and transfer their amplitude
ratio to the asymmetry fit as a fixed parameter (step 0). A blank field
uses β = 1. PySRFit follows musrfit's convention
`A = (α F − B) / (α β F + B)`, where `F` and `B` are the background-subtracted
counts. The fitter transforms the theory to compare it with the uncorrected
asymmetry and keeps the counting weights fixed.
[Musrfit's detector calibration tutorial](https://musruser.psi.ch/Tutorial/Tutorial2.html)

## Theory

Consecutive THEORY lines multiply, while `+` starts an additive component:

```text
asymmetry 1
simplExpo 2
TFieldCos 3 4
+
asymmetry 5
```

Built-in functions include exponential, stretched-exponential and Gaussian relaxation, cosine and Bessel oscillations, Gaussian and Lorentzian Kubo–Toyabe models, and their longitudinal-field and dynamic forms. Additional models can be registered with Python in **Custom models**.

### Generalized two-state collision model

The two-state model from
[O. K. Forslund, Phys. Rev. B **112**, 024309 (2025)](https://doi.org/10.1103/wf5z-lj1c)
accepts any registered static function:

```text
twoState nu1 nu2 g | staticFunction1 ... | staticFunction2 ...
```

For example, symmetric switching between two Gaussian Kubo–Toyabe states is:

```text
asymmetry 1
twoState 2 2 3 | statGssKt 4 | statGssKt 5
```

The first two references are the switching rates. The third is the probability of starting in state 1 and should be constrained between 0 and 1.

---
## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---
## License

This project is licensed under the MIT License.

---
## Citation

If you use pySRFit in your research, please cite:

```bibtex

```

---
