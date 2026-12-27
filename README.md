# pySRFit

A modern, interactive GUI application for analysing muon spin rotation, relaxation and resonance (μSR) data. pySRFit is inspired by musrfit and uses a similar parameter and THEORY style.

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![PyQt5](https://img.shields.io/badge/PyQt5-5.15+-green.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

## Features

### Core Capabilities
- **Multi-beamline support**: Load raw μSR data from PSI, ISIS, J-PARC and TRIUMF.
- **Fitting**: Perform single-run, global and sequential fits using MINUIT.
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
and modern HDF5 NeXus support for ISIS and J-PARC.

| Optional data format | Install command |
|---|---|
| TRIUMF MUD (`.mud` and binary `.msr`) | `python -m pip install "pysrfit[triumf]"` |
| Legacy HDF4 NeXus | `python -m pip install "pysrfit[legacy-nexus]"` |
| Both | `python -m pip install "pysrfit[triumf,legacy-nexus]"` |

You can add either reader later in the same Python environment. Restart PySRFit
after installing an extra. The TRIUMF extra installs `mud-py`, which pip builds
from source. The legacy NeXus extra installs `pyhdf`, which may also need a local
build when a compatible wheel is unavailable.

## Usage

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

Choose **Chi-square (χ²)** or **Poisson maximum likelihood** in the analysis
toolbar. Chi-square is the default. For low counts, set **Fit data as** to
**Single histogram counts** and choose Poisson maximum likelihood. It includes
zero-count bins and reports the Poisson deviance. The fit requires integer
counts, whole-bin detector alignment, and dead-time correction off. Use the
histogram background parameter for the expected background. The project saves
the choice and uses it for single-run, global, and sequential fits.
PySRFit's histogram normalization and fitted background are in counts per
packed bin. To compare with musrfit's default counts-per-nanosecond values,
multiply those parameters by the packed-bin width in nanoseconds.
[Musrfit's single-histogram tutorial](https://musruser.psi.ch/Tutorial/Tutorial2.html)

To compare models, fit each candidate and save it as a separate `.pysrfit`
project. Open **Analysis → Compare fits** and select the projects. The table
shows the fit statistic, number of fitted points and free parameters, AIC,
ΔAIC, AICc, and BIC. Select a project file to plot its data, fitted curve,
and residuals for the selected run. The plot uses the saved fit bins and
fit convention. You can export the table as CSV. Each fit must use the same
observations and likelihood, including the same weights for χ² fits. Refit
and save older projects to record the data and fitted curve.

The criteria use χ² or Poisson deviance plus the corresponding complexity
penalty. The likelihood constant shared by the fits is omitted. AICc uses
the fitted point count and is unavailable when that count is at most one
greater than the number of free parameters.

### Supported Facilities

- **PSI:** MusrRoot `.root` files and legacy PSI-BIN `.bin` files, tested with GPS, GPD, FLAME, HAL and LEM.
- **ISIS:** NeXus `.nxs` files, including multi-period runs. Legacy HDF4 files require the `legacy-nexus` extra.
- **J-PARC:** NeXus `.nxs` files, tested with MS1 and MD1.
- **TRIUMF:** binary MUD `.msr` and `.mud` files via the `triumf` extra, tested with M20 and M15.

When opening or adding a multi-period NeXus file, choose one period or
**All periods as separate runs** to configure, plot and fit them in the same
analysis. The `.pysrfit` project remembers each selection. **File → Change
data source** can select a different period for an existing run. You can also
open an HDF5 export of a legacy run if the export preserves its periods.

For pulsed-source data, open **Runs / Data → Dead-time correction…** after
applying the detector and range settings. Enable the correction for the selected
run. PySRFit uses the NeXus calibration and good-frame count when available.
If needed, import a calibration CSV with the header `detector,dead_time_us`
and one row per selected detector, and enter the run's good-frame count.
The project stores imported calibration values. A manual frame count applies
only to that data file.

When importing a musrfit `.msr` file, `deadtime-cor file` in a `RUN` block
enables correction for that run, and the same directive in `GLOBAL` enables
it for all runs. The calibration and good-frame count come from each NeXus file.

Use **Runs / Data → Sum runs…** to combine repeated measurements into one
dataset. Select a primary run, then add compatible raw histogram files. Each
file uses its own time zero unless you enter an override. The detector counts
are aligned and summed before preparing the fit, using only overlapping bins.
PySRFit also imports musrfit `ADDRUN` and `addt0` entries.

Time zero accepts fractional raw-bin positions, such as `400.25`, in
**Runs / Data**. Use one value for all selected detectors or enter individual
values. Forward and backward groups can contain different numbers of detectors.
For individual values, alternate forward and backward (`F1 B1 F2 B2 …`), then
list the remaining detectors in the larger group. For example, enter
`F1 B1 B2` for one forward and two backward detectors.
Differences in fractional offsets are aligned by bin overlap, assuming
uniform counts within each raw bin. The fit includes correlations between
neighboring points from shared raw bins. Data and background limits use integer bins.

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

Imported musrfit THEORY blocks can use `internFld`, `internBsl`, `abragam`,
`skewedGss`, `spinGlass`, and the Noakes–Kalvius models `staticNKZF`,
`staticNKTF`, `dynamicNKZF` and `dynamicNKTF`. All nine accept musrfit's
parameter order, including an optional final time shift in μs.

### Numerical accuracy

The tolerances below are absolute differences in polarization for the stated
benchmark cases.

| Functions | Method | Regression checks |
|---|---|---|
| `statGssKTLF`, `statExpKTLF` | Composite 8-point Gauss–Legendre quadrature, with analytic zero-field limits | Agreement within `1e-8` with direct 16-point quadrature at sampled times up to 20 μs, including low nonzero fields and 10 and 45 kG |
| `dynGssKTLF`, `dynExpKTLF` | Causal strong-collision renewal equation, solved by FFT convolution on two grids with Richardson extrapolation | Agreement within `5e-7` with a finer direct time-domain recurrence for selected frequencies from 0 to 20 MHz, widths from 0.5 to 10 μs⁻¹, and hopping rates up to 30 μs⁻¹ over 10 μs |
| `twoState` | Coupled renewal equations with the same two-grid extrapolation | Agreement within `2e-6` with an exact two-state Markov solution for exponential states with switching rates of 12 and 30 μs⁻¹ over 10 μs |

`dynGssKTLF` uses the same renewal equation on both sides of the former
Keren switch at ν/Δ = 5. At zero field, with Δ = 0.5 μs⁻¹ and ν = 2.5 μs⁻¹,
the benchmark gives `P(10 μs) ≈ 0.15609406`. High-field
tests at 4.6, 5, 10 and 45 kG check slow hopping through 20 μs against a
first-order high-field expansion, with an absolute tolerance of `2e-9` at 20 μs.

The LF renewal grid resolves the field frequency, linewidth and hopping rate.
The fine grid is capped at 1,048,577 points. Very large parameter–time products
can exceed that budget. Accuracy for `twoState` also depends on resolving the
supplied static functions, especially custom functions with rapid oscillations
or sharp features. See [the numerical regression tests](tests/test_numerical_models.py)
for the reference calculations and exact test cases.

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
