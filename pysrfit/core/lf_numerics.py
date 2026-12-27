"""Quadrature and causal renewal solvers for muon polarization."""

import numpy as np


_GAUSS_NODES, _GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(8)
_MAX_GRID_POINTS = 1_048_577


def _grid_intervals(maximum, resolution):
    estimate = maximum * resolution
    if not np.isfinite(estimate) or estimate > _MAX_GRID_POINTS - 1:
        raise ValueError("Muon polarization exceeds the numerical grid budget. "
                         "Shorten the time range or restrict the fit parameters.")
    return max(1, int(np.ceil(estimate)))


def integrate_static_lf(times, omega, width, envelope_limit, derivative):
    """Integrate a smooth function from zero with composite Gauss–Legendre."""
    clipped = np.minimum(times, envelope_limit / width)
    maximum = float(clipped.max())
    if maximum == 0:
        return np.zeros_like(times)
    intervals = _grid_intervals(maximum, max(omega / np.pi, width))
    edges = np.linspace(0.0, maximum, intervals + 1)

    def integral(start, stop):
        half = 0.5 * (stop - start)
        middle = start + half
        total = np.zeros_like(half)
        for node, weight in zip(_GAUSS_NODES, _GAUSS_WEIGHTS):
            total += weight * derivative(middle + node * half)
        return half * total

    cumulative = np.concatenate(([0.0], np.cumsum(integral(edges[:-1], edges[1:]))))
    left = np.searchsorted(edges, clipped, side="right") - 1
    return cumulative[left] + integral(edges[left], clipped)


def _convolve(left, right, count):
    """First count terms of a linear convolution, without circular wrap."""
    fft_size = 1 << (len(left) + len(right) - 2).bit_length()
    return np.fft.irfft(np.fft.rfft(left, fft_size) * np.fft.rfft(right, fft_size),
                        fft_size)[:count]


def _inverse_series(coefficients):
    """Invert a causal convolution by doubling the number of known terms."""
    inverse = np.array([1.0 / coefficients[0]])
    while len(inverse) < len(coefficients):
        size = min(2 * len(inverse), len(coefficients))
        product = _convolve(coefficients[:size], inverse, size)
        # Already solved coefficients are exact zeros in the residual.
        extension = -_convolve(inverse, product[len(inverse):], size - len(inverse))
        inverse = np.concatenate((inverse, extension))
    return inverse


def _renewal_grid(grid, hopping, static):
    step = grid[1]
    kernel = static * np.exp(-hopping * grid)
    # Exponentially fitted trapezoidal weight. The discrete renewal equation
    # then preserves P(t)=1 exactly when the static polarization is constant.
    weight = 2.0 * np.tanh(0.5 * step * hopping)
    operator = -weight * kernel
    operator[0] += 1.0 + 0.5 * weight
    rhs = (1.0 - 0.5 * weight) * kernel
    solution = _convolve(_inverse_series(operator), rhs, len(grid))
    solution[0] = 1.0
    return solution


def _coupled_grid(grid, rate1, rate2, weight, static1, static2):
    free1 = static1 * np.exp(-rate1 * grid)
    free2 = static2 * np.exp(-rate2 * grid)
    factor1 = 2 * np.tanh(0.5 * rate1 * grid[1])
    factor2 = 2 * np.tanh(0.5 * rate2 * grid[1])
    kernel1 = factor1 * free1
    kernel2 = factor2 * free2
    kernel1[0] *= 0.5
    kernel2[0] *= 0.5
    rhs1 = free1 * (1 - 0.5 * factor1 * static2[0])
    rhs2 = free2 * (1 - 0.5 * factor2 * static1[0])
    size = len(grid)
    operator = -_convolve(kernel1, kernel2, size)
    operator[0] += 1
    rhs = (
        weight * (rhs1 + _convolve(kernel1, rhs2, size))
        + (1 - weight) * (rhs2 + _convolve(kernel2, rhs1, size))
    )
    return _convolve(_inverse_series(operator), rhs, size)


def _interpolate_uniform(times, grid, values):
    """Local cubic interpolation including the first and last grid cells."""
    if len(grid) < 4:
        return np.interp(times, grid, values)
    coordinate = times / grid[1]
    start = np.clip(np.floor(coordinate).astype(int) - 1, 0, len(grid) - 4)
    x = coordinate - start
    return (
        -(x - 1) * (x - 2) * (x - 3) * values[start] / 6
        + x * (x - 2) * (x - 3) * values[start + 1] / 2
        - x * (x - 1) * (x - 3) * values[start + 2] / 2
        + x * (x - 1) * (x - 2) * values[start + 3] / 6
    )


def _renewal_grids(times, resolution):
    maximum = float(times.max())
    intervals = _grid_intervals(maximum, resolution)
    if 2 * intervals + 1 > _MAX_GRID_POINTS:
        raise ValueError("Muon polarization exceeds the numerical grid budget. "
                         "Shorten the time range or restrict the fit parameters.")
    return np.linspace(0.0, maximum, 2 * intervals + 1)


def _extrapolate(times, fine_grid, fine, coarse):
    result = (4 * _interpolate_uniform(times, fine_grid, fine)
              - _interpolate_uniform(times, fine_grid[::2], coarse)) / 3
    if not np.all(np.isfinite(result)):
        raise ValueError("Muon polarization integration became unstable")
    return result


def solve_lf_renewal(times, omega, width, hopping, static):
    """Solve the strong-collision renewal equation on two nested grids."""
    if hopping == 0 or times.max() == 0:
        return static(times)
    fine_grid = _renewal_grids(times, max(50.0, 4.0 * omega, 16.0 * width, 16.0 * hopping))
    kernel = static(fine_grid)
    fine = _renewal_grid(fine_grid, hopping, kernel)
    coarse = _renewal_grid(fine_grid[::2], hopping, kernel[::2])
    return _extrapolate(times, fine_grid, fine, coarse)


def solve_coupled_renewal(times, rate1, rate2, weight, static1, static2):
    """Solve the two-state renewal equations on two nested grids."""
    spacings = np.diff(np.unique(times))
    spacings = spacings[spacings > 1e-12]
    measured_resolution = 2 / float(np.median(spacings)) if len(spacings) else 0
    fine_grid = _renewal_grids(times, max(200.0, 16 * rate1, 16 * rate2, measured_resolution))
    first = np.asarray(static1(fine_grid), dtype=float)
    second = np.asarray(static2(fine_grid), dtype=float)
    if first.shape != fine_grid.shape or second.shape != fine_grid.shape:
        raise ValueError("Two-state static functions must preserve the time shape")
    if not np.all(np.isfinite(first)) or not np.all(np.isfinite(second)):
        raise ValueError("Two-state static function produced nonfinite values")
    fine = _coupled_grid(fine_grid, rate1, rate2, weight, first, second)
    coarse = _coupled_grid(fine_grid[::2], rate1, rate2, weight, first[::2], second[::2])
    return _extrapolate(times, fine_grid, fine, coarse)
