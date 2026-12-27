"""Numerical benchmarks against independent quadrature and direct recurrences."""

import numpy as np
import pytest

from pysrfit.core.functions import (
    dynamic_gaussian_kt_lf, dynamic_lorentzian_kt_lf, gaussian_kt,
    gaussian_kt_lf, lorentzian_kt, lorentzian_kt_lf, two_state_collision,
)


_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(16)


def _static_reference(times, frequency, width, gaussian):
    if frequency == 0:
        return (gaussian_kt if gaussian else lorentzian_kt)(times, width)
    omega = 2 * np.pi * frequency
    ratio = width / omega
    result = []
    for time in times:
        x = omega * time
        z = width * time
        # Integrate the conventional sine or spherical-j0 expression
        # directly for each sampled time on independent quadrature panels.
        n = max(1, int(np.ceil(time * max(frequency, width))))
        edges = np.linspace(0, time, n + 1)
        half = np.diff(edges)[:, None] / 2
        points = edges[:-1, None] + half * (1 + _NODES)
        if gaussian:
            integral = np.sum(half * _WEIGHTS * np.exp(-0.5 * (width * points)**2)
                              * np.sin(omega * points))
            result.append(1 - 2 * ratio**2 * (1 - np.exp(-0.5 * z**2) * np.cos(x))
                          + 2 * width * ratio**3 * integral)
        else:
            j1 = (np.sin(x) - x * np.cos(x)) / x**2 if x else 0
            integral = np.sum(half * _WEIGHTS * np.exp(-width * points)
                              * np.sinc(omega * points / np.pi))
            result.append(1 - ratio * j1 * np.exp(-z)
                          - ratio**2 * (np.sinc(x / np.pi) * np.exp(-z) - 1)
                          - width * (1 + ratio**2) * integral)
    return np.array(result)


@pytest.mark.parametrize("gaussian,model", [(True, gaussian_kt_lf), (False, lorentzian_kt_lf)])
@pytest.mark.parametrize("frequency,width", [(.01, .5), (.08, .5), (.6, 3), (135.538817, .5), (609.9246765, .5)])
def test_static_lf_against_direct_quadrature(gaussian, model, frequency, width):
    times = np.array([0, .001, .037, .773, 3.141, 9.323, 20.0])
    expected = _static_reference(times, frequency, width, gaussian)
    np.testing.assert_allclose(model(times, frequency, width), expected, atol=1e-8, rtol=0)


def _direct_renewal(grid, static_values, hopping):
    step = grid[1]
    kernel = static_values * np.exp(-hopping * grid)
    half_weight = step * hopping / 2
    result = np.ones_like(grid)
    for i in range(1, len(grid)):
        interior = np.dot(kernel[1:i], result[i-1:0:-1])
        result[i] = ((1 + half_weight) * kernel[i] + 2 * half_weight * interior) / (1 - half_weight)
    return result


@pytest.mark.parametrize("model,static,frequency,width,rate", [
    (dynamic_gaussian_kt_lf, gaussian_kt_lf, 0, .5, 2.5),
    (dynamic_gaussian_kt_lf, gaussian_kt_lf, .1, .5, 2.5),
    (dynamic_gaussian_kt_lf, gaussian_kt_lf, 5, 10, 10),
    (dynamic_gaussian_kt_lf, gaussian_kt_lf, 0, .5, 30),
    (dynamic_lorentzian_kt_lf, lorentzian_kt_lf, 0, .5, 2.5),
    (dynamic_lorentzian_kt_lf, lorentzian_kt_lf, .7, .5, 2.5),
    (dynamic_lorentzian_kt_lf, lorentzian_kt_lf, 20, 10, 30),
])
def test_dynamic_lf_against_direct_time_domain_recurrence(model, static, frequency, width, rate):
    grid = np.linspace(0, 10, 32_001)
    kernel = static(grid, frequency, width)
    fine = _direct_renewal(grid, kernel, rate)[::800]
    middle = _direct_renewal(grid[::2], kernel[::2], rate)[::400]
    coarse = _direct_renewal(grid[::4], kernel[::4], rate)[::200]
    # Unnormalized trapezoidal weights accrue a rate-dependent error over
    # time. Use three levels to remove both second- and fourth-order terms.
    reference = (64 * fine - 20 * middle + coarse) / 45
    np.testing.assert_allclose(model(grid[::800], frequency, width, rate), reference, atol=5e-7, rtol=0)


def test_dynamic_gaussian_is_continuous_across_former_keren_switch():
    time = [10.0]
    left = dynamic_gaussian_kt_lf(time, 0, .5, 2.5 - 1e-6)[0]
    right = dynamic_gaussian_kt_lf(time, 0, .5, 2.5 + 1e-6)[0]
    assert right == pytest.approx(left, abs=3e-7)
    assert left == pytest.approx(.15609406, abs=2e-7)


@pytest.mark.parametrize("model", [dynamic_gaussian_kt_lf, dynamic_lorentzian_kt_lf])
def test_dynamic_lf_at_irregular_requested_times(model):
    times = np.array([0, .0037, .0793, .9137, 7.3913, 10])
    model_values = model(times, .1, .5, 2.5)
    individually = np.array([model([t], .1, .5, 2.5)[0] for t in times])
    np.testing.assert_allclose(model_values, individually, atol=5e-7, rtol=0)


@pytest.mark.parametrize("field", [4600, 5000, 10000, 45000])
def test_dynamic_gaussian_at_routine_and_high_lf(field):
    frequency = .0135538817 * field
    times = np.array([0, .001, .037, 1, 10, 20])
    p = dynamic_gaussian_kt_lf(times, frequency, .5, .1)
    assert p[0] == 1
    assert np.all((.9999 < p) & (p <= 1 + 1e-12))
    # First-order high-field expansion of the renewal equation, in the
    # small static relaxation L = 1 - G (error is O(L^2)).
    grid = np.linspace(0, 20, 200_001)
    relaxation = 1 - gaussian_kt_lf(grid, frequency, .5)
    free = np.exp(-.1 * grid) * relaxation
    first = np.sum(0.5 * np.diff(grid) * (free[1:] + free[:-1]))
    second = np.sum(0.5 * np.diff(grid)
                    * ((20 - grid[1:]) * free[1:] + (20 - grid[:-1]) * free[:-1]))
    reference = 1 - free[-1] - .2 * first - .01 * second
    assert p[-1] == pytest.approx(reference, abs=2e-9)


def test_two_state_against_exact_markov_solution_for_exponential_states():
    rates = (12., 30.)
    decay1, decay2 = .3, 1.4
    weight = .37
    matrix = np.array([[-(rates[0] + decay1), rates[0]], [rates[1], -(rates[1] + decay2)]])
    eigenvalues, vectors = np.linalg.eig(matrix)
    times = np.r_[0., .0037, np.linspace(.1, 10., 50)]
    reference = ((np.array([weight, 1 - weight]) @ vectors)
                 * np.linalg.solve(vectors, np.ones(2))) @ np.exp(eigenvalues[:, None] * times)
    actual = two_state_collision(
        times, *rates, weight, lambda t: np.exp(-decay1 * t), lambda t: np.exp(-decay2 * t))
    np.testing.assert_allclose(actual, reference, atol=2e-6, rtol=0)
