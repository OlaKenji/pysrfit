"""Model function registry. Add user models via register_function decorator."""
from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Callable
import numpy as np
from .lf_numerics import integrate_static_lf, solve_coupled_renewal, solve_lf_renewal

@dataclass(frozen=True)
class FunctionSpec:
    name: str
    arity: int
    function: Callable
    description: str = ""
    custom: bool = False
    composite: bool = False
    optional_time_shift: bool = False

REGISTRY: dict[str, FunctionSpec] = {}


def register_function(name: str, arity: int, description: str = "", *,
                      custom: bool = False, optional_time_shift: bool = False):
    if arity < 0:
        raise ValueError("arity cannot be negative")
    def decorator(fn):
        REGISTRY[name.lower()] = FunctionSpec(
            name, arity, fn, description, custom=custom, optional_time_shift=optional_time_shift)
        return fn
    return decorator


@register_function("asymmetry", 1, "Amplitude prefactor")
def asymmetry(t, a):
    return np.full_like(np.asarray(t, dtype=float), float(a))


@register_function("simplExpo", 1, "Exponential: exp(-λt)")
def simple_expo(t, lam):
    return np.exp(-lam * np.asarray(t))


@register_function(
    "generExpo", 2,
    "Stretched exponential: exp(-(λt)^β); rate [μs⁻¹], exponent β",
)
def stretched_expo(t, lam, beta):
    """Musrfit's generalized (stretched) exponential relaxation."""
    times = np.asarray(t, dtype=float)
    base = float(lam) * times
    exponent = float(beta)
    result = np.zeros_like(times)
    valid = base >= 0.0
    if exponent.is_integer():
        valid = np.ones_like(base, dtype=bool)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        result[valid] = np.exp(-np.power(base[valid], exponent))
    return result


@register_function("simpleGss", 1, "Gaussian: exp(-σ²t²/2)")
def simple_gss(t, sigma):
    return np.exp(-0.5 * (sigma * np.asarray(t)) ** 2)


def _bessel_j0(values):
    """Vectorized J0 approximation without requiring SciPy."""
    values = np.asarray(values, dtype=float)
    absolute = np.abs(values)
    result = np.empty_like(absolute)
    near = absolute < 8.0
    y = absolute[near] ** 2
    numerator = (
        57568490574.0
        + y * (-13362590354.0
        + y * (651619640.7
        + y * (-11214424.18
        + y * (77392.33017
        + y * -184.9052456))))
    )
    denominator = (
        57568490411.0
        + y * (1029532985.0
        + y * (9494680.718
        + y * (59272.64853
        + y * (267.8532712 + y))))
    )
    result[near] = numerator / denominator
    far = ~near
    x = absolute[far]
    z = 8.0 / x
    y = z**2
    phase = x - np.pi / 4.0
    correction_cos = (
        1.0
        + y * (-0.001098628627
        + y * (0.00002734510407
        + y * (-0.000002073370639
        + y * 0.0000002093887211)))
    )
    correction_sin = (
        -0.01562499995
        + y * (0.0001430488765
        + y * (-0.000006911147651
        + y * (0.0000007621095161
        - y * 0.0000000934945152)))
    )
    result[far] = np.sqrt(2.0 / (np.pi * x)) * (
        np.cos(phase) * correction_cos - z * np.sin(phase) * correction_sin)
    result[absolute == 0.0] = 1.0
    return result


@register_function(
    "Bessel", 2,
    "Bessel J₀(2πνt + phase); phase [deg], frequency [MHz]",
)
def bessel(t, phase_deg, frequency_mhz):
    argument = (
        np.deg2rad(float(phase_deg))
        + 2.0 * np.pi * float(frequency_mhz) * np.asarray(t, dtype=float)
    )
    return _bessel_j0(argument)


@register_function("TFieldCos", 2, "cos(2πνt + phase[deg]); ν in MHz")
def tf_cos(t, phase_deg, freq_mhz):
    return np.cos(2 * np.pi * freq_mhz * np.asarray(t) + np.deg2rad(phase_deg))


def _internal_field(t, fraction, phase, frequency, transverse, longitudinal, oscillation):
    return (
        fraction * oscillation(t, phase, frequency) * np.exp(-transverse * t)
        + (1.0 - fraction) * np.exp(-longitudinal * t)
    )


@register_function(
    "internFld", 5, "Internal field cosine: fraction, phase [deg], frequency [MHz], λT, λL [μs⁻¹]",
    optional_time_shift=True,
)
def internal_field(t, fraction, phase, frequency, transverse, longitudinal, time_shift=0.0):
    t = np.asarray(t, dtype=float) - time_shift
    return _internal_field(t, fraction, phase, frequency, transverse, longitudinal, tf_cos)


@register_function(
    "internBsl", 5, "Internal field Bessel J₀: fraction, phase [deg], frequency [MHz], λT, λL [μs⁻¹]",
    optional_time_shift=True,
)
def internal_bessel(t, fraction, phase, frequency, transverse, longitudinal, time_shift=0.0):
    t = np.asarray(t, dtype=float) - time_shift
    return _internal_field(t, fraction, phase, frequency, transverse, longitudinal, bessel)


def _fluctuation_integral(t, hopping_rate):
    """Evaluate (exp(-νt) − 1 + νt)/ν², including the zero-rate limit."""
    z = hopping_rate * t
    small = np.abs(z) < 1e-3
    result = np.empty_like(t)
    x = z[small]
    result[small] = t[small]**2 * (0.5 + x * (-1/6 + x * (1/24 + x * (-1/120 + x / 720))))
    x = z[~small]
    with np.errstate(over="ignore"):
        result[~small] = (np.expm1(-x) + x) / hopping_rate**2
    return result


@register_function(
    "abragam", 2, "Abragam relaxation: Gaussian width and hopping rate [μs⁻¹]",
    optional_time_shift=True,
)
def abragam(t, sigma, hopping_rate, time_shift=0.0):
    t = np.asarray(t, dtype=float) - time_shift
    if sigma == 0:
        return np.ones_like(t)
    return np.exp(-sigma**2 * _fluctuation_integral(t, hopping_rate))


@register_function(
    "spinGlass", 3, "Uemura spin glass: width, hopping rate [μs⁻¹], order parameter q [0–1]",
    optional_time_shift=True,
)
def spin_glass(t, width, hopping_rate, order, time_shift=0.0):
    t = np.asarray(t, dtype=float) - time_shift
    if width == 0:
        return np.ones_like(t)
    static_term = order * (width * t)**2
    if order == 1:
        dynamic_term = np.zeros_like(t)
    elif hopping_rate == 0:
        dynamic_term = np.where(t == 0, 0.0, np.inf)
    else:
        dynamic_term = np.abs(4.0 * width**2 * (1.0 - order) * t / hopping_rate)
    transverse = np.sqrt(dynamic_term + static_term)
    ratio = np.divide(static_term, transverse, out=np.zeros_like(t), where=transverse != 0)
    return (np.exp(-np.sqrt(dynamic_term)) + 2.0 * (1.0 - ratio) * np.exp(-transverse)) / 3.0


_DAWSON_NODES, _DAWSON_WEIGHTS = np.polynomial.legendre.leggauss(48)
_DAWSON_EXPONENT = 1.0 - ((1.0 + _DAWSON_NODES) / 2.0)**2


def _dawson(x):
    """Dawson's integral using bounded quadrature and a large-|x| expansion."""
    direct = np.abs(x) <= 8.0
    result = np.empty_like(x)
    square = x[direct]**2
    integral = np.zeros_like(square)
    for exponent, weight in zip(_DAWSON_EXPONENT, _DAWSON_WEIGHTS):
        integral += weight * np.exp(-square * exponent)
    result[direct] = 0.5 * x[direct] * integral
    inverse = 1.0 / x[~direct]
    term = 0.5 * inverse
    total = term.copy()
    for order in range(1, 18):
        term *= (order - 0.5) * inverse**2
        total += term
    result[~direct] = total
    return result


@register_function(
    "skewedGss", 4, "Split Gaussian field distribution: phase [deg], frequency [MHz], σ−, σ+ [μs⁻¹]",
    optional_time_shift=True,
)
def skewed_gaussian(t, phase, frequency, sigma_minus, sigma_plus, time_shift=0.0):
    t = np.asarray(t, dtype=float) - time_shift
    sigma_minus, sigma_plus = abs(sigma_minus), abs(sigma_plus)
    if sigma_minus == sigma_plus:
        return tf_cos(t, phase, frequency) * simple_gss(t, sigma_minus)
    plus_weight = sigma_plus / (sigma_plus + sigma_minus)
    minus_weight = 1.0 - plus_weight
    minus = sigma_minus * t / np.sqrt(2.0)
    plus = sigma_plus * t / np.sqrt(2.0)
    angle = np.deg2rad(phase) + 2.0 * np.pi * frequency * t
    even = minus_weight * np.exp(-minus**2) + plus_weight * np.exp(-plus**2)
    # exp(-x²) erfi(x) = 2 D(x) / sqrt(pi), which also works in the tails.
    odd = (2.0 / np.sqrt(np.pi)) * (
        minus_weight * _dawson(minus) - plus_weight * _dawson(plus))
    return np.cos(angle) * even + np.sin(angle) * odd


def _distributed_width_envelope(scale, relative_width):
    denom = 1.0 + 2.0 * relative_width**2 * scale
    return np.exp(-scale / denom) / np.sqrt(denom)


@register_function(
    "staticNKZF", 2, "Noakes–Kalvius static ZF: Δ₀ [μs⁻¹], relative width Rb",
    optional_time_shift=True,
)
def static_nk_zf(t, width, relative_width, time_shift=0.0):
    t = np.asarray(t, dtype=float)
    square = (width * (t - time_shift))**2
    denom = 1.0 + relative_width**2 * square
    ratio = square / denom
    polarization = (1.0 + 2.0 * (1.0 - ratio) * np.exp(-0.5 * ratio) / denom**1.5) / 3.0
    return np.where(t < 0, 1.0, polarization)


@register_function(
    "staticNKTF", 4, "Noakes–Kalvius static TF: phase [deg], frequency [MHz], Δ₀ [μs⁻¹], Rb",
    optional_time_shift=True,
)
def static_nk_tf(t, phase, frequency, width, relative_width, time_shift=0.0):
    return dynamic_nk_tf(t, phase, frequency, width, relative_width, 0.0, time_shift)


@register_function(
    "dynamicNKZF", 3, "Noakes–Kalvius dynamic ZF: Δ₀ [μs⁻¹], Rb, hopping rate [μs⁻¹]",
    optional_time_shift=True,
)
def dynamic_nk_zf(t, width, relative_width, hopping_rate, time_shift=0.0):
    t = np.asarray(t, dtype=float)
    shifted = np.maximum(t, 0.0) - time_shift
    scale = 2.0 * width**2 * _fluctuation_integral(shifted, hopping_rate)
    return np.where(t < 0, 1.0, _distributed_width_envelope(scale, relative_width))


@register_function(
    "dynamicNKTF", 5, "Noakes–Kalvius dynamic TF: phase [deg], frequency [MHz], Δ₀ [μs⁻¹], Rb, hopping rate [μs⁻¹]",
    optional_time_shift=True,
)
def dynamic_nk_tf(t, phase, frequency, width, relative_width, hopping_rate, time_shift=0.0):
    t = np.asarray(t, dtype=float)
    shifted = np.maximum(t, 0.0) - time_shift
    scale = width**2 * _fluctuation_integral(shifted, hopping_rate)
    polarization = _distributed_width_envelope(scale, relative_width) * tf_cos(shifted, phase, frequency)
    return np.where(t < 0, 1.0, polarization)


@register_function("statGssKt", 1, "Static Gaussian Kubo–Toyabe")
def gaussian_kt(t, delta):
    q = (delta * np.asarray(t)) ** 2
    return (1 + 2 * (1 - q) * np.exp(-0.5 * q)) / 3


@register_function(
    "statExpKT", 1,
    "Static Lorentzian Kubo–Toyabe: damping [μs⁻¹]",
)
def lorentzian_kt(t, damping):
    times = np.asarray(t, dtype=float)
    at = abs(float(damping)) * times
    return (1.0 + 2.0 * (1.0 - at) * np.exp(-at)) / 3.0


def _bessel_j1_over_x(values):
    """Stable spherical j1(x)/x, including its limit at zero."""
    small = np.abs(values) < 0.1
    result = np.empty_like(values)
    squared = values[small]**2
    result[small] = 1/3 + squared * (-1/30 + squared * (1/840 - squared / 45360))
    x = values[~small]
    result[~small] = (np.sin(x) / x - np.cos(x)) / x**2
    return result


@register_function(
    "statExpKTLF", 2,
    "Static Lorentzian LF Kubo–Toyabe: frequency [MHz], damping [μs⁻¹]",
)
def lorentzian_kt_lf(t, frequency_mhz, damping):
    """Static Lorentzian Kubo–Toyabe in longitudinal applied field."""
    times = np.asarray(t, dtype=float)
    shape = times.shape
    flat = times.reshape(-1)
    frequency = abs(float(frequency_mhz))
    rate = abs(float(damping))
    result = np.ones_like(flat)
    positive = flat >= 0.0
    selected = flat[positive]
    if not len(selected) or rate < 1e-15:
        return result.reshape(shape)
    if frequency == 0:
        result[positive] = lorentzian_kt(selected, rate)
        return result.reshape(shape)
    omega = 2.0 * np.pi * frequency
    result[positive] = 1.0 + integrate_static_lf(
        selected, omega, rate, 40.0,
        lambda time: 2 * rate * np.exp(-rate * time) * (
            (1 + rate * time) * _bessel_j1_over_x(omega * time)
            - np.sinc(omega * time / np.pi)))
    return result.reshape(shape)


@register_function(
    "statGssKTLF",
    2,
    "Static Gaussian LF Kubo–Toyabe: frequency [MHz], damping [μs⁻¹]",
)
def gaussian_kt_lf(t, frequency_mhz, delta):
    """Static Gaussian Kubo–Toyabe in a longitudinal applied field."""
    times = np.asarray(t, dtype=float)
    shape = times.shape
    flat = times.reshape(-1)
    frequency = abs(float(frequency_mhz))
    width = abs(float(delta))
    result = np.ones_like(flat)
    positive = flat >= 0.0
    selected = flat[positive]
    if not len(selected) or width < 1e-15:
        return result.reshape(shape)
    if frequency == 0:
        result[positive] = gaussian_kt(selected, width)
        return result.reshape(shape)
    omega = 2.0 * np.pi * frequency
    ratio = width / omega
    if omega >= width:
        # Avoid accumulating cancellation error in the high-field
        # derivative integral when the decoupling signal is very small.
        z = width * selected
        result[positive] = (
            1.0 - 2 * ratio**2 * (1 - np.exp(-0.5 * z**2) * np.cos(omega * selected))
            + integrate_static_lf(
                selected, omega, width, 12.0,
                lambda time: 2 * width * ratio**3
                * np.exp(-0.5 * (width * time)**2) * np.sin(omega * time)))
        return result.reshape(shape)

    def derivative(time):
        x = omega * time
        z = width * time
        return (2 * width * z * np.exp(-0.5 * z**2)
                * (z**2 * _bessel_j1_over_x(x) - np.sinc(x / np.pi)))

    result[positive] = 1.0 + integrate_static_lf(selected, omega, width, 12.0, derivative)
    return result.reshape(shape)


@register_function(
    "dynGssKTLF",
    3,
    "Dynamic Gaussian LF Kubo–Toyabe: frequency [MHz], damping and hopping rate [μs⁻¹]",
)
def dynamic_gaussian_kt_lf(t, frequency_mhz, delta, hopping_rate):
    """Strong-collision dynamic Gaussian LF Kubo–Toyabe."""
    return _dynamic_lf(t, frequency_mhz, delta, hopping_rate, gaussian_kt_lf)


@register_function(
    "dynExpKTLF", 3,
    "Dynamic Lorentzian LF Kubo–Toyabe: frequency [MHz], damping and hopping rate [μs⁻¹]",
)
def dynamic_lorentzian_kt_lf(t, frequency_mhz, damping, hopping_rate):
    """Strong-collision dynamic Lorentzian LF Kubo–Toyabe."""
    return _dynamic_lf(t, frequency_mhz, damping, hopping_rate, lorentzian_kt_lf)


def _dynamic_lf(t, frequency_mhz, damping, hopping_rate, static):
    times = np.asarray(t, dtype=float)
    shape = times.shape
    flat = times.reshape(-1)
    frequency = abs(float(frequency_mhz))
    rate = abs(float(damping))
    hopping = abs(float(hopping_rate))
    result = np.ones_like(flat)
    positive = flat >= 0.0
    selected = flat[positive]
    if not len(selected) or rate < 1e-15:
        return result.reshape(shape)
    result[positive] = solve_lf_renewal(
        selected, 2 * np.pi * frequency, rate, hopping,
        lambda grid: static(grid, frequency, rate))
    return result.reshape(shape)


def two_state_collision(t, rate1, rate2, weight, static1, static2):
    """Generalized two-state strong-collision polarization.

    ``static1`` and ``static2`` are callables which evaluate the two static
    polarization functions.  The model solves the coupled renewal equations
    directly, including asymmetric state-1 -> state-2 and state-2 -> state-1
    rates. This is Eq. (10) of Phys. Rev. B 112, 024309 (2025), discretized in
    the time domain with FFT-accelerated causal convolutions.
    """
    times = np.asarray(t, dtype=float)
    shape = times.shape
    flat = times.reshape(-1)
    first_rate = abs(float(rate1))
    second_rate = abs(float(rate2))
    first_weight = float(weight)

    # The dynamic construction is causal and is only needed at t >= 0.  For
    # negative display times retain the weighted static polarization.
    first_at_times = np.asarray(static1(flat), dtype=float)
    second_at_times = np.asarray(static2(flat), dtype=float)
    if first_at_times.shape != flat.shape or second_at_times.shape != flat.shape:
        raise ValueError("Two-state static functions must preserve the time shape")
    result = first_weight * first_at_times + (1.0 - first_weight) * second_at_times
    positive = flat >= 0.0
    selected = flat[positive]
    if not len(selected):
        return result.reshape(shape)

    maximum = float(np.max(selected))
    if maximum <= 0.0 or max(first_rate, second_rate) < 1e-15:
        return result.reshape(shape)

    result[positive] = solve_coupled_renewal(
        selected, first_rate, second_rate, first_weight, static1, static2)
    if not np.all(np.isfinite(result)):
        raise ValueError("Two-state collision model produced nonfinite values")
    return result.reshape(shape)


# This entry is parsed specially by theory.evaluate_theory because its two
# static functions are themselves registered THEORY expressions.
REGISTRY["twostate"] = FunctionSpec(
    "twoState",
    3,
    two_state_collision,
    "Generalized two-state collision model: nu1, nu2, starting weight g, "
    "followed by two static functions separated by '|'; constrain 0 <= g <= 1",
    composite=True,
)


CUSTOM_EXAMPLE = '''# This code runs only when you click "Activate code".
# You can write your own Python relaxation functions without compilation.
import numpy as np
from pysrfit.core.functions import register_function

@register_function("stretchedExpo", 2, "exp(-(lambda*t)**beta)", custom=True)
def stretched_expo(t, lam, beta):
    return np.exp(-(lam * np.asarray(t))**beta)

# Then use in THEORY, e.g.:
#   asymmetry 1
#   stretchedExpo 2 3
'''


def activate_user_code(source: str) -> list[str]:
    """Run user-authored Python explicitly; this is NOT a sandbox.

    On failure restore the registry to its previous contents.
    """
    before = dict(REGISTRY)
    try:
        exec(compile(source, "<pysrfit-custom-model>", "exec"), {"__name__": "pysrfit_user_model"})
    except Exception:
        REGISTRY.clear()
        REGISTRY.update(before)
        raise
    return sorted(k for k in REGISTRY if k not in before or REGISTRY[k] != before[k])
