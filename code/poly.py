import math

import matplotlib.pyplot as plt
import numpy as np


def factorial(n):
    values = np.asarray(n)
    result = np.vectorize(math.factorial, otypes=[object])(values)
    return result.item() if result.ndim == 0 else result


def poly(t, coeffs):
    return sum([c * t**i for i, c in enumerate(coeffs)])


def sample_t(n_samples=10, sigma=1):
    return np.random.randn(n_samples) * sigma


def sample_poly(coeffs, n_samples=10, sigma=1):
    t = sample_t(n_samples, sigma)
    y = poly(t, coeffs)
    return t, y


def sample_coeffs(coeffs, degree=2, n_samples=10, sigma=1):
    t_data, y_data = sample_poly(coeffs, n_samples, sigma)
    coeffs_data = np.polyfit(t_data, y_data, degree)
    return np.flip(coeffs_data)


def gen_coeffs(degree=10, sigma=1):
    c_prep = np.random.randn(degree + 1) * sigma
    return c_prep / factorial(np.arange(degree + 1))


def mc_coeff_est(coeffs, degree=10, n_runs=1000, n_samples=10, sigma=1):
    coeffs_est = np.zeros((n_runs, degree + 1))
    for i in range(n_runs):
        coeffs_est[i] = sample_coeffs(coeffs, degree, n_samples, sigma)
    return coeffs_est


if __name__ == "__main__":
    coeffs = gen_coeffs(degree=15, sigma=1)
    y0 = poly(0, coeffs)
    y1 = poly(1, coeffs)
    t = np.linspace(0, 10, 1000)
    yt = poly(t, coeffs)
    out = mc_coeff_est(coeffs, degree=5, n_runs=1000, n_samples=10, sigma=2)
    err = ((out - coeffs[:6]) ** 2).sum(axis=1)
    plt.hist(err, bins=30, density=True)
    plt.xlabel("Coefficient Estimation Error")
    plt.ylabel("Frequency")
    plt.show()