# Weak-Orthogonal-Galerkin-Method

Polynomial chaos expansion (PCE) for functions of **correlated** Gaussian inputs, using multivariate Hermite polynomials built from the covariance matrix and a Galerkin projection to find the expansion coefficients.

## Problem

Given a random vector $\xi \sim N(0, \Sigma)$ and a square-integrable function $y = f(\xi)$, approximate

$$f(\xi) \approx \sum_{k=0}^{K-1} c_k\, \phi_k(\xi),$$

where $\phi_k$ are multivariate Hermite polynomials up to total degree $M$.

When the inputs are independent, the standard Hermite basis is orthogonal and each coefficient is a single projection. When the inputs are correlated, the basis is only **weakly orthogonal**: polynomials of different total degree are orthogonal, but polynomials of the same degree are not. The coefficients therefore come from a linear system

$$A\, c = b, \qquad A_{jk} = \mathbb{E}[\phi_j \phi_k], \qquad b_j = \mathbb{E}[f(\xi)\, \phi_j(\xi)].$$

## Method

1. **Covariance.** `covariance_matrix` builds $\Sigma$ from standard deviations and a correlation matrix.
2. **Basis.** `graded_index_list` lists all multi-indices of total degree $0, \dots, M$ in graded lexicographic order (including the constant term).
3. **Hermite polynomials.** `multivariate_hermite_polynomial_from_covariance` builds each $\phi_\theta$ symbolically (SymPy) by differentiating the Gaussian kernel $\exp(-\tfrac12 x^\top \Sigma^{-1} x)$ and dividing by the kernel, then normalizes it.
4. **Gram matrix $A$.** `double_product_rule` computes $\mathbb{E}[\phi_j \phi_k]$ in closed form, as a sum over the symmetric group of products of entries of $\Sigma^{-1}$ (zero when the total degrees differ).
5. **Right-hand side $b$.** Each $\mathbb{E}[f\,\phi_j]$ is estimated with scrambled Sobol quasi-Monte Carlo (`qmc_integration`) over a $\pm 6\sigma$ box, using a self-normalized ratio so that the box volume and the density's normalizing constant cancel. A plain Monte Carlo version (`monte_carlo_integration`) is included for comparison.
6. **Solve.** `computing_coefficient` assembles $A$ and $b$ and solves for $c$.

## Example

The script ends with a test case: $f(x_1, x_2, x_3) = x_1^2 + x_2^2 + x_3^2$ with three independent standard normal inputs and expansion degree 2.

```bash
pip install numpy scipy sympy
python Main.py
```

## Files

| File | Contents |
|---|---|
| `Main.py` | All functions above plus the example |
| `978-3-030-50436-6_Chapter_55.pdf` | Reference chapter the method follows |

## Notes

- Building the Hermite polynomials symbolically and summing over the symmetric group are exact but grow quickly with dimension and degree. This version is aimed at small problems and correctness checks.
