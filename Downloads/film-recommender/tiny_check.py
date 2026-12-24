"""Check the code against the hand calculation and on a tiny ratings table."""
import numpy as np
from als import fit_als, ridge_update

p = ridge_update(np.array([[1.0], [2.0]]), np.array([3.0, 5.0]), 1.0)[0]
print(f"Hand example: p = {p:.4f} (expected 13/6 = {13/6:.4f})")
assert np.isclose(p, 13 / 6)

nan = np.nan
R = np.array([[5, 4, nan, 1, nan],
              [4, nan, 5, 1, 2],
              [1, nan, 2, 5, 4],
              [nan, 1, 1, nan, 5]])
users, films = np.where(~np.isnan(R))
P, Q, history = fit_als(users, films, R[users, films], *R.shape, d=2, lam=0.5)
assert np.all(np.diff(history) <= 1e-9), "objective increased!"
print(f"Tiny table: objective {history[0]:.2f} -> {history[-1]:.2f}, never increased")
print("Predictions:\n", np.round(P @ Q.T, 2))
