"""Two extra checks: other random starts, and lambda values near the chosen one."""
import numpy as np
from als import fit_als
from run_movielens import N_FILMS, N_USERS, OUT, load, predict, rmse

D, LAM = 2, 1   # the setting chosen on validation in run_movielens.py
OUT.mkdir(exist_ok=True)
full, test = load("u1.base"), load("u1.test")
lines = [f"Test RMSE for 5 random starts (d={D}, lambda={LAM})"]
for seed in range(5):
    P, Q, _ = fit_als(*full, N_USERS, N_FILMS, D, LAM, seed=seed)
    lines.append(f"seed {seed}: {rmse(predict(P, Q, full, *test[:2]), test[2]):.4f}")

# Same validation split as run_movielens.py. These results do not change the choice.
order = np.random.default_rng(0).permutation(len(full[2]))
cut = len(order) // 10
val, train = (tuple(a[idx] for a in full) for idx in (order[:cut], order[cut:]))
lines.append(f"\nValidation RMSE for more lambda values (d={D})")
for lam in [0.1, 0.5, 1, 2, 3]:
    P, Q, _ = fit_als(*train, N_USERS, N_FILMS, D, lam)
    lines.append(f"lambda {lam}: {rmse(predict(P, Q, train, *val[:2]), val[2]):.4f}")

print("\n".join(lines))
(OUT / "extra_checks.txt").write_text("\n".join(lines) + "\n")
