"""Matrix factorisation by alternating ridge regressions (ALS)."""
import numpy as np


def ridge_update(F, r, lam):
    """Solve (F^T F + lam I) x = F^T r.  F: (n, d) fixed factors, r: (n,) ratings."""
    return np.linalg.solve(F.T @ F + lam * np.eye(F.shape[1]), F.T @ r)


def objective(P, Q, users, films, ratings, lam):
    """Squared error over OBSERVED ratings only, plus the penalty."""
    err = ratings - np.sum(P[users] * Q[films], axis=1)
    return err @ err + lam * (np.sum(P**2) + np.sum(Q**2))


def group_rows(ids, n):
    """rows[k] = positions of the ratings that belong to viewer (or film) k."""
    order = np.argsort(ids, kind="stable")
    return np.split(order, np.cumsum(np.bincount(ids, minlength=n))[:-1])


def fit_als(users, films, ratings, n_users, n_films, d, lam, sweeps=30, seed=0):
    """Return P, Q and the objective at the start and after every half-sweep."""
    rng = np.random.default_rng(seed)
    P = rng.normal(0, 0.1, (n_users, d))
    Q = rng.normal(0, 0.1, (n_films, d))
    by_user, by_film = group_rows(users, n_users), group_rows(films, n_films)
    history = [objective(P, Q, users, films, ratings, lam)]
    for _ in range(sweeps):
        # Films fixed: one ridge problem per viewer. No ratings gives a zero vector.
        for u, rows in enumerate(by_user):
            P[u] = ridge_update(Q[films[rows]], ratings[rows], lam)
        history.append(objective(P, Q, users, films, ratings, lam))
        # Viewers fixed: one ridge problem per film.
        for i, rows in enumerate(by_film):
            Q[i] = ridge_update(P[users[rows]], ratings[rows], lam)
        history.append(objective(P, Q, users, films, ratings, lam))
    return P, Q, np.array(history)
