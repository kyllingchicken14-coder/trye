"""MovieLens 100K: choose d and lambda on validation, then report test RMSE once."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from als import fit_als

DATA, OUT = Path("data/ml-100k"), Path("results")
N_USERS, N_FILMS = 943, 1682
DIMS, LAMBDAS = [2, 5, 10], [1, 5, 10, 20]
FEW = 20   # a film with at most this many training ratings counts as infrequent


def load(name):
    a = np.loadtxt(DATA / name, dtype=int)
    return a[:, 0] - 1, a[:, 1] - 1, a[:, 2].astype(float)


def rmse(pred, truth):
    return np.sqrt(np.mean((pred - truth) ** 2)) if len(truth) else np.nan


def film_means(films, ratings):
    """Training mean per film; overall training mean for unseen films."""
    n = np.bincount(films, minlength=N_FILMS)
    total = np.bincount(films, ratings, minlength=N_FILMS)
    return np.where(n > 0, total / np.maximum(n, 1), ratings.mean())


def predict(P, Q, train, users, films):
    """Dot product; film-mean baseline if the viewer or film was never trained."""
    pred = np.sum(P[users] * Q[films], axis=1)
    untrained = ((np.bincount(train[0], minlength=N_USERS)[users] == 0)
                 | (np.bincount(train[1], minlength=N_FILMS)[films] == 0))
    return np.where(untrained, film_means(train[1], train[2])[films], pred)


def main():
    OUT.mkdir(exist_ok=True)
    full, test = load("u1.base"), load("u1.test")
    lines = []
    def say(s=""):
        print(s); lines.append(s)

    # Hold out 10% of u1.base for validation. The test file is not used here.
    order = np.random.default_rng(0).permutation(len(full[2]))
    cut = len(order) // 10
    val, train = (tuple(a[idx] for a in full) for idx in (order[:cut], order[cut:]))
    say(f"Validation RMSE, film-mean baseline: {rmse(film_means(*train[1:])[val[1]], val[2]):.4f}")
    say("d    lambda  validation RMSE")
    scores = {}
    for d in DIMS:
        for lam in LAMBDAS:
            P, Q, _ = fit_als(*train, N_USERS, N_FILMS, d, lam)
            scores[d, lam] = rmse(predict(P, Q, train, *val[:2]), val[2])
            say(f"{d:<4} {lam:<7} {scores[d, lam]:.4f}")
    d, lam = min(scores, key=scores.get)
    say(f"Chosen on validation: d={d}, lambda={lam}\n")

    # Refit on all of u1.base with the chosen setting, then use the test set once.
    P, Q, history = fit_als(*full, N_USERS, N_FILMS, d, lam)
    assert np.all(np.diff(history) <= 1e-6), "objective increased!"
    base, model = film_means(*full[1:])[test[1]], predict(P, Q, full, *test[:2])
    count = np.bincount(full[1], minlength=N_FILMS)[test[1]]
    groups = {"All": count >= 0, f"Few (<= {FEW})": count <= FEW, f"Many (> {FEW})": count > FEW}
    say("Test RMSE by number of training ratings the film has")
    say(f"{'films':<14}{'pairs':>7}{'baseline':>10}{'ALS':>9}")
    table = []
    for name, m in groups.items():
        table.append((rmse(base[m], test[2][m]), rmse(model[m], test[2][m])))
        say(f"{name:<14}{m.sum():>7}{table[-1][0]:>10.4f}{table[-1][1]:>9.4f}")
    (OUT / "results.txt").write_text("\n".join(lines) + "\n")

    plt.figure(figsize=(6, 4))
    plt.plot(np.arange(1, len(history)) / 2, history[1:], marker=".")
    plt.xlabel("Sweep (one point per half-sweep)"); plt.ylabel("Objective")
    plt.title(f"ALS objective, d={d}, λ={lam}")
    plt.tight_layout(); plt.savefig(OUT / "objective.png", dpi=150); plt.close()

    x, t = np.arange(len(groups)), np.array(table)
    plt.figure(figsize=(6, 4))
    plt.bar(x - 0.2, t[:, 0], 0.4, label="Film-mean baseline")
    plt.bar(x + 0.2, t[:, 1], 0.4, label="ALS")
    plt.xticks(x, groups); plt.ylabel("Test RMSE (lower is better)")
    plt.xlabel("Training ratings per film"); plt.legend(loc="upper right"); plt.ylim(0, 1.3 * np.nanmax(t))
    plt.tight_layout(); plt.savefig(OUT / "comparison.png", dpi=150); plt.close()


if __name__ == "__main__":
    main()
