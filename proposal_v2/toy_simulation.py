"""Toy simulation behind the simulated numbers in proposal_v2.tex.

The matches here are INVENTED. Nothing in this file uses real cricket data.
It only checks whether the design of the study makes sense.

    python toy_simulation.py          run all parts
    python toy_simulation.py match    can a bug copy the error of a real change?
    python toy_simulation.py fix      can a simple check approve the wrong fix?
    python toy_simulation.py both     what if both problems happen together?
    python toy_simulation.py size     how many test cases are needed?
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")   # small data: one thread is faster

import numpy as np
from scipy.stats import binom
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

MISSING, TWICE = 0.82, 1.22      # 10-over score when balls are missing / counted twice
FASTER, SLOWER = 1.20, 0.80      # real change in scoring after the 10th over


def matches(rng, n, late_rate=1.0):
    """Runs and wickets after 10 overs, and the true final total."""
    wickets = rng.binomial(10, 0.25, n)
    runs10 = rng.normal(82, 14, n) - 2.0 * (wickets - 2.5)
    rest = (88 - 5.0 * (wickets - 2.5)) * late_rate + 0.25 * (runs10 - 82)
    total = runs10 + rest + rng.normal(0, 15, n)
    return np.c_[runs10, wickets], total


def broken(X, factor):
    """The bug changes only the model input. The true total stays correct."""
    X = X.copy()
    X[:, 0] *= factor
    return X


def new_model(kind):
    if kind == "linear":
        return LinearRegression()
    return HistGradientBoostingRegressor(max_iter=80, learning_rate=0.06,
                                         max_leaf_nodes=8, min_samples_leaf=15)


def err(model, X, y):
    return np.abs(model.predict(X) - y).mean()


def part_match():
    rng = np.random.default_rng(3)
    old = LinearRegression().fit(*matches(rng, 40000))
    print("MATCH  average error and direction (minus = predicted too low)")
    for name, rate, lo, hi in (("faster scoring", FASTER, 0.5, 1.0),
                               ("slower scoring", SLOWER, 1.0, 1.6)):
        X, y = matches(rng, 40000, rate)
        target = err(old, X, y)
        print(f"  {name:15s} error {target:4.1f}  direction {(old.predict(X) - y).mean():+5.1f}")
        X, y = matches(rng, 40000)
        for _ in range(40):                       # tune the bug to the same error
            mid = (lo + hi) / 2
            too_big = err(old, broken(X, mid), y) > target
            if name == "faster scoring":
                lo, hi = (mid, hi) if too_big else (lo, mid)
            else:
                lo, hi = (lo, mid) if too_big else (mid, hi)
        Xb = broken(X, mid)
        label = "missing balls" if mid < 1 else "balls twice"
        print(f"  {label:15s} error {err(old, Xb, y):4.1f}  direction "
              f"{(old.predict(Xb) - y).mean():+5.1f}  (10-over score x {mid:.2f})")


def part_fix():
    print("FIX    data bug only, all matches affected, then retrain on the broken data")
    for kind, reps in (("linear", 300), ("trees", 100)):
        for name, factor in (("missing balls", MISSING), ("balls twice", TWICE)):
            rng = np.random.default_rng(1)
            rows = []
            for _ in range(reps):
                old = new_model(kind).fit(*matches(rng, 420))
                X, y = matches(rng, 140)
                bad = broken(X, factor)
                new = new_model(kind).fit(bad[:70], y[:70])
                alert, same = err(old, bad[70:], y[70:]), err(new, bad[70:], y[70:])
                rows.append((err(old, X[70:], y[70:]), alert, same,
                             err(new, X[70:], y[70:]), same < alert))
            a = np.mean(rows, axis=0)
            print(f"  {kind:6s} {name:13s} normal {a[0]:4.1f} | alert {a[1]:4.1f} | "
                  f"after retraining, broken data {a[2]:4.1f} | clean data {a[3]:4.1f} | "
                  f"simple check approves {a[4]:.0%}")


def part_both():
    print("BOTH   scoring got faster AND the data broke")
    for kind, reps in (("linear", 300), ("trees", 100)):
        for name, factor in (("missing balls", MISSING), ("balls twice", TWICE)):
            rng = np.random.default_rng(2)
            rows = []
            for _ in range(reps):
                old = new_model(kind).fit(*matches(rng, 420))
                Xn, yn = matches(rng, 70)
                X, y = matches(rng, 140, FASTER)
                bad = broken(X, factor)
                only_retrain = new_model(kind).fit(bad[:70], y[:70])
                repair_retrain = new_model(kind).fit(X[:70], y[:70])
                rows.append((err(old, Xn, yn), err(old, bad[70:], y[70:]),
                             err(old, X[70:], y[70:]), err(repair_retrain, X[70:], y[70:]),
                             err(only_retrain, X[70:], y[70:])))
            a = np.mean(rows, axis=0)
            print(f"  {kind:6s} {name:13s} normal {a[0]:4.1f} | alert {a[1]:4.1f} | "
                  f"repaired {a[2]:4.1f} | repaired, then retrained {a[3]:4.1f} | "
                  f"only retrained {a[4]:4.1f}")


def part_size():
    rng = np.random.default_rng(4)
    print("SIZE   chance to detect a label effect (exact McNemar test, 5% level)")
    print("  assumed: the wrong label spoils 25% of cases and helps 5% (net 20 points)")
    for n in (22, 40, 60, 80):
        k = rng.multinomial(n, [0.25, 0.05, 0.70], size=200000)
        b, d = k[:, 0], k[:, 0] + k[:, 1]
        p = np.minimum(1, 2 * np.minimum(binom.cdf(b, d, 0.5), binom.sf(b - 1, d, 0.5)))
        print(f"  {n:3d} cases: {(p < 0.05).mean():.0%}")


PARTS = {"match": part_match, "fix": part_fix, "both": part_both, "size": part_size}

if __name__ == "__main__":
    for part in sys.argv[1:] or PARTS:
        PARTS[part]()
