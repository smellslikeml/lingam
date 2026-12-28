import numpy as np
import pytest

from lingam.direct_lingam import DirectLiNGAM
from lingam.var_lingam import VARLiNGAM


def make_lingam_data(d, perm, n=500, random_state=0):
    """Generate data from a LiNGAM model whose causal order is ``perm``.

    The coefficient matrix places the edges ``perm[i] -> perm[i + 1]``, so
    the true causal order of the returned data is ``perm``.
    """
    rng = np.random.RandomState(random_state)

    B = np.zeros((d, d))
    for i in range(d - 1):
        B[perm[i + 1], perm[i]] = rng.uniform(0.5, 1.5) * rng.choice([-1, 1])

    e = rng.uniform(-1.0, 1.0, size=(n, d))
    X = e @ np.linalg.inv(np.eye(d) - B).T
    return X


def is_valid_permutation(order, n):
    return sorted(order) == list(range(n))


def test_fit_success():
    # causal direction: x0 --> x1 --> x3
    x0 = np.random.uniform(size=1000)
    x1 = 2.0 * x0 + np.random.uniform(size=1000)
    x2 = np.random.uniform(size=1000)
    x3 = 4.0 * x1 + np.random.uniform(size=1000)
    X = np.array([x0, x1, x2, x3]).T

    model = DirectLiNGAM(measure="pwling_v2")
    model.fit(X)

    # check the causal ordering
    co = model.causal_order_
    assert is_valid_permutation(co, 4)
    assert co.index(0) < co.index(1) < co.index(3)

    # check the adjacency matrix is finite
    am = model.adjacency_matrix_
    assert np.all(np.isfinite(am))


def test_equivalence_on_two_variables():
    # With two variables the approximation has no error (l=1 landmarks),
    # so pwling_v2 must reproduce the standard pwling decision.
    for seed in range(10):
        rng = np.random.RandomState(seed)
        x0 = rng.uniform(size=300)
        x1 = rng.uniform(size=300) * rng.choice([-1, 1]) * 3.0 * x0 + rng.uniform(size=300)
        X = np.array([x0, x1]).T

        expected = DirectLiNGAM(measure="pwling", random_state=seed).fit(X).causal_order_
        actual = DirectLiNGAM(measure="pwling_v2", random_state=seed).fit(X).causal_order_
        assert actual == expected


def test_order_recovery():
    # On synthetic LiNGAM models with a known order, pwling_v2 recovers the
    # true order about as often as standard pwling (same ties/ambiguities).
    d = 5
    n_seeds = 10

    def recover_rate(measure):
        ok = 0
        for seed in range(n_seeds):
            perm = np.arange(d)
            rng = np.random.RandomState(seed)
            rng.shuffle(perm)
            X = make_lingam_data(d, perm, n=500, random_state=seed)
            model = DirectLiNGAM(measure=measure, random_state=seed).fit(X)
            co = model.causal_order_
            if is_valid_permutation(co, d):
                # compare up to ambiguity: check that the order found by the
                # two measures agree with the true order on unambiguous pairs
                true_rank = {v: i for i, v in enumerate(perm)}
                consistent = all(
                    true_rank[co[a]] < true_rank[co[b]]
                    for a in range(d)
                    for b in range(a + 1, d)
                )
                if consistent:
                    ok += 1
        return ok / n_seeds

    rate_v2 = recover_rate("pwling_v2")
    rate_std = recover_rate("pwling")
    # pwling_v2 should match standard pwling's recovery rate within tolerance
    assert rate_v2 >= rate_std - 0.2
    # report agreement in the test log for humans
    print(f"order recovery rate: pwling_v2={rate_v2:.2f} pwling={rate_std:.2f}")


def test_skipped_state(monkeypatch):
    # The approximation must not residualize the working matrix: the order
    # loop reads precomputed statistics only.
    X = np.random.RandomState(0).uniform(size=(200, 4))

    model = DirectLiNGAM(measure="pwling_v2")

    calls = {"std": 0, "v2": 0}

    orig_std = DirectLiNGAM._search_causal_order
    orig_v2 = DirectLiNGAM._search_causal_order_v2

    def spy_std(self, X_, U):
        calls["std"] += 1
        return orig_std(self, X_, U)

    def spy_v2(self, U, X_entropies, X_residual_entropies):
        calls["v2"] += 1
        return orig_v2(self, U, X_entropies, X_residual_entropies)

    monkeypatch.setattr(DirectLiNGAM, "_search_causal_order", spy_std)
    monkeypatch.setattr(DirectLiNGAM, "_search_causal_order_v2", spy_v2)

    model.fit(X)

    assert calls["std"] == 0
    assert calls["v2"] == X.shape[1]


def test_prior_knowledge():
    # causal direction: x0 --> x1
    x0 = np.random.uniform(size=1000)
    x1 = 2.0 * x0 + np.random.uniform(size=1000)
    X = np.array([x0, x1]).T

    # hard prior knowledge
    pk = np.array([[0, -1], [1, 0]])
    model = DirectLiNGAM(measure="pwling_v2", prior_knowledge=pk)
    model.fit(X)
    assert model.causal_order_ == [0, 1]

    # soft prior knowledge
    model = DirectLiNGAM(
        measure="pwling_v2", prior_knowledge=pk, apply_prior_knowledge_softly=True
    )
    model.fit(X)
    assert is_valid_permutation(model.causal_order_, 2)


def test_var_lingam_composition():
    rng = np.random.RandomState(0)
    n, T = 3, 100
    X = np.zeros((T, n))
    for t in range(1, T):
        e = rng.uniform(size=n)
        X[t, 0] = 0.5 * X[t - 1, 0] + e[0]
        X[t, 1] = 0.8 * X[t - 1, 1] + 0.4 * X[t - 1, 0] + e[1]
        X[t, 2] = 0.3 * X[t - 1, 2] + 0.2 * X[t - 1, 1] + e[2]

    model = VARLiNGAM(lingam_model=DirectLiNGAM(measure="pwling_v2"))
    model.fit(X)

    assert np.all(np.isfinite(model.adjacency_matrices_))
    assert np.all(np.isfinite(model.residuals_))

    # regression: standard VARLiNGAM still works
    model = VARLiNGAM()
    model.fit(X)
    assert np.all(np.isfinite(model.adjacency_matrices_))
    assert np.all(np.isfinite(model.residuals_))


def test_deterministic():
    X = make_lingam_data(4, np.array([0, 3, 1, 2]), n=300, random_state=7)

    order1 = DirectLiNGAM(measure="pwling_v2", random_state=0).fit(X).causal_order_
    order2 = DirectLiNGAM(measure="pwling_v2", random_state=0).fit(X).causal_order_
    assert order1 == order2


def test_invalid_measure_still_raises_via_existing_paths():
    # existing behavior unchanged: default measure still works
    X = np.random.RandomState(0).uniform(size=(100, 3))
    model = DirectLiNGAM()
    model.fit(X)
    assert is_valid_permutation(model.causal_order_, 3)

    # pwling_v2 rejects invalid data just like the other measures
    with pytest.raises(ValueError):
        DirectLiNGAM(measure="pwling_v2").fit(1)
