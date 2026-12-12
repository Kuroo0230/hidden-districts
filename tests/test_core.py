"""Unit tests for the data, drift and fairness building blocks."""
import numpy as np

from hidden_districts.data import profile_from_counts
from hidden_districts.drift import drift_report, psi, psi_level
from hidden_districts.fairness import check_poisson_floor


def test_profile_shares_sum_to_one_per_half():
    p = profile_from_counts(np.arange(24), np.ones(24))
    assert p.shape == (48,)
    assert np.isclose(p[:24].sum(), 1) and np.isclose(p[24:].sum(), 1)


def test_psi_identical_is_zero_and_shift_is_large():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert psi(a, a) < 1e-9
    assert psi_level(psi(a, rng.normal(0, 1, 5000))) == "stable"
    assert psi_level(psi(a, rng.normal(1.0, 1, 5000))) == "major"


def test_ks_flags_shift_not_noise():
    rng = np.random.default_rng(1)
    ref = {"x": rng.normal(0, 1, 3000)}
    assert not drift_report(ref, {"x": rng.normal(0, 1, 3000)})["x"]["ks_drift"]
    assert drift_report(ref, {"x": rng.normal(0.3, 1, 3000)})["x"]["ks_drift"]


def test_poisson_noise_floor_matches_monte_carlo():
    assert check_poisson_floor()


def test_rare_days_are_behavioural():
    """Blizzard Juno must be rare; Presidents Day (looks like a normal weekday) must not."""
    from hidden_districts.data import load_counts

    c = load_counts()
    dates = list(c.dates.strftime("%Y-%m-%d"))
    assert c.day_type[dates.index("2015-01-27")] == 2
    assert c.day_type[dates.index("2015-02-16")] == 0
