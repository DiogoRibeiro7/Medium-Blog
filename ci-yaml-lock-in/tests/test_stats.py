import math

import pytest

import tinystats as ts


def test_median_odd_even():
    assert ts.median([3, 1, 2]) == 2
    assert ts.median([4, 1, 3, 2]) == 2.5


def test_mad_normal_scale():
    # MAD of 1..9 is 2; scaled by 1.4826
    assert math.isclose(ts.mad(range(1, 10)), 2 * 1.4826)


def test_winsorized_mean_resists_outlier():
    data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 1000]
    assert ts.winsorized_mean(data, 0.1) == pytest.approx(5.5)
    assert ts.winsorized_mean(data, 0.0) == pytest.approx(104.5)


def test_bootstrap_is_reproducible_and_brackets_median():
    data = [2.0, 3.1, 2.7, 3.9, 4.4, 2.2, 3.3, 5.0, 3.6, 2.9]
    a = ts.bootstrap_ci(data, seed=7)
    b = ts.bootstrap_ci(data, seed=7)
    assert a == b
    assert a[0] <= ts.median(data) <= a[1]


@pytest.mark.parametrize("bad", [[], [1.0, float("nan")]])
def test_rejects_empty_and_nan(bad):
    with pytest.raises(ValueError):
        ts.median(bad)


def test_summary_keys():
    assert set(ts.summary([1, 2, 3])) == {"n", "median", "mad", "winsorized_mean"}
