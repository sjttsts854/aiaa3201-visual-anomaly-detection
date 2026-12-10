import numpy as np
import pytest
from extensions.conformal_supplement import rank_pvalues, compare_rules


def test_finite_rank_granularity_and_ties():
    cal = np.arange(20, dtype=float)
    scores = np.array([-1., 0., 18.5, 19., 20.])
    p = rank_pvalues(scores, cal)
    np.testing.assert_allclose(p, [1., 1., 2/21, 2/21, 1/21])
    assert np.all(np.diff(p) <= 0)
    np.testing.assert_array_equal(p <= .05, scores > max(cal))
    assert not np.any(p <= .01)


def test_uniform_rank_error_count_is_one_out_of_twenty_one():
    values = np.arange(21)
    rejected = [rank_pvalues(values[i], np.delete(values, i)) <= .05 for i in range(21)]
    assert sum(rejected) == 1


def test_labels_do_not_change_thresholds_or_rank_decisions():
    cal = np.arange(20)
    first = compare_rules([0, 0, 1, 1], [0, 18.5, 19, 22], cal)
    second = compare_rules([1, 1, 0, 0], [0, 18.5, 19, 22], cal)
    assert first['teacher_rule']['threshold'] == second['teacher_rule']['threshold']
    assert [r['threshold'] for r in first['rank_calibration']] == [r['threshold'] for r in second['rank_calibration']]
    assert first['rank_calibration'][0]['threshold'] is None
    assert first['rank_calibration'][1]['threshold'] == 19
    with pytest.raises(ValueError):
        rank_pvalues([1], cal[:19])
