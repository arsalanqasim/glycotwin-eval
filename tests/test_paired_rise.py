import pytest
from glycotwin_eval.paired_rise import paired_interval


def test_pairing_and_missing_data():
    rows = [dict(dataset="cgmacros", pid=i, model=m, rise_err=i + e)
            for i in range(3) for m, e in [("gbdt_p0", 4), ("gbdt_p1_stats", 2)]]
    assert paired_interval(rows[::-1]) == (3, 2, [2, 2])
    for invalid in [rows[:-1], rows + rows[:1], [], [dict(rows[0], rise_err="nan"), *rows[1:]]]:
        with pytest.raises(ValueError):
            paired_interval(invalid)
