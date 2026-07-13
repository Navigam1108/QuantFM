from __future__ import annotations

from datetime import date, timedelta

from quantlab.validation import WalkForwardSpec, make_walk_forward_folds


def test_walk_forward_purges_boundaries() -> None:
    dates = [date(2020, 1, 1) + timedelta(days=index) for index in range(40)]
    spec = WalkForwardSpec(
        train_sessions=15,
        validation_sessions=8,
        test_sessions=5,
        step_sessions=5,
        embargo_sessions=2,
    )
    folds = make_walk_forward_folds(dates, spec)
    assert len(folds) == 3
    for fold in folds:
        assert max(fold.train_dates) < min(fold.validation_dates)
        assert max(fold.validation_dates) < min(fold.test_dates)
        assert set(fold.train_dates).isdisjoint(fold.validation_dates)
        assert set(fold.validation_dates).isdisjoint(fold.test_dates)
