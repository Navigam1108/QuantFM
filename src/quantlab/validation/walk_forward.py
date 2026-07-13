"""Walk-forward folds with explicit label-horizon purging."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class WalkForwardSpec:
    train_sessions: int
    validation_sessions: int
    test_sessions: int
    step_sessions: int
    expanding: bool = True
    embargo_sessions: int = 1

    def __post_init__(self) -> None:
        values = (
            self.train_sessions,
            self.validation_sessions,
            self.test_sessions,
            self.step_sessions,
        )
        if any(value < 1 for value in values):
            raise ValueError("All walk-forward window and step sizes must be positive.")
        if self.embargo_sessions < 0:
            raise ValueError("embargo_sessions cannot be negative.")


@dataclass(frozen=True)
class WalkForwardFold:
    fold_id: int
    train_dates: tuple[object, ...]
    validation_dates: tuple[object, ...]
    test_dates: tuple[object, ...]


def make_walk_forward_folds(
    dates: Sequence[object], spec: WalkForwardSpec
) -> list[WalkForwardFold]:
    """Return chronological folds with gaps before validation and test windows.

    `embargo_sessions` is normally at least the target horizon.  The dropped
    sessions ensure a training/validation label cannot overlap the next split.
    """

    unique_dates = tuple(sorted(set(dates)))
    minimum = spec.train_sessions + spec.validation_sessions + spec.test_sessions
    if len(unique_dates) < minimum:
        raise ValueError(
            f"Need at least {minimum} unique sessions for one fold; received {len(unique_dates)}."
        )

    folds: list[WalkForwardFold] = []
    cursor = 0
    fold_id = 0
    while cursor + minimum <= len(unique_dates):
        train_start = 0 if spec.expanding else cursor
        train_end = cursor + spec.train_sessions
        validation_start = train_end
        validation_end = validation_start + spec.validation_sessions
        test_start = validation_end
        test_end = test_start + spec.test_sessions

        train_dates = unique_dates[
            train_start : max(train_start, train_end - spec.embargo_sessions)
        ]
        validation_dates = unique_dates[
            validation_start : max(validation_start, validation_end - spec.embargo_sessions)
        ]
        test_dates = unique_dates[test_start:test_end]
        if not train_dates or not validation_dates or not test_dates:
            raise ValueError("Embargo removed an entire walk-forward split.")
        folds.append(
            WalkForwardFold(
                fold_id=fold_id,
                train_dates=train_dates,
                validation_dates=validation_dates,
                test_dates=test_dates,
            )
        )
        cursor += spec.step_sessions
        fold_id += 1
    return folds
