"""The fixed choices used across the project.

StrEnum members behave like their string values, so both Dataset.BASE and "base" are accepted;
converting with Dataset(value) or Model(value) rejects anything else.
"""

from enum import StrEnum


class Dataset(StrEnum):
    BASE = "base"          # main table, 86 features
    EXTENDED = "extended"  # + the six additional tables, 457 features


class Model(StrEnum):
    LOGREG = "logreg"
    GBDT = "gbdt"
    MLP = "mlp"


def check(enum, value):
    """Convert value to a member of enum, with an error that lists the valid choices."""
    try:
        return enum(value)
    except ValueError:
        choices = ", ".join(repr(m.value) for m in enum)
        raise ValueError(f"{value!r} is not a valid {enum.__name__}; choose one of {choices}") from None
