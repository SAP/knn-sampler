"""Check Rubin's variance combination on analytically known inputs."""

import pandas as pd
import pytest

from rubin_variance import rubin_variance


def test_rubin_variance_matches_definition():
    # Two imputations with identical within variance 4 and means 10 and 12.
    dfs = [
        pd.DataFrame({"Y": [8.0, 10.0, 12.0]}),
        pd.DataFrame({"Y": [10.0, 12.0, 14.0]}),
    ]
    w, b, total = rubin_variance(dfs)
    assert w == pytest.approx(4.0)
    assert b == pytest.approx(2.0)
    assert total == pytest.approx(4.0 + (1 + 1 / 2) * 2.0)


def test_rubin_variance_requires_at_least_two_imputations():
    with pytest.raises(ValueError, match="at least 2 imputations"):
        rubin_variance([pd.DataFrame({"Y": [1.0, 2.0]})])
