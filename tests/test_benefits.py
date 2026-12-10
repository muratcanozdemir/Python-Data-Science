import pandas as pd
import pytest

from pyds.benefits import group_claims, group_of, load_claims


@pytest.mark.parametrize(
    ("title", "group"),
    [
        ("Civil ENGINEERs", "engineer"),
        ("Quantity surveyors", "surveyor"),
        ("Production managers and engineers", "engineer"),  # first keyword wins
        ("Florists", "other"),
    ],
)
def test_group_of(title, group):
    assert group_of(title) == group


def test_grouping_counts_every_claimant_once(root):
    df = load_claims(root / "book/data/benefit_claims.csv")
    grouped = group_claims(df)
    for year in ["feb_2008", "feb_2009"]:
        assert grouped[year].sum() == pytest.approx(df[year].sum())
    assert grouped["feb_2009"].is_monotonic_decreasing


def test_ratio():
    df = pd.DataFrame({"occupation": ["Clerks", "Filing clerks"], "feb_2008": [10, 30], "feb_2009": [30, 50]})
    assert group_claims(df).loc["clerk", "ratio"] == 2.0
