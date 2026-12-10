"""Benefit claimant counts by occupation."""

import pandas as pd

KEYWORDS = (
    "engineer",
    "manager",
    "surveyor",
    "operat",
    "driver",
    "officer",
    "scien",
    "trad",
    "clerk",
    "guide",
    "maker",
)


def load_claims(path):
    df = pd.read_csv(path).dropna()
    df.columns = ["occupation", "feb_2008", "feb_2009", "change_pct"]
    return df


def group_of(title, keywords=KEYWORDS):
    """The first keyword found in a job title, so that no claimant is counted twice."""
    return next((k for k in keywords if k in title.lower()), "other")


def group_claims(df):
    grouped = df.groupby(df["occupation"].map(group_of))[["feb_2008", "feb_2009"]].sum()
    grouped = grouped.sort_values("feb_2009", ascending=False)
    return grouped.assign(ratio=(grouped["feb_2009"] / grouped["feb_2008"]).round(2))
