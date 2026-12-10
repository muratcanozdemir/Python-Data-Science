"""US firearm background checks."""

import pandas as pd


def load_checks(path):
    return pd.read_csv(path, parse_dates=["month"])


def national_monthly(df):
    return df.drop(columns="state").groupby("month").sum().sort_index()


def totals_by_state(df):
    return df.pivot(index="month", columns="state", values="totals")
