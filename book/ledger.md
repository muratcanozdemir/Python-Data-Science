# Forecast ledger

Every other score in this book comes from data that already existed. These forecasts do not: each is committed to the repository before its outcome happens, then scored when it arrives. A scheduled GitHub Actions job adds one a week and never edits an old one, so the history of [`ledger/bitcoin.csv`](https://github.com/muratcanozdemir/Python-Data-Science/commits/master/ledger/bitcoin.csv) shows when each was written.

The question is the Bitcoin price 7 days ahead, asked of the four methods in [Bitcoin forecasting](chapters/07-bitcoin.ipynb). Nothing here is investment advice.

## Waiting for an outcome

Price in US dollars on **2026-12-16**, forecast from 47,253 on 2026-12-09:

| Method | 5% | Median | 95% |
| --- | --- | --- | --- |
| Constant | 40,983 | 47,475 | 55,757 |
| EWMA | 38,132 | 47,253 | 58,556 |
| GARCH | 38,022 | 47,544 | 59,532 |
| Chronos-2 | 41,006 | 46,579 | 52,112 |

## Score so far

No outcome has arrived yet. The first score appears 7 days after the first forecast.
