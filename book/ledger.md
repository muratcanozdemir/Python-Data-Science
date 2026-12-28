# Forecast ledger

Every other score in this book comes from data that already existed. These forecasts do not: each is committed to the repository before its outcome happens, then scored when it arrives. A scheduled GitHub Actions job adds one a week and never edits an old one, so the history of [`ledger/bitcoin.csv`](https://github.com/muratcanozdemir/Python-Data-Science/commits/master/ledger/bitcoin.csv) shows when each was written.

The question is the Bitcoin price 7 days ahead, asked of the four methods in [Bitcoin forecasting](chapters/20-bitcoin.ipynb). Nothing here is investment advice.

## Waiting for an outcome

Price in US dollars on **2027-01-03**, forecast from 49,282 on 2026-12-27:

| Method | 5% | Median | 95% |
| --- | --- | --- | --- |
| Constant | 42,741 | 49,511 | 58,151 |
| EWMA | 42,142 | 49,282 | 57,632 |
| GARCH | 42,699 | 49,591 | 57,567 |
| Chronos-2 | 44,938 | 48,955 | 53,173 |

## Score so far

| Method | forecasts | pinball loss | inside 90% range | inside 50% range |
| --- | --- | --- | --- | --- |
| Constant | 1 | 0.01861 | 100% | 0% |
| EWMA | 1 | 0.01915 | 100% | 100% |
| GARCH | 1 | 0.01908 | 100% | 100% |
| Chronos-2 | 1 | 0.01298 | 100% | 0% |

Lower pinball loss is better. A 90% range should hold the outcome nine times in ten. With one forecast a week, differences between methods will take a year or more to mean much.
