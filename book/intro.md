# Python Data Science

A collection of machine-learning projects, first written in 2019 and revised in 2026 for current libraries.

## Picking up where 2019 left off

Five projects now carry on past where they stopped. Each pits an older method against a newer one, scored on the same data.

| Project | 2019 | 2026 | Did it help? |
|---|---|---|---|
| [Firearm background checks](chapters/02-firearm-checks.ipynb) | SARIMA: 688,556 | Chronos-2: **477,690** | Yes overall, though not before 2020 (forecast error) |
| [Bitcoin's daily swings](chapters/07-bitcoin.ipynb) | GARCH: 0.00500 | Chronos-2: 0.00495 | No: a tie (pinball loss) |
| [Movie recommendations](chapters/04-movie-recommendations.ipynb) | Neighbours and plain SVD: 0.962 | Factorisation with biases: **0.930** | Yes (test error, lower is better) |
| [Handwritten digits](chapters/08-mnist-vae.ipynb) | VAE: 191.8 | Flow matching: **11.6** | Yes, by a wide margin (distance from real digits) |
| [Text generation](chapters/11-text-generation-lstm.ipynb) | LSTM: 2.56 | Small Transformer: 2.57 | No: a tie (bits per character) |

Five more additions ask whether the results can be relied on:

- **[Forecast ledger](ledger.md)**: Bitcoin forecasts committed before their outcomes exist, then scored.
- **[Honest ranges](chapters/02-firearm-checks.ipynb)**: correcting each forecast's range from its own past misses takes Chronos-2 from 81% to 86% coverage of a nominal 90%.
- **[Fault diagnosis](chapters/10-fault-diagnosis-cnn.ipynb)**: a network that is 99.6% right on a random split is 23% right on a bearing it has not seen. Reading the envelope spectrum instead, it gets 62%, about level with the classical method.
- **[Spotting faults](chapters/09-anomaly-detection.ipynb)**: on a water pump, the best detector's F1 is 0.77, and leaving the alarm on all the time gets 0.70.
- **[From a score to a decision](chapters/03-titanic.ipynb)**: calibrated probabilities, and a threshold set by what each mistake costs.

## How far do a few labels go?

On [satellite images of ten kinds of land](chapters/12-few-labels.ipynb), with 100 labelled images of each, a pretrained network fine-tuned on them is right **96%** of the time, the same network left frozen 92%, and a small one trained from scratch 90%. At 1,000 of each, training from scratch passes the frozen network.

## What does more accuracy cost?

To tell [which of 77 things a bank customer is asking about](chapters/13-intents.ipynb), word counts are right **91.4%** of the time, a small pretrained sentence encoder left frozen 92.9%, and the same encoder adapted with LoRA **93.5%**. The first takes 1 ms a query on one processor thread and the other two about 7 ms, which comes to cents per million queries for all three.

## Who should get the e-mail?

On a [random test of two e-mail campaigns](chapters/14-uplift.ipynb), ranking customers by **uplift** (how much the e-mail changes what they do) instead of by how likely they are to buy did nothing for one campaign. For the other it added visits, but at the size of mailing fixed in advance, ranking by likeliest visitors did just as well. No method could be told from another on money.

## How long has an engine left?

With [simulated jet engines](chapters/16-survival.ipynb), most of which have not failed yet, **survival analysis** (which learns from those too) tied with plain regression on the failed ones when these were a random sample. In a fleet seen on one day, where the short-lived engines fail first, it was ahead: **20.0** flights of error against 22.9 with boosted trees, and 21.8 against 28.5 with linear models. That second case was tried after seeing the first.

## Does it matter what a paper cites?

To tell [which subject an arXiv paper is in](chapters/17-citations.ipynb), its title and abstract alone are right **55.8%** of the time, and its citations alone 67.1%. A **graph network**, which learns from both, gets **71.8%**. A plain network whose answers are spread along citations afterwards gets 70.2%.

## Can newer search beat word matching?

Asked to [find the research abstracts that bear on a claim](chapters/15-search.ipynb), word matching (BM25) scores **0.665** (nDCG@10) and a small encoder trained for search **0.713**. Combining the two, or having a second model reread the best results, added nothing measurable, and the rereading costs about 60 times as much per search.

## All projects

| Project | Technique | Results shown |
|---|---|---|
| [Benefit claims](chapters/01-benefit-claims.ipynb) | Grouping and comparison | yes |
| [Firearm background checks](chapters/02-firearm-checks.ipynb) | Time series exploration, forecasting | yes |
| [Titanic survival](chapters/03-titanic.ipynb) | Ten classifiers, calibration, cost-based decisions | yes |
| [Movie recommendations](chapters/04-movie-recommendations.ipynb) | Collaborative filtering, matrix factorisation | yes |
| [Association rules](chapters/05-association-rules.ipynb) | Apriori from scratch | yes |
| [Density-based clustering](chapters/06-dbscan.ipynb) | Discrete DBSCAN | yes |
| [E-mail targeting](chapters/14-uplift.ipynb) | Uplift modelling on a randomised test | yes |
| [Engine life](chapters/16-survival.ipynb) | Survival analysis and regression on censored data | yes |
| [Paper subjects](chapters/17-citations.ipynb) | Graph neural network, label propagation, correct and smooth | yes |
| [Scientific search](chapters/15-search.ipynb) | BM25, dense retrieval, fusion, reranking | yes |
| [Bitcoin forecasting](chapters/07-bitcoin.ipynb) | Recurrent network, volatility forecasting | yes |
| [Handwritten digits](chapters/08-mnist-vae.ipynb) | Variational autoencoder, flow matching | yes |
| [Pump faults](chapters/09-anomaly-detection.ipynb) | Anomaly detection: control chart, PCA, autoencoders | yes |
| [Fault diagnosis](chapters/10-fault-diagnosis-cnn.ipynb) | Convolutional network, leakage-free evaluation | yes |
| [Text generation](chapters/11-text-generation-lstm.ipynb) | LSTM and Transformer | yes |
| [Land use with few labels](chapters/12-few-labels.ipynb) | Pretrained vision Transformer, transfer learning | yes |
| [Customer intents](chapters/13-intents.ipynb) | TF-IDF, sentence embeddings, LoRA; latency and cost | yes |

Each chapter is a notebook, downloadable with the button at the top of the page. The code is released under the GPL-3.0 licence, except where a chapter credits another author. Datasets keep their own terms.
