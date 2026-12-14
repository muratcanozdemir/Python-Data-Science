# Python Data Science

A collection of machine-learning projects, first written in 2019 and revised in 2026 for current libraries. Where a newer method is tried against an older one, both are scored on the same data.

| Chapter | Question | Methods | Answer |
|---|---|---|---|
| [Firearm background checks](chapters/02-firearm-checks.ipynb) | How many checks will there be over the next year? | SARIMA, Chronos-2 (2019 against 2026) | Chronos-2 gives better ranges. Its mean error is also lower, **477,690** against 688,556, but the interval for that difference just includes zero, and SARIMA did better for forecasts made in 2019. Correcting its range from past misses takes its coverage from 81% to 86% of a nominal 90%. |
| [Titanic survival](chapters/03-titanic.ipynb) | Who survived, and when is a score worth acting on? | Ten classifiers, calibration, cost-based thresholds | The threshold set by what each mistake costs matters more than the choice of model. |
| [Movie recommendations](chapters/04-movie-recommendations.ipynb) | What will a viewer rate a film? | Neighbours and SVD, then factorisation with biases (2019 against 2026) | The newer method: test error **0.930** against 0.962 (lower is better); 95% interval for the gap, 0.024 to 0.040. |
| [Association rules](chapters/05-association-rules.ipynb) | What is bought together? | Apriori, written from scratch | Finds the same itemsets as counting every possibility. |
| [Density-based clustering](chapters/06-dbscan.ipynb) | Can clustering of repeated points be done faster? | DBSCAN with a count at each coordinate | Matches scikit-learn's clusters. |
| [Bitcoin forecasting](chapters/07-bitcoin.ipynb) | Can tomorrow's price, or the size of its move, be forecast? | Recurrent network; GARCH against Chronos-2 | The price, no. The size of the move, yes, but GARCH and Chronos-2 tie (pinball loss 0.00500 and 0.00495). |
| [Handwritten digits](chapters/08-mnist-vae.ipynb) | Which model draws more convincing digits? | Variational autoencoder, flow matching (2019 against 2026) | Flow matching by a wide margin: distance from real digits **5 to 12** over three training runs, against 183 to 192. |
| [Pump faults](chapters/09-anomaly-detection.ipynb) | Can faults in a water pump be spotted? | Control chart, PCA, autoencoders | Barely: the best detector's F1 is 0.77, and leaving the alarm on all the time gets 0.70. |
| [Fault diagnosis](chapters/10-fault-diagnosis-cnn.ipynb) | Does a fault classifier work on a bearing it has not seen? | Convolutional network, envelope spectrum | A network that is 99.6% right on a random split is 23% right on a new bearing. Reading the envelope spectrum it gets 62%, about level with the classical method. |
| [Text generation](chapters/11-text-generation-lstm.ipynb) | Which writes better Shakespeare at a small size? | LSTM, small Transformer (2019 against 2026) | Neither: over three training runs, 2.56 to 2.62 bits per character for the LSTM and 2.57 to 2.63 for the Transformer. |
| [Land use with few labels](chapters/12-few-labels.ipynb) | How far do a few labelled satellite images go? | Pretrained vision Transformer, frozen or fine-tuned, against a small network | With 100 of each kind: fine-tuned **96%** right, frozen 92%, from scratch 90%. At 1,000, training from scratch passes the frozen network. |
| [Customer intents](chapters/13-intents.ipynb) | Which of 77 things is a bank customer asking about, and at what cost? | Word counts, sentence encoder, LoRA | **93.5%** right with LoRA, 92.9% frozen, 91.4% with word counts. All three cost cents per million queries. |
| [E-mail targeting](chapters/14-uplift.ipynb) | Who should get the e-mail? | Uplift modelling on a randomised test | For one campaign uplift did nothing. For the other, ranking by likeliest visitors did just as well. No method could be told from another on money. |
| [Scientific search](chapters/15-search.ipynb) | Can newer search beat word matching? | BM25, dense retrieval, fusion, reranking | A small encoder beats BM25, **0.713** against 0.665 (nDCG@10). Fusion and reranking added nothing measurable, and reranking costs about 60 times as much per search. |
| [Engine life](chapters/16-survival.ipynb) | How long has an engine left, when most have not failed yet? | Survival analysis and regression on censored data | A tie when the failed engines are a random sample. In a fleet seen on one day, survival analysis was ahead: **20.0** flights of error against 22.9 with boosted trees (tried after seeing the first case). |
| [Paper subjects](chapters/17-citations.ipynb) | Does it matter what a paper cites? | Graph neural network, label propagation, correct and smooth | Yes: text alone is right 55.8% of the time, citations alone 67.1%, a graph network with both **71.8%**. |

The [forecast ledger](ledger.md) goes one step further than the rest: its Bitcoin forecasts are committed before their outcomes exist, then scored.

Each chapter is a notebook, downloadable with the button at the top of the page. The code is released under the GPL-3.0 licence, except where a chapter credits another author. Datasets keep their own terms.
