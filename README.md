# Python Data Science

Machine-learning projects as a [Jupyter Book](https://jupyterbook.org/), published at <https://muratcanozdemir.github.io/Python-Data-Science/>.

## Best of the book

Recent methods against the older ones, on held-back data:

- [Small tables](book/chapters/04-tabular.ipynb): TabICLv2 and TabPFN v2 against tuned boosting on 35 tables.
- [Name every pixel](book/chapters/37-hyperspectral-pavia.ipynb): a hyperspectral foundation model, and why the random-pixel test flatters everything.
- [Medical images with few labels](book/chapters/38-medical.ipynb): frozen DINOv2 against a network from scratch.
- [Reading DNA](book/chapters/39-reading-dna.ipynb): HyenaDNA pretraining against a random start.
- [Predicting a molecule's properties](book/chapters/40-molecules.ipynb): MoLFormer-XL against fingerprints and a graph network.
- [Reading a receipt](book/chapters/29-reading-receipts.ipynb): Donut against an OCR pipeline, 98% against 30% on the total.
- [Firearm background checks](book/chapters/02-firearm-checks.ipynb): Chronos-2 against SARIMA.
- [Finding a physical law](book/chapters/41-symbolic.ipynb): PySR symbolic regression beyond its training data.

Trained from scratch in this repository:

- [LSTM against Transformer](book/chapters/31-lstm-vs-transformer.ipynb): when more text, not more weights, decides the winner.
- [Long memory](book/chapters/32-long-memory.ipynb): LSTM, Transformer and a Mamba-style model at 256 against 4096 bytes.
- [Distilling a language model](book/chapters/33-distilling-a-language-model.ipynb): what Pythia-70M's answers are worth next to more text.
- [Compression is prediction](book/chapters/34-compression.ipynb): the networks as arithmetic coders against gzip, bzip2, xz and zstd.
- [Handwritten digits](book/chapters/35-mnist-vae.ipynb): flow matching against a variational autoencoder.
- [A forecaster on a budget](book/chapters/21-forecaster-on-a-budget.ipynb): a small network distilled from Chronos-2.
- [Where did it change?](book/chapters/22-changepoint.ipynb): networks trained on made-up series against CUSUM and PELT.

- [The forecast ledger](https://muratcanozdemir.github.io/Python-Data-Science/ledger): Bitcoin forecasts written down before the outcome, scored weekly.

All 40 chapters are listed on the [front page](book/intro.md).

## Layout

| Path | Contents |
|---|---|
| `src/pyds/` | The code behind each chapter, in six subpackages: `core`, `forecasting`, `tables`, `language`, `vision`, `signals` |
| `book/chapters/` | One notebook per project, with stored outputs |
| `book/data-and-licences.md` | What each chapter downloads and the terms it comes under |
| `ledger/` | Forecasts written down before their outcomes |
| `tests/` | Unit tests for `pyds`, and checks on the notebooks |

## Develop

Needs [uv](https://docs.astral.sh/uv/). Python 3.13 and exact versions are pinned by `.python-version` and `uv.lock`.

```bash
uv sync --all-groups
uv run pytest                      # add -m "not notebooks" for the quick set
uv run ruff check . && uv run ruff format --check .
```

## Build the site

Needs Node.js as well.

```bash
cd book
uv run jupyter-book start          # live preview
uv run jupyter-book build --html   # static site in book/_build/html
```

## The forecast ledger

Every Monday, `.github/workflows/ledger.yml` scores the forecasts whose outcome has arrived, adds one for the week ahead, commits `ledger/bitcoin.csv` and `book/ledger.md`, and rebuilds the site. Do not edit either file by hand: the point of the ledger is that nothing in it is changed afterwards. It can also be started from the Actions tab.

## Re-run the notebooks

Outputs are stored in the notebooks, so this is only needed after changing code.

```bash
uv run --with nbconvert jupyter nbconvert --to notebook --execute --inplace book/chapters/*.ipynb
```

Each chapter downloads its data on first use into `book/data/` (ignored by Git), and keeps long results there so a second run is quick. Delete a chapter's folder to run it afresh. Terms for every dataset and set of weights are on the [data and licences](book/data-and-licences.md) page. Sizes are what the download takes; times are for a CPU laptop, and "not recorded" means nobody timed it.

| Chapter | Downloads | Full re-run |
|---|---|---|
| 2 | Firearm checks (1 MB); [Chronos-2](https://huggingface.co/amazon/chronos-2) weights (about 500 MB, shared with 7, 10 and 22) | not recorded |
| 3 | Titanic (OpenML) | not recorded |
| 4 | 35 OpenML tables; [TabPFN v2](https://huggingface.co/Prior-Labs/TabPFN-v2-clf) (*Built with PriorLabs-TabPFN*) and [TabICLv2](https://huggingface.co/jingang/TabICL) weights; results in `book/data/tabular/` | about 3 hours |
| 5 | Simulated engine data (12 MB) | about 10 minutes |
| 6 | SUPPORT2 from the UCI repository (downloaded, never copied); results in `book/data/prognosis/` | about 50 minutes on two cores (90 fits; the neural network's search is most of it) |
| 7 | E-mail test results (4 MB) | not recorded |
| 8 | American Community Survey files (340 MB) | not recorded |
| 9 | American Community Survey, California 2018 (cached from chapter 8, 67 MB) | a few minutes |
| 10, 12 | nothing (generated data) | not recorded |
| 11 | Online Retail II invoices (95 MB); results in `book/data/retail/` | about 1 hour |
| 13 | EuroSAT (as chapter 36); DINOv2-small features and clustering views kept in `book/data/groups/` | about 1 hour |
| 14 | Pump recordings (4 MB) | not recorded |
| 15 | 20 ADBench tables (3 MB); TabPFN v2 regression weights (about 40 MB); results in `book/data/outliers/` | about 2 hours |
| 16 | MovieLens 100K (5 MB) | not recorded |
| 17 | MovieLens 25M (262 MB downloaded from GroupLens, then deleted once its ratings are cached as a 500 MB array); MiniLM encoder weights (as chapters 26 and 27); factors, text vectors and results in `book/data/coldstart/` | about 20 minutes on two cores (4 minutes for the factorisation, 8 for the film texts, 4 for the scoring and the bootstrap) |
| 18 | Citation graph (80 MB) | about 1.5 hours |
| 19 | ogbn-arxiv (as chapter 18); node2vec and graph autoencoder vectors in `book/data/links/` | about 2 hours |
| 20 | Bitcoin prices; Chronos-2 | not recorded |
| 21 | M5 sales (55 MB); Chronos-2 answers kept in `book/data/m5/` | 11 minutes to rebuild the cache |
| 22 | the Turing Change Point Dataset (31 series, downloaded at a pinned commit); results and five trained networks in `book/data/changepoint/` | about 1 hour on two cores (five networks of 10 minutes each, the grids of four detectors) |
| 23 | Bearing recordings (140 MB); Chronos-2 | several hours |
| 24 | Speech Commands (4.6 GB on disk) | not recorded |
| 25 | Speech Commands (as chapter 24); Whisper-tiny weights (about 150 MB); results in `book/data/asr/` | about 2 hours |
| 26 | Banking77 (1 MB); [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) weights (90 MB) | several hours |
| 27 | SciFact (3 MB); [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) and [cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) weights (220 MB together) | about 15 minutes |
| 28 | SciFact release with verdict labels (3 MB); the two reader models (about 1.8 GB); results in `book/data/rag/` | about 2 hours |
| 29 | CORD v2 validation and test receipts (470 MB); Donut weights (about 0.8 GB); results in `book/data/receipts/` | about 2 hours (Donut on 4 conditions); needs the `tesseract` program |
| 30 | Shakespeare (1 MB) | about 5.5 hours |
| 31 | enwik8 (35 MB); results in `book/data/charlm/` (430 MB) | not recorded |
| 32 | enwik8; results in `book/data/longctx/` | 3 to 32 hours per run |
| 33 | WikiText-103 training shard (157 MB) and Pythia-70M weights (about 0.3 GB), both pinned by commit; the teacher's answers and every run in `book/data/distill/` | about 2.5 hours for the teacher's answers, then 20 to 25 minutes per student run (13 runs) |
| 34 | enwik8 (the download of chapters 31 and 32); the networks trained in chapter 31; results in `book/data/squeeze/` | about 70 minutes on two cores (six networks scored on 5 MB, plus the coder) |
| 35 | MNIST (through Keras) | about 3 hours |
| 36 | EuroSAT images and [DINOv2-small](https://huggingface.co/facebook/dinov2-small) weights (about 90 MB each) | several hours |
| 37 | Pavia University scene and HyperSIGMA weights (1.5 GB on disk) | not recorded |
| 38 | five MedMNIST+ tasks at 224 pixels (about 2.7 GB downloaded from Zenodo, then deleted once the images are encoded); DINOv2-small; results in `book/data/medimg/` | about 3 hours on two cores (50 minutes to encode 12,806 images, 115 networks of 1 to 2 minutes on one core each) |
| 39 | Genomic Benchmarks, curated copy: promoters and enhancers (about 25 MB); HyenaDNA tiny weights (2 MB); results in `book/data/genome/` | about 5 hours (130 runs, most under 20 minutes) |
| 40 | TDC ADMET group, six tasks (a Hugging Face copy, 18 MB); MoLFormer-XL weights (190 MB); embeddings and results in `book/data/molecules/` | about 5 hours (170 runs; 9 fine-tuning runs of 9 to 40 minutes each) |
| 41 | generated by the chapter from eight textbook formulas; PySR with Julia (about 1.4 GB, installed on first use); results in `book/data/symbolic/` | about 3 hours (1,560 runs on two cores; a PySR fit takes 2 to 113 seconds) |

The test suite never downloads any of this: each chapter is run against small stand-ins (see `tests/test_notebooks.py`).

Pushing to `master` tests the code, builds the book and deploys it with GitHub Actions.
