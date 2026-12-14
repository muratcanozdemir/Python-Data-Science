# Python Data Science

Machine-learning projects as a [Jupyter Book](https://jupyterbook.org/), published at <https://muratcanozdemir.github.io/Python-Data-Science/>.

## Layout

| Path | Contents |
|---|---|
| `src/pyds/` | The code behind each chapter |
| `book/chapters/` | One notebook per project, with stored outputs |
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

Chapters 2, 7 and 10 download the [Chronos-2](https://huggingface.co/amazon/chronos-2) weights (about 500 MB) the first time.

Chapter 9 downloads the pump recordings (about 4 MB). Chapter 10 downloads the bearing recordings (about 140 MB). Chapter 12 downloads the EuroSAT images and the [DINOv2-small](https://huggingface.co/facebook/dinov2-small) weights (about 90 MB each). Chapter 13 downloads the Banking77 queries (about 1 MB) and the [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) weights (about 90 MB). Chapter 14 downloads the e-mail test results (about 4 MB). Chapter 15 downloads the SciFact claims (about 3 MB) and the [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) and [cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) weights (about 220 MB together), and takes about a quarter of an hour. Chapter 16 downloads the simulated engine data (about 12 MB) and takes about ten minutes. Chapter 17 downloads the citation graph (about 80 MB) and takes about an hour and a half. Chapter 18 downloads 35 small tables from OpenML and the [TabPFN v2](https://huggingface.co/Prior-Labs/TabPFN-v2-clf) (*Built with PriorLabs-TabPFN*) and [TabICLv2](https://huggingface.co/jingang/TabICL) weights, and takes about three hours; it keeps its results in `book/data/tabular/`, so delete that folder to run it afresh. Chapters 8, 10, 11, 12 and 13 train for a long time on a CPU: chapter 8 takes about three hours, chapter 11 about five and a half, and the other three several more.

Pushing to `master` tests the code, builds the book and deploys it with GitHub Actions.
