# Python Data Science

Machine-learning projects as a [Jupyter Book](https://jupyterbook.org/), published at <https://muratcanozdemir.github.io/Python-Data-Science/>.

## Layout

| Path | Contents |
|---|---|
| `src/pyds/` | The code behind each chapter |
| `book/chapters/` | One notebook per project, with stored outputs |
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

## Re-run the notebooks

Outputs are stored in the notebooks, so this is only needed after changing code.

```bash
uv run --with nbconvert jupyter nbconvert --to notebook --execute --inplace book/chapters/{0[1-8],11}*.ipynb
```

Chapters 2 and 7 download the [Chronos-2](https://huggingface.co/amazon/chronos-2) weights (about 500 MB) the first time.

Chapters 9 and 10 need data that is not included. Each explains what to provide. Chapters 8 and 11 train for a long time on a CPU: allow a few hours for the pair.

Pushing to `master` tests the code, builds the book and deploys it with GitHub Actions.
