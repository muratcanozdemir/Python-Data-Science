# Python Data Science

Machine-learning projects as a [Jupyter Book](https://jupyterbook.org/), published at <https://muratcanozdemir.github.io/Python-Data-Science/>.

## Build the site

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r book/requirements.txt
jupyter-book build book          # open book/_build/html/index.html
```

## Re-run the notebooks

Outputs are stored in the notebooks, so this is only needed after changing code.

```bash
pip install -r book/requirements-notebooks.txt
jupyter nbconvert --to notebook --execute --inplace book/chapters/0[1-8]*.ipynb
```

Chapters 9 to 11 need data that is not included. Each explains what to provide.

Pushing to `master` deploys the site with GitHub Actions (set **Settings → Pages → Source** to *GitHub Actions*).
