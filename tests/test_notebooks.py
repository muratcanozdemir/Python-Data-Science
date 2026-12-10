"""The chapters themselves: committed outputs are sound, and offline ones still run."""

import shutil

import nbformat
import numpy as np
import pandas as pd
import pytest
from nbclient import NotebookClient
from PIL import Image

from conftest import ROOT

CHAPTERS = sorted((ROOT / "book/chapters").glob("*.ipynb"))
NOT_EXECUTED = ("09-", "10-", "11-")
OFFLINE = ["01-benefit-claims", "02-firearm-checks", "05-association-rules", "06-dbscan"]


def code_cells(path):
    return [c for c in nbformat.read(path, 4).cells if c.cell_type == "code"]


@pytest.mark.parametrize("path", CHAPTERS, ids=lambda p: p.stem)
def test_committed_outputs(path):
    cells = code_cells(path)
    outputs = [o for c in cells for o in c.outputs]
    assert not [o for o in outputs if o.output_type == "error"]
    if path.name.startswith(NOT_EXECUTED):
        assert not outputs
    else:
        assert all(c.execution_count for c in cells)


def test_book_lists_every_chapter():
    toc = (ROOT / "book/myst.yml").read_text()
    assert CHAPTERS
    assert all(f"chapters/{p.name}" in toc for p in CHAPTERS)


@pytest.fixture(scope="module")
def sandbox(tmp_path_factory):
    """A copy of the chapters beside small made-up datasets."""
    book = tmp_path_factory.mktemp("book")
    shutil.copytree(ROOT / "book/chapters", book / "chapters")
    shutil.copytree(ROOT / "book/data", book / "data", ignore=shutil.ignore_patterns("faults", "*.zip"))
    rng = np.random.default_rng(0)

    sensors = pd.DataFrame(rng.normal(size=(600, 61)), columns=[f"x{i}" for i in range(1, 62)])
    sensors.insert(0, "y", (rng.random(600) < 0.05).astype(int))
    sensors.insert(0, "time", range(600))
    sensors.to_csv(book / "data/processminer.csv", index=False)

    for split in ["train", "valid"]:
        for label in ["ok", "bad"]:
            folder = book / "data/faults" / split / label
            folder.mkdir(parents=True)
            for i in range(8):
                Image.fromarray(rng.integers(0, 255, (64, 64), dtype=np.uint8)).save(folder / f"{i}.png")

    lines = [f"the quick brown fox jumps over the lazy dog number {i}" for i in range(30)]
    (book / "data/tweets.txt").write_text("\n".join(lines))
    return book


RUNNABLE = [*OFFLINE, "09-anomaly-detection", "10-fault-diagnosis-cnn", "11-text-generation-lstm"]


@pytest.mark.notebooks
@pytest.mark.parametrize("name", RUNNABLE)
def test_chapter_runs(sandbox, name):
    nb = nbformat.read(sandbox / "chapters" / f"{name}.ipynb", 4)
    for cell in nb.cells:
        for long, short in [("epochs=100", "epochs=2"), ("epochs=60", "epochs=1"), ("epochs=12", "epochs=1")]:
            cell.source = cell.source.replace(long, short)
    NotebookClient(nb, timeout=600, resources={"metadata": {"path": str(sandbox / "chapters")}}).execute()
