"""The chapters themselves: committed outputs are sound, and offline ones still run."""

import hashlib
import shutil

import nbformat
import pytest
from nbclient import NotebookClient

from conftest import ROOT

CHAPTERS = sorted((ROOT / "book/chapters").glob("*.ipynb"))
OFFLINE = ["01-benefit-claims", "05-association-rules", "06-dbscan"]

# Stands in for the pretrained model, so the test needs no download: it repeats each series' recent quantiles.
STAND_IN_MODEL = """
import numpy as np
from pyds.scoring import LEVELS
def chronos_quantiles(histories, horizon, levels=LEVELS):
    return np.stack([np.tile(np.quantile(h[-24:], levels), (horizon, 1)) for h in histories])
"""

STAND_IN_EMBEDDINGS = """
import numpy as np
def chronos_embeddings(series):
    return np.array([np.quantile(s, [0.1, 0.5, 0.9]) for s in series])
"""

# Stands in for the pump recordings: noise, with a shift in the middle of what is scored.
STAND_IN_PUMP = """
import numpy as np
def load_skab(folder):
    rng = np.random.default_rng(0)
    labels = np.zeros(700, int)
    labels[500:600] = 1
    return {f"valve1/{i}.csv": (rng.standard_normal((700, 8)) + 3 * labels[:, None], labels) for i in range(2)}
runs = load_skab(None)
"""

# Stands in for the bearing recordings: noise, long enough to be cut into windows both ways.
STAND_IN_BEARINGS = """
import numpy as np
from pyds.bearings import RECORDINGS
def load_signals(folder):
    rng = np.random.default_rng(0)
    return {r: rng.standard_normal(25_000) for r in RECORDINGS}
signals = load_signals(None)
"""


# Stands in for EuroSAT and for DINOv2: coloured noise, and a tiny network with random weights.
STAND_IN_EUROSAT = """
import numpy as np
def load_eurosat(folder):
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(10), 20)
    images = rng.integers(0, 80, (200, 64, 64, 3), dtype=np.uint8) + (labels * 15).astype(np.uint8)[:, None, None, None]
    return images, labels, [f"class {i}" for i in range(10)]
images, labels, classes = load_eurosat(None)
"""

STAND_IN_DINOV2 = """
from transformers import Dinov2Config, Dinov2Model
def load_dinov2():
    return Dinov2Model(Dinov2Config(hidden_size=16, num_hidden_layers=1, num_attention_heads=2, image_size=112))
backbone = load_dinov2().eval()
"""

# Stands in for Banking77 and for the sentence encoder: made-up queries, and a tiny network with random weights.
STAND_IN_BANKING = """
import pathlib, tempfile
import numpy as np
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast
import pyds.intents
words = [f"word{i}" for i in range(12)]
vocabulary = pathlib.Path(tempfile.mkdtemp()) / "vocab.txt"
vocabulary.write_text(chr(10).join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]))
small = BertTokenizerFast(str(vocabulary))
def load_encoder():
    torch.manual_seed(0)
    config = BertConfig(vocab_size=len(small), hidden_size=16, num_hidden_layers=1, num_attention_heads=2)
    return small, BertModel(config).eval()
pyds.intents.load_encoder = load_encoder
kinds = ["card_arrival", "card_delivery_estimate", "lost_or_stolen_card"]
rows = [(f"{words[k]} {words[3 + i % 9]}", kinds[k]) for k in range(3) for i in range(30)]
def load_banking77(folder):
    texts, intents = [t for t, _ in rows], np.array([k for _, k in rows])
    return {"train": (texts, intents), "test": (texts[::2], intents[::2])}
splits = load_banking77(None)
"""

# Stands in for the e-mail test: random customers, and an e-mail that works on some of them.
STAND_IN_HILLSTROM = """
import numpy as np
import pandas as pd
def load_hillstrom(folder):
    rng = np.random.default_rng(0)
    n = 3000
    mens, womens = rng.integers(0, 2, (2, n))
    segment = rng.choice(["Mens E-Mail", "Womens E-Mail", "No E-Mail"], n)
    visit = (rng.random(n) < 0.2 + 0.2 * womens * (segment != "No E-Mail")).astype(int)
    conversion = visit * (rng.random(n) < 0.3)
    return pd.DataFrame(
        {
            "recency": rng.integers(1, 13, n),
            "history": rng.gamma(2, 120, n),
            "mens": mens,
            "womens": womens,
            "newbie": rng.integers(0, 2, n),
            "zip_code": rng.choice(["Rural", "Urban"], n),
            "channel": rng.choice(["Web", "Phone"], n),
            "segment": segment,
            "visit": visit,
            "conversion": conversion,
            "spend": conversion * 50.0,
        }
    )
customers = load_hillstrom(None)
"""

# Stands in for SciFact and for the three pretrained models: made-up claims, and tiny networks with random weights.
STAND_IN_SEARCH = """
import pathlib, tempfile
import numpy as np
import torch
from transformers import BertConfig, BertForSequenceClassification, BertModel, BertTokenizerFast
import pyds.search
words = [f"word{i}" for i in range(20)]
vocabulary = pathlib.Path(tempfile.mkdtemp()) / "vocab.txt"
vocabulary.write_text(chr(10).join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]))
small = BertTokenizerFast(str(vocabulary))
config = BertConfig(vocab_size=len(small), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, num_labels=1)
def load_encoder(name):
    torch.manual_seed(len(name))
    return pyds.search.Encoder(small, BertModel(config), "mean", "", 32)
def load_reranker():
    torch.manual_seed(0)
    return pyds.search.Reranker(small, BertForSequenceClassification(config), length=64)
rng = np.random.default_rng(0)
documents = [" ".join(rng.choice(words, 8)) for _ in range(150)]
ids = [str(i) for i in range(150)]
claims = [" ".join(rng.choice(documents[i].split(), 3)) for i in range(30)]
splits = {"test": (claims, [{str(i)} for i in range(30)])}
"""


# Stands in for the simulated engines: short lives, and a first sensor that climbs towards failure.
STAND_IN_ENGINES = """
import numpy as np
import pandas as pd
from pyds.survival import COLUMNS, FLEETS, SENSORS
def load_cmapss(folder):
    rng = np.random.default_rng(0)
    def engines(count):
        rows = []
        for engine in range(1, count + 1):
            life = int(rng.integers(60, 150))
            cycle = np.arange(1, life + 1)
            sensors = rng.normal(0, 0.1, (life, len(SENSORS)))
            sensors[:, 0] += cycle / life
            frame = pd.DataFrame(sensors, columns=SENSORS).assign(engine=engine, cycle=cycle, altitude=0.0)
            rows.append(frame.assign(mach=0.0, throttle=100.0)[COLUMNS])
        return pd.concat(rows, ignore_index=True)
    test = engines(8)
    last = test.groupby("engine")["cycle"].transform("max")
    test = test[test["cycle"] <= last - 20].reset_index(drop=True)
    return {fleet: (engines(12), test, np.full(8, 20)) for fleet in FLEETS}
data = load_cmapss(None)
"""


# Stands in for the two convolutional networks, which take most of the chapter's time to train even on noise.
# The real ones are tested in test_cnn.py.
STAND_IN_CNN = """
import keras
def small_network(shape, classes):
    model = keras.Sequential([keras.Input(shape), keras.layers.Flatten(), keras.layers.Dense(classes, "softmax")])
    model.compile(optimizer="adam", loss="categorical_crossentropy")
    return model
def build_cnn(classes=2):
    return small_network((64, 64, 1), classes)
"""

STAND_IN_SPECTRUM_CNN = """
def build_spectrum_cnn(length, classes):
    return small_network((length, 1), classes)
"""


# Stands in for the citation graph: papers that mostly cite their own subject, with words that hint at it.
STAND_IN_PAPERS = """
import numpy as np
from pyds.graph import PARTS
def load_arxiv(folder):
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 4, 400)
    pairs = rng.integers(0, 400, (2, 20_000))
    citations = pairs[:, labels[pairs[0]] == labels[pairs[1]]][:, :2000]
    features = (rng.standard_normal((400, 8)) + 0.5 * np.eye(8)[labels]).astype(np.float32)
    split = dict(zip(PARTS, np.split(rng.permutation(400), [200, 300])))
    return features, labels, citations, split
features, labels, citations, split = load_arxiv(None)
"""


def code_cells(path):
    return [c for c in nbformat.read(path, 4).cells if c.cell_type == "code"]


@pytest.mark.parametrize("path", CHAPTERS, ids=lambda p: p.stem)
def test_committed_outputs(path):
    cells = code_cells(path)
    outputs = [o for c in cells for o in c.outputs]
    assert not [o for o in outputs if o.output_type == "error"]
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
    shutil.copytree(
        ROOT / "book/data",
        book / "data",
        ignore=shutil.ignore_patterns(
            "banking77", "cwru", "eurosat", "arxiv", "cmapss", "hillstrom", "scifact", "skab", "*.zip", "*.txt"
        ),
    )
    # Stands in for the Shakespeare download, so the test needs no network.
    lines = [f"the quick brown fox jumps over the lazy dog number {i}" for i in range(400)]
    lines[0] = "Q!?"  # characters found only in the training slice, as in real text
    (book / "data/shakespeare.txt").write_text("\n".join(lines))
    return book


RUNNABLE = [
    *OFFLINE,
    "02-firearm-checks",
    "09-anomaly-detection",
    "10-fault-diagnosis-cnn",
    "11-text-generation-lstm",
    "12-few-labels",
    "13-intents",
    "14-uplift",
    "15-search",
    "16-survival",
    "17-citations",
]


@pytest.mark.notebooks
@pytest.mark.parametrize("name", RUNNABLE)
def test_chapter_runs(sandbox, name):
    nb = nbformat.read(sandbox / "chapters" / f"{name}.ipynb", 4)
    for cell in nb.cells:
        for long, short in [
            ("epochs=100", "epochs=2"),
            ("epochs=60", "epochs=1"),
            ("epochs=12", "epochs=1"),
            ("EPOCHS = 20", "EPOCHS = 1"),
            ("EPOCHS = 10", "EPOCHS = 1"),
            ("TF_EPOCHS = 60", "TF_EPOCHS = 1"),
            ("TEST_PER_CLASS = 500", "TEST_PER_CLASS = 5"),
            ("SIZES = (10, 100, 1000)", "SIZES = (5, 10)"),
            ("SCRATCH_STEPS = {10: 600, 100: 1200, 1000: 4700}", "SCRATCH_STEPS = {5: 1, 10: 1}"),
            ("TUNE_STEPS = {10: 150, 100: 500, 1000: 1500}", "TUNE_STEPS = {5: 1, 10: 1}"),
            ("RANK, RATE, EPOCHS = 8, 2e-4, 10", "RANK, RATE, EPOCHS = 2, 2e-4, 1"),
            ("TIMED = 500", "TIMED = 20"),
            ("predictions[100, method, s]", "predictions[10, method, s]"),
            ("REPEATS = 20", "REPEATS = 1"),
            ("SEEDS = (0, 1, 2)", "SEEDS = (0,)"),
            ("EPOCHS = 300", "EPOCHS = 3"),
            ("WIDTH = 256", "WIDTH = 16"),
            ("SEEDS = (0, 1, 2, 3, 4)", "SEEDS = (0,)"),
            ("SHARES = (0.0, 0.5, 0.8, 0.9)", "SHARES = (0.0, 0.8)"),
        ]:
            cell.source = cell.source.replace(long, short)
        cell.source = cell.source.replace("from pyds.foundation import chronos_quantiles", STAND_IN_MODEL)
        cell.source = cell.source.replace("from pyds.foundation import chronos_embeddings", STAND_IN_EMBEDDINGS)
        cell.source = cell.source.replace('signals = load_signals("../data/cwru")', STAND_IN_BEARINGS)
        cell.source = cell.source.replace("from pyds.cnn import build_cnn", STAND_IN_CNN)
        cell.source = cell.source.replace("from pyds.cnn import build_spectrum_cnn", STAND_IN_SPECTRUM_CNN)
        cell.source = cell.source.replace('runs = load_skab("../data/skab")', STAND_IN_PUMP)
        cell.source = cell.source.replace('images, labels, classes = load_eurosat("../data/eurosat")', STAND_IN_EUROSAT)
        cell.source = cell.source.replace("backbone = load_dinov2().eval()", STAND_IN_DINOV2)
        cell.source = cell.source.replace('splits = load_banking77("../data/banking77")', STAND_IN_BANKING)
        cell.source = cell.source.replace('customers = load_hillstrom("../data/hillstrom")', STAND_IN_HILLSTROM)
        cell.source = cell.source.replace(
            'features, labels, citations, split = load_arxiv("../data/arxiv")', STAND_IN_PAPERS
        )
        cell.source = cell.source.replace('data = load_cmapss("../data/cmapss")', STAND_IN_ENGINES)
        cell.source = cell.source.replace('documents, ids, splits = load_scifact("../data/scifact")', STAND_IN_SEARCH)
    # The text chapter checks its download; point the check at the stand-in corpus, and score fewer characters.
    stand_in = hashlib.md5((sandbox / "data/shakespeare.txt").read_bytes()).hexdigest()
    for cell in nb.cells:
        cell.source = cell.source.replace("6fb458f1232090904fb40fe944165e91", stand_in).replace("20_000", "50")
    NotebookClient(nb, timeout=600, resources={"metadata": {"path": str(sandbox / "chapters")}}).execute()
