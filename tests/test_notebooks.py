"""The chapters themselves: committed outputs are sound, and offline ones still run."""

import hashlib
import json
import re
import shutil
import zipfile

import nbformat
import numpy as np
import pytest
from nbclient import NotebookClient

from conftest import ROOT

CHAPTERS = sorted((ROOT / "book/chapters").glob("*.ipynb"))

# Stands in for the pretrained model, so the test needs no download: it repeats each series' recent quantiles.
STAND_IN_MODEL = """
import numpy as np
from pyds.core.scoring import LEVELS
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
from pyds.signals.bearings import RECORDINGS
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
import pyds.language.intents
words = [f"word{i}" for i in range(12)]
vocabulary = pathlib.Path(tempfile.mkdtemp()) / "vocab.txt"
vocabulary.write_text(chr(10).join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]))
small = BertTokenizerFast(str(vocabulary))
def load_encoder():
    torch.manual_seed(0)
    config = BertConfig(vocab_size=len(small), hidden_size=16, num_hidden_layers=1, num_attention_heads=2)
    return small, BertModel(config).eval()
pyds.language.intents.load_encoder = load_encoder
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
import pyds.language.search
words = [f"word{i}" for i in range(20)]
vocabulary = pathlib.Path(tempfile.mkdtemp()) / "vocab.txt"
vocabulary.write_text(chr(10).join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]))
small = BertTokenizerFast(str(vocabulary))
config = BertConfig(vocab_size=len(small), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, num_labels=1)
def load_encoder(name):
    torch.manual_seed(len(name))
    return pyds.language.search.Encoder(small, BertModel(config), "mean", "", 32)
def load_reranker():
    torch.manual_seed(0)
    return pyds.language.search.Reranker(small, BertForSequenceClassification(config), length=64)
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
from pyds.tables.survival import COLUMNS, FLEETS, SENSORS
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
from pyds.tables.graph import PARTS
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


# Stands in for the Titanic passengers: random people, with women and first class surviving more often.
STAND_IN_TITANIC = """
import numpy as np
import pandas as pd
rng = np.random.default_rng(0)
sex, pclass = rng.choice(["female", "male"], 300), rng.integers(1, 4, 300)
data = pd.DataFrame(
    {
        "survived": (rng.random(300) < 0.2 + 0.5 * (sex == "female") + 0.1 * (pclass == 1)).astype(int),
        "pclass": pclass,
        "sex": sex,
        "age": rng.uniform(1, 80, 300),
        "fare": rng.gamma(2, 20, 300),
        "sibsp": rng.integers(0, 3, 300),
        "parch": rng.integers(0, 3, 300),
    }
)
"""

# Stands in for MovieLens: the same archive layout, holding random ratings of 80 films by 60 users.
STAND_IN_MOVIELENS = """
import functools, pathlib, tempfile, zipfile
import numpy as np
archive = pathlib.Path(tempfile.mkdtemp()) / "ml-100k.zip"
rng = np.random.default_rng(0)
train_rows, test_rows = [], []
for user in range(1, 61):
    for n, item in enumerate(rng.permutation(80)[:30]):
        row = f"{user}\\t{item + 1}\\t{rng.integers(1, 6)}\\t0"
        (test_rows if n < 10 else train_rows).append(row)
with zipfile.ZipFile(archive, "w") as z:
    z.writestr("ml-100k/ua.base", chr(10).join(train_rows))
    z.writestr("ml-100k/ua.test", chr(10).join(test_rows))
rec.ratings_matrix = functools.partial(rec.ratings_matrix, shape=(60, 80))
"""

# Stands in for the price download: a random walk over the same days.
STAND_IN_PRICES = """
import numpy as np
days = pd.date_range("2017-01-01", "2026-11-30")
prices = pd.Series(1000 * np.exp(np.random.default_rng(0).normal(0, 0.03, len(days)).cumsum()), index=days, name="usd")
"""

# Stands in for MNIST: faint noise with a bright row that gives the digit away.
STAND_IN_MNIST = """
def stand_in_mnist():
    rng = np.random.default_rng(0)
    def part(count):
        labels = np.arange(count) % 10
        images = rng.integers(0, 40, (count, 28, 28), dtype=np.uint8)
        images[np.arange(count), 2 * labels + 4] = 255
        return images, labels
    return part(200), part(100)
"""


# Stands in for the OpenML tables and for the two pretrained models: made-up tables, and naive Bayes.
STAND_IN_TABLES = """
import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB
def load(data_id):
    rng = np.random.default_rng(data_id)
    rows = 90 * (1 + data_id % 3)
    y = np.arange(rows) % 3
    return f"table {data_id}", pd.DataFrame({"a": y + rng.normal(0, 1, rows), "b": rng.normal(0, 1, rows)}), y
MODELS["TabPFN v2"] = MODELS["TabICLv2"] = lambda trials, jobs: GaussianNB()
"""


# Stands in for the census files: made-up people whose income depends on schooling, and on the place.
STAND_IN_ACS = """
import numpy as np
import pandas as pd
def load_acs(folder, place):
    shift_by = PLACES.index(place)
    rng = np.random.default_rng(shift_by)
    n = 7000
    x = pd.DataFrame(
        {
            "AGEP": rng.integers(17, 80, n), "COW": rng.integers(1, 9, n), "SCHL": rng.integers(1, 25, n),
            "MAR": rng.integers(1, 6, n), "OCCP": rng.integers(0, 99, n), "POBP": rng.integers(1, 60, n),
            "WKHP": rng.integers(1, 80, n), "SEX": rng.integers(1, 3, n), "RAC1P": rng.integers(1, 10, n),
        }
    )
    y = (rng.random(n) < 1 / (1 + np.exp(-(x["SCHL"] - 14) / 4 - shift_by / 10 + 0.5))).astype(int).to_numpy()
    return x, y
data = {place: load_acs("../data/acs", place) for place in PLACES}
"""


STAND_IN_FAIRNESS = """
import numpy as np
rng = np.random.default_rng(0)
n = 4000
woman = rng.integers(0, 2, n)
age = rng.integers(17, 80, n).astype(float)
hours = np.clip(rng.normal(41 - 6 * woman, 9, n), 1, 80).round()
school = rng.integers(1, 25, n).astype(float)
x = np.column_stack([age, school, hours])
y = (rng.random(n) < 1 / (1 + np.exp(-(school - 16) / 4 - (hours - 38) / 12))).astype(int)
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


def test_intro_orders_and_tags_every_chapter():
    rows = re.findall(
        r"^\| \[[^\]]*\]\(chapters/(\d\d-[a-z0-9-]+)\.ipynb\) \| ([a-z ]+) \|",
        (ROOT / "book/intro.md").read_text(),
        re.M,
    )
    assert [name for name, _ in rows] == sorted(p.stem for p in CHAPTERS)  # numbered in the order the book shows them
    assert [int(name[:2]) for name, _ in rows] == list(range(2, 2 + len(rows)))
    assert {track for _, track in rows} == {"business case", "scientific"}
    parts = re.findall(r"^## Part (\d+): ", (ROOT / "book/intro.md").read_text(), re.M)
    assert parts == [str(i) for i in range(1, len(parts) + 1)]


@pytest.fixture(scope="module")
def sandbox(tmp_path_factory):
    """A copy of the chapters beside small made-up datasets."""
    book = tmp_path_factory.mktemp("book")
    shutil.copytree(ROOT / "book/chapters", book / "chapters")
    shutil.copytree(
        ROOT / "book/data",
        book / "data",
        ignore=shutil.ignore_patterns(
            "banking77",
            "charlm",
            "cwru",
            "eurosat",
            "arxiv",
            "cmapss",
            "hillstrom",
            "acs",
            "m5",
            "distill",
            "genome",
            "molecules",
            "symbolic",
            "squeeze",
            "prognosis",
            "changepoint",
            "medimg",
            "coldstart",
            "speech",
            "openml",
            "pavia",
            "retail",
            "groups",
            "outliers",
            "links",
            "asr",
            "rag",
            "receipts",
            "scifact",
            "skab",
            "tabular",
            "*.zip",
            "*.txt",
        ),
    )
    # Stands in for the Shakespeare download, so the test needs no network.
    lines = [f"the quick brown fox jumps over the lazy dog number {i}" for i in range(400)]
    lines[0] = "Q!?"  # characters found only in the training slice, as in real text
    (book / "data/shakespeare.txt").write_text("\n".join(lines))
    # And for the Wikipedia download.
    with zipfile.ZipFile(book / "data/enwik8.zip", "w") as archive:
        archive.writestr("enwik8", "the quick brown fox jumps over the lazy dog. " * 500)
    # And for the finished results of chapter 34 (scoring the networks and the coder are far too slow for a test).
    squeeze = book / "data/squeeze"
    squeeze.mkdir()
    length = 12_500
    rng = np.random.default_rng(0)
    sizes = (1_000, 5_000, 12_000)
    names = ("gzip -9", "bzip2 -9", "xz -9e", "zstd -22", "zstd -22 + 110 KB dictionary", "zstd -22 + 1 MB dictionary")
    rows = [{"n": n, "name": name, "bytes": int(n * (2 + k / 4) / 8)} for n in sizes for k, name in enumerate(names)]
    prior = [
        {"n": n, "name": f"{name} after the 16 MB", "bytes": int(n / 4)}
        for n in sizes
        for name in ("xz -9e", "zstd -22")
    ]
    (squeeze / "classical.json").write_text(json.dumps({"rows": rows}))
    (squeeze / "prior.json").write_text(json.dumps({"rows": prior}))
    nets = (
        ("LSTM", 250_000, 260_096),
        ("Transformer", 250_000, 232_064),
        ("LSTM", 1_000_000, 983_936),
        ("Transformer", 1_000_000, 962_864),
        ("LSTM", 4_000_000, 3_940_096),
        ("Transformer", 4_000_000, 3_917_456),
    )
    for k, (kind, size, weights) in enumerate(nets):
        meta = {"kind": kind, "size": size, "weights": weights, "score_seconds": 60.0 + k, "train_seconds": 100.0}
        (squeeze / f"meta-{kind}-{size}.json").write_text(json.dumps(meta))
        np.save(squeeze / f"costs-{kind}-{size}.npy", rng.uniform(1, 3, length).astype(np.float32))
    for kind in ("LSTM", "Transformer"):
        for bits in (16, 8):
            np.save(squeeze / f"costs-{kind}-1000000-q{bits}.npy", rng.uniform(1, 3, length).astype(np.float32))
    np.save(squeeze / "costs-counts5.npy", rng.uniform(1, 3, length).astype(np.float32))
    coder = {
        "n": 50_000,
        "coded": 12_215,
        "ideal_bytes": 12_214.4,
        "exact": True,
        "encode_seconds": 27.0,
        "decode_seconds": 27.0,
    }
    (squeeze / "coder.json").write_text(json.dumps(coder))
    return book


# Stands in for the M5 sales and for the slow forecaster: made-up counts, and a "teacher" that repeats recent quantiles.
STAND_IN_M5 = """
import numpy as np
from pyds.core.scoring import LEVELS
import pandas as pd
def fake_teacher(histories, horizon, levels=LEVELS):
    return np.stack([np.tile(np.quantile(h[-28:], levels), (horizon, 1)) for h in histories])
foundation.chronos_quantiles = fake_teacher
rng = np.random.default_rng(0)
sales = rng.poisson(rng.gamma(2, 1, (300, 1)) * (1 + 0.5 * (np.arange(1941) % 7 == 5)), (300, 1941)).astype(np.float32)
items = pd.DataFrame({"id": range(300)})
"""

STAND_IN_SPEECH = """
def fake_speech(n, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(s.CLIP) / s.RATE
    clips = []
    for _ in range(n):
        x = np.zeros(s.CLIP, np.float32)
        for _ in range(3):
            start, f = rng.uniform(0, 0.6), rng.uniform(300, 3000)
            x += np.sin(2 * np.pi * f * t) * ((t > start) & (t < start + 0.3)) * rng.uniform(0.1, 0.3)
        clips.append(x)
    return s.to_int16(np.stack(clips)), rng.integers(0, 12, n)
"""

# Stands in for the Pavia scene (nine blocks of made-up spectra) and for DINOv2 (a tiny network, random weights).
STAND_IN_PAVIA = """
rng = np.random.default_rng(0)
labels = np.zeros((90, 90), np.int64)
for c in range(9):
    r, k = divmod(c, 3)
    labels[r * 30 + 1 : r * 30 + 29, k * 30 + 1 : k * 30 + 29] = c + 1
cube = (rng.normal(0, 1, (10, 103))[labels] + rng.normal(0, 0.3, (90, 90, 103))).astype(np.float32)
from transformers import Dinov2Config, Dinov2Model
def load_dinov2():
    return Dinov2Model(Dinov2Config(hidden_size=16, num_hidden_layers=1, num_attention_heads=2, image_size=112))
from pyds.vision.hypersigma import Encoder
def load_hypersigma(folder):
    return Encoder(width=16, depth=1, heads=2).eval()
"""

STAND_IN_RETAIL = """
import pathlib, tempfile
import numpy as np
import pandas as pd
rng = np.random.default_rng(0)
rows = []
for invoice in range(700):
    group = rng.integers(3)
    for code in rng.choice(np.arange(15) + 15 * group, 6, replace=False):
        rows.append((str(10000 + invoice), f"{20000 + code}", 1, "2010-01-01 10:00:00", 1.0))
frame = pd.DataFrame(rows, columns=["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price"])
frame["InvoiceDate"] = pd.to_datetime("2010-01-01") + pd.to_timedelta(frame["Invoice"].astype(int) - 10000, unit="h")
path = pathlib.Path(tempfile.mkdtemp()) / "retail.csv"
frame.to_csv(path, index=False)
"""

STAND_IN_EUROSAT_GROUPS = """
rng = np.random.default_rng(0)
labels = np.repeat(np.arange(10), 60)
images = np.clip(rng.normal(40 + 20 * labels[:, None, None, None], 12, (600, 64, 64, 3)), 0, 255).astype(np.uint8)
classes = [str(k) for k in range(10)]
"""

STAND_IN_DINO_GROUPS = """
centres = np.random.default_rng(1).normal(0, 1, (10, 768))
dino = centres[labels] + np.random.default_rng(2).normal(0, 1.5, (len(labels), 768))
"""

STAND_IN_OUTLIERS = """
DATASETS = ["6_cardio.npz", "29_Pima.npz"]


def stand_in_table(folder, name):
    rng = np.random.default_rng(len(name))
    X = np.vstack([rng.normal(size=(300, 4)), rng.normal(0, 6, size=(15, 4))])
    return X, np.r_[np.zeros(300), np.ones(15)].astype(int)


o.load_dataset = stand_in_table
"""

STAND_IN_TABPFN_REGRESSOR = """
import torch


class FakeRegressor:
    def fit(self, x, y):
        return self

    def predict(self, x, output_type="mean"):
        return {
            "logits": torch.as_tensor(x.mean(1), dtype=torch.float32),
            "criterion": lambda logits, target: 0.5 * (target - logits) ** 2 + 0.9189,
        }


regressor = FakeRegressor()
"""

STAND_IN_ARXIV_LINKS = """
rng = np.random.default_rng(0)
group = rng.integers(0, 6, 600)
features = (np.eye(6)[group] @ rng.normal(size=(6, 16)) + rng.normal(0, 0.5, (600, 16))).astype(np.float32)
a, b = rng.integers(0, 600, (2, 6000))
keep_pair = (group[a] == group[b]) & (a != b)
citations = np.stack([a[keep_pair], b[keep_pair]]).astype(np.int64)
labels, split = group, {}
"""

STAND_IN_WHISPER = """
heard = {
    snr: ([" Yes.", " Go.", " Hmm."] * len(test_clips), np.random.default_rng(3).normal(size=(3 * len(test_clips), 10)))
    for snr in asr.SNRS
}
heard = {snr: (texts[: len(test_clips)], chances[: len(test_clips)]) for snr, (texts, chances) in heard.items()}
"""

STAND_IN_RAG_DATA = """
import numpy as np
rng = np.random.default_rng(0)
fake_words = [f"word{i}" for i in range(20)]
ids = list(range(150))
titles = [" ".join(rng.choice(fake_words, 3)) for _ in ids]
sentences = [[" ".join(rng.choice(fake_words, 6)) for _ in range(4)] for _ in ids]


def fake_claims(count, start):
    out = []
    for i in range(count):
        doc = (start + i) % 150
        text = " ".join(rng.choice(sentences[doc][0].split(), 3))
        evidence = {doc: "SUPPORT"} if i % 3 == 0 else {doc: "CONTRADICT"} if i % 3 == 1 else {}
        out.append((text, evidence))
    return out


claims = {"train": fake_claims(60, 0), "dev": fake_claims(30, 70)}
"""

STAND_IN_RAG_MODELS = """
import pathlib, tempfile
import torch
from transformers import BertConfig, BertForSequenceClassification, BertModel, BertTokenizerFast
import pyds.language.search
vocabulary = pathlib.Path(tempfile.mkdtemp()) / "vocab.txt"
vocabulary.write_text(chr(10).join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *fake_words]))
small = BertTokenizerFast(str(vocabulary))
one = BertConfig(vocab_size=len(small), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, num_labels=1)
three = BertConfig(
    vocab_size=len(small), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
    id2label={0: "contradiction", 1: "entailment", 2: "neutral"},
)
torch.manual_seed(0)
encoder = pyds.language.search.Encoder(small, BertModel(one), "mean", "", 32)
reranker = pyds.language.search.Reranker(small, BertForSequenceClassification(one), length=64)
readers = {name: rag.Reader(small, BertForSequenceClassification(three), length=64) for name in rag.READERS}
"""

CHRONOS = ("from pyds.forecasting.foundation import chronos_quantiles", STAND_IN_MODEL)

# What makes each chapter small enough to test: text in its code, and what goes there instead.
# Every entry has to be found, so that a chapter cannot change and quietly start training or downloading in full.
STAND_IN_RECEIPTS = """
from PIL import Image
import numpy as np


def fake_receipts(count, start):
    out = []
    for i in range(count):
        price = 10_000 + 1_000 * (start + i)
        truth = {
            "words": ["Rice", "Total", str(price)],
            "total": f"{price}",
            "subtotal": f"{price}" if i % 2 else None,
            "tax": None,
            "items": [("Rice", "1", f"{price}")],
        }
        out.append((Image.new("RGB", (60, 90), "white"), truth))
    return out


valid, test = fake_receipts(12, 0), fake_receipts(12, 50)


def fake_words(truth):
    rows = [f"Rice {truth['items'][0][2]}", f"Total {truth['total']}"]
    return [[w, 10 + 40 * j, 20 * i, 30, 10] for i, row in enumerate(rows) for j, w in enumerate(row.split())]
"""

STAND_IN_RECEIPT_SETTINGS = """
tried = {name: [fake_words(t) for _, t in valid] for name in SETTINGS}
"""

STAND_IN_RECEIPT_READERS = """
words = {
    c: {name: [fake_words(t) for _, t in test] for name in rc.READINGS} for c in rc.CONDITIONS
}
donut = {
    c: (
        [{"total": {"total_price": t["total"]}, "menu": [{"nm": "Rice", "price": t["items"][0][2]}]} for _, t in test],
        [1.0] * len(test),
    )
    for c in rc.CONDITIONS
}
"""

# Stands in for the WikiText tokens, the teacher's answers and the trained students of chapter 33.
STAND_IN_DISTILL_TOKENS = """
import numpy as np
def fake_tokens(folder, split, limit, teacher="pythia-70m"):
    rng = np.random.default_rng({"train": 0, "valid": 1, "test": 2}[split])
    return (rng.zipf(1.3, limit) % 5000).astype(np.uint16)
d.read_tokens = fake_tokens
"""

STAND_IN_DISTILL_ANSWERS = """
def fake_answers(count):
    rng = np.random.default_rng(0)
    shape = (count, d.CONTEXT, d.TOP)
    return {
        "index": rng.integers(0, 4096, shape).astype(np.uint16),
        "prob": np.full(shape, 0.02, np.float16),
        "true": rng.uniform(0.01, 0.5, shape[:2]).astype(np.float32),
    }
test_answers, answers = fake_answers(len(test_windows)), fake_answers(8)
"""

STAND_IN_DISTILL_RUNS = """
rows = []
for seed in (0, 1):
    for position, tokens in enumerate((SMALL, MEDIUM, TEXT)):
        for soft in (False, True):
            if soft and tokens == TEXT:
                continue
            bits = 7 - 0.5 * position - 0.2 * soft
            curve = [{"step": 100, "valid": bits + 0.5, "seconds": 1.0}, {"step": 200, "valid": bits, "seconds": 2.0}]
            rows.append(dict(tokens=tokens, soft=soft, seed=seed, rate=1.5e-3, steps=STEPS, valid_bits=bits,
                             test_bits=bits + 0.1, seconds=1.0, history=curve))
for rate in (5e-4, 1.5e-3, 4.5e-3):
    rows.append(dict(tokens=SMALL, soft=False, seed=0, rate=rate, steps=400, valid_bits=7.0, test_bits=7.1,
                     seconds=1.0, history=[]))
runs = pd.DataFrame(rows)
"""

# Stands in for Genomic Benchmarks, HyenaDNA and the finished runs of chapter 39.
STAND_IN_GENOME_DATA = """
import numpy as np
def fake_task(folder, name, split):
    rng = np.random.default_rng(len(name) + (split == "test"))
    codes = rng.integers(0, 4, (120, 60)).astype(np.uint8)
    labels = (np.arange(120) % 2).astype(np.int64)
    codes[labels == 1, 10:16] = [0, 1, 2, 3, 0, 1]
    return codes, labels
g.load_task = fake_task
"""

STAND_IN_GENOME_MODEL = """
from types import SimpleNamespace
from torch import nn
class FakeBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(12, config.d_model)
    def forward(self, ids):
        return (self.embed(ids),)
g.load_hyena = lambda name="tiny": FakeBackbone(SimpleNamespace(d_model=8))
hyena = g.load_hyena("tiny")
"""

STAND_IN_GENOME_RUNS = """
rows = []
for task, full in (("human_nontata_promoters", 27097), ("human_enhancers_cohn", 20843)):
    for method in ("words", "conv", "frozen", "hyena", "hyena-random"):
        for n in (500, 2000, 8000, full):
            if n == full and method == "hyena-random":
                continue
            for seed in (0, 1, 2):
                rate = {"conv": 0.018, "hyena": 3e-4, "hyena-random": 3e-4}.get(method, 0.0)
                rows.append(dict(task=task, method=method, n=n, seed=seed, rate=rate, epochs=4, accuracy=0.7,
                                 auroc=0.7 + 0.01 * seed, valid_auroc=0.7, weights=1000, seconds=60.0))
for method, rates in (("conv", (7e-4, 0.018, 0.054)), ("hyena", (1e-4, 3e-4, 1e-3))):
    for rate in rates:
        rows.append(dict(task="human_nontata_promoters", method=method, n=2000, seed=0, rate=rate, epochs=6,
                         accuracy=0.7, auroc=0.7, valid_auroc=0.9 if rate in (0.018, 3e-4) else 0.8, weights=1000,
                         seconds=60.0))
runs = pd.DataFrame(rows)
"""

# Stands in for the TDC molecules, MoLFormer and the finished runs of chapter 40.
STAND_IN_MOLECULES_DATA = """
import numpy as np
RINGS = ["c1ccccc1", "C1CCCCC1", "c1ccncc1", "C1CCOC1", "c1ccsc1"]
GROUPS = ["", "C", "O", "N", "CC", "OC", "C(=O)O", "Cl"]
fake_smiles = [ring + group for ring in RINGS for group in GROUPS]
def fake_task(name):
    y = np.array([sum(s.lower().count(c) for c in "nos") for s in fake_smiles], np.float64)
    if m.TASKS[name] == "classification":
        y = (y > 1).astype(np.float64)
    return (fake_smiles[:30], y[:30]), (fake_smiles[30:], y[30:])
m.load_task = fake_task
"""

STAND_IN_MOLECULES_MODEL = """
from types import SimpleNamespace
from torch import nn
class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8)
        self.embed = nn.Embedding(8, 8)
fake_model = FakeModel()
m.load_molformer = lambda: (None, fake_model)
tokeniser, molformer = m.load_molformer()
"""

STAND_IN_MOLECULES_RUNS = """
rows = []
methods = ("mean", "fingerprints", "descriptors", "graph", "molformer-frozen", "molformer-tuned")
for task, kind in m.TASKS.items():
    for method in methods:
        if method == "molformer-tuned" and task not in ("caco2_wang", "herg", "bbb_martins"):
            continue
        for seed in range(3):
            rate = {"graph": 1e-3, "molformer-tuned": 1e-4}.get(method, 0.0)
            rows.append(dict(task=task, kind=kind, method=method, seed=seed, rate=rate, epochs=0,
                             test=0.5 + 0.01 * seed, valid=0.5, weights=1000 if rate else None, seconds=60.0))
for rate, value in ((3e-4, 0.58), (1e-3, 0.55), (3e-3, 0.56)):
    rows.append(dict(task="lipophilicity_astrazeneca", kind="regression", method="graph", seed=0, rate=rate, epochs=40,
                     test=0.5, valid=value, weights=1000, seconds=60.0))
for rate, value in ((3e-5, 0.85), (1e-4, 0.9), (3e-4, 0.64)):
    rows.append(dict(task="bbb_martins", kind="classification", method="molformer-tuned", seed=0, rate=rate, epochs=4,
                     test=0.5, valid=value, weights=1000, seconds=60.0))
runs = pd.DataFrame(rows)
"""

MOLECULES_DATA = "data = {task: m.load_task(task) for task in m.TASKS}"
MOLECULES_RUNS = 'runs = pd.DataFrame([json.loads(p.read_text()) for p in sorted(RUNS.glob("*.json"))])'

# Stands in for the 1,560 finished runs of chapter 41 (PySR needs Julia, which the tests do not).
STAND_IN_SYMBOLIC_RUNS = """
rows = []
for law in s.LAWS:
    for method in s.METHODS:
        for n in (100, 300, 1000):
            for noise in (0.0, 0.01, 0.1):
                for seed in range(2):
                    for iterations in (40, 10, 160, 640) if method == "symbolic" else (40,):
                        if iterations != 40 and (n != 300 or noise != 0.0):
                            continue
                        rows.append(dict(law=law, method=method, n=n, noise=noise, seed=seed, iterations=iterations,
                                         inside=0.01, beyond=0.5 if method != "symbolic" else 0.0, seconds=1.0,
                                         model="x0 (size 1)", finite_beyond=True))
runs = pd.DataFrame(rows)
"""
SYMBOLIC_RUNS = 'runs = pd.DataFrame([json.loads(p.read_text()) for p in sorted(RUNS.glob("*.json"))])'

STAND_IN_PROGNOSIS_DATA = """
rng = np.random.default_rng(0)
count = 400
risk = rng.normal(size=count)
frame = pd.DataFrame(
    {
        "time": np.minimum(rng.exponential(300 * np.exp(-risk)), 900.0) + 1,
        "death": (rng.random(count) < 0.7).astype(int),
        "dzgroup": rng.choice(["CHF", "COPD", "Coma"], count),
        "aps": 30 + 12 * risk + rng.uniform(0, 40, count),
        "sps": 20 + 5 * risk + rng.uniform(0, 20, count),
        "surv6m": 1 / (1 + np.exp(risk)),
        "prg6m": np.where(rng.random(count) < 0.8, 1 / (1 + np.exp(risk + rng.normal(size=count))), np.nan),
    }
)
frame.loc[frame.death == 0, "time"] = 400 + rng.uniform(0, 500, (frame.death == 0).sum())
"""
STAND_IN_PROGNOSIS_RUNS = """
rng = np.random.default_rng(1)
rows = []
for n in (50, 100, 200):
    for seed in range(2):
        for method in ("cox", "boosted", "network"):
            score = 0.6 + 0.0002 * n + 0.01 * rng.random()
            rows.append(dict(method=method, n=n, seed=seed, seconds=1.0, harrell=score, uno=score, auc180=score,
                             brier180=0.2, gap180=0.03, harrell_physician_subset=score, penalty=0.01, depth=2,
                             trees=100, width=64, layers=2, dropout=0.2, rate=0.001,
                             calibration180=dict(predicted=list(np.linspace(0.1, 0.9, 10)),
                                                 observed=list(np.linspace(0.1, 0.9, 10) + 0.02))))
runs = pd.DataFrame(rows)
"""
PROGNOSIS_RUNS = (
    'runs = pd.DataFrame([json.loads(f.read_text()) for f in sorted(Path("../data/prognosis/runs").glob("*.json"))])'
)

STAND_IN_CHANGEPOINT_DATA = """
rng = np.random.default_rng(0)
data = {}
shown = ["nile", "quality_control_3", "usd_isk", "well_log", "brent_spot", "businv", "co2_canada", "construction"]
for name in [*shown, "bank"]:
    level = np.where(np.arange(120) >= 60, 3.0, 0.0)
    data[name] = {
        "y": level + rng.standard_normal(120),
        "marks": {str(k): ([60 + k] if k % 2 == 0 and name != "bank" else []) for k in range(5)},
    }
"""
STAND_IN_CHANGEPOINT_RESULTS = """
rng = np.random.default_rng(1)
size = {method: len(cp.GRIDS[method]) for method in cp.GRIDS}
results = {"synthetic": {}, "tcpd": {}, "stress": {}, "nets": [cp.Detector().eval(), cp.Detector().eval()]}
for which, count in (("synthetic", 5), ("tcpd", len(series))):
    for method in cp.GRIDS:
        draw = lambda m=method, n=count: rng.uniform(0, 1, (size[m], n, 2))
        results[which][method] = [draw(), draw()] if method == "network" else draw()
deltas = ["0.5", "1", "1.5", "2", "3", "4", "6"]
one = {"kind": {"mean": 0.8, "variance": 0.6, "slope": 0.4}, "quiet": 0.1, "shift": {d: 0.9 for d in deltas}}
for method in cp.GRIDS:
    results["stress"][method] = [one, one] if method == "network" else one
"""

STAND_IN_MEDICAL_DATA = """
rng = np.random.default_rng(0)


def made_up(classes):
    labels = rng.integers(0, classes, 60)
    return {
        "pool_labels": labels,
        "test_labels": rng.integers(0, classes, 30),
        "pool_small": rng.integers(0, 255, (60, 64, 64, 3)).astype(np.uint8),
    }


data = {name: made_up(2 + k) for k, name in enumerate(m.DATASETS)}
"""
STAND_IN_MEDICAL_RUNS = """
rng = np.random.default_rng(1)
rows = []
for name in m.DATASETS:
    for method in ("scratch", "probe", "pixels"):
        for per_class in (*m.BUDGETS, "all"):
            for seed in range(3 if per_class != "all" else 1):
                rows.append(dict(dataset=name, method=method, per_class=per_class, seed=seed, labelled=10,
                                 auroc=rng.uniform(0.5, 1), balanced_accuracy=rng.uniform(0.5, 1), seconds=1.0))
runs = pd.DataFrame(rows)
"""

STAND_IN_COLDSTART = """
import numpy as np

rng = np.random.default_rng(0)
methods = [
    "random scores",
    "each film's final average (an oracle)",
    "its ratings so far, alone",
    "genres and year",
    "text",
    "text, genres and year",
]
ks = (0, 1, 2, 3, 5, 7, 10, 15, 20, 30)
test = {
    name: {
        str(k): {"pair_accuracy": rng.uniform(0.5, 0.75), "rmse": rng.uniform(0.75, 0.95), "films": 5, "ratings": 100}
        for k in ks
    }
    for name in methods
}
interval = [0.5, 0.6]
results = {
    "facts": {
        "ratings": 1000, "ratings before the cut": 900, "ratings after the cut": 100, "users with a vector": 50,
        "films the ratings learn from": 40, "films held out for tuning": 5, "films first rated after the cut": 8,
        "cold films scored": 5, "ratings scored": 100, "median ratings of a scored film": 70,
        "share of scored ratings that are liked": 0.4,
    },
    "tuning": {
        "alpha": {name: {"chosen": 1, "scores": {"1": 0.6}} for name in methods[3:]},
        "strength": {name: {"chosen": 1, "scores": {"1": 0.6}} for name in ["ratings only", *methods[3:]]},
    },
    "test": test,
    "intervals": {name: {str(k): interval for k in (0, 3, 10, 30)} for name in methods},
    "differences": {
        label: {str(k): [-0.01, 0.02] for k in (0, 3, 10, 30)}
        for label in ("text, genres and year minus ratings alone", "text minus genres and year")
    },
}
"""

MEDICAL_RUNS = 'runs = pd.DataFrame([json.loads(f.read_text()) for f in sorted(Path(FOLDER, "runs").glob("*.json"))])'
GENOME_LOAD = 'data = {task: (*g.load_task(CACHE, task, "train"), *g.load_task(CACHE, task, "test")) for task in TASKS}'

SHORTCUTS = {
    "02-firearm-checks": [CHRONOS],
    "03-titanic": [('data = fetch_openml("titanic", version=1, as_frame=True).frame', STAND_IN_TITANIC)],
    "16-movie-recommendations": [('archive = rec.fetch_movielens("../data/ml-100k.zip")', STAND_IN_MOVIELENS)],
    "10-association-rules": [],
    "12-dbscan": [],
    "20-bitcoin": [
        CHRONOS,
        (
            'prices = pd.read_csv(url, names=["date", "usd"], parse_dates=["date"]).set_index("date")["usd"]',
            STAND_IN_PRICES,
        ),
        ("epochs=100", "epochs=2"),
    ],
    "35-mnist-vae": [
        ("keras.datasets.mnist.load_data()", "stand_in_mnist()"),
        ("keras.utils.set_random_seed(237)", "keras.utils.set_random_seed(237)\n" + STAND_IN_MNIST),
        ("epochs=10", "epochs=1"),
        ("epochs=15", "epochs=1"),
        ("epochs=3", "epochs=1"),
        ("N = 10_000", "N = 100"),
        ("MORE_SEEDS = (1, 2)", "MORE_SEEDS = (1,)"),
    ],
    "14-anomaly-detection": [
        ('runs = load_skab("../data/skab")', STAND_IN_PUMP),
        ("epochs=100", "epochs=2"),
        ("SEEDS = (0, 1, 2)", "SEEDS = (0,)"),
    ],
    "23-fault-diagnosis-cnn": [
        ('signals = load_signals("../data/cwru")', STAND_IN_BEARINGS),
        ("from pyds.vision.cnn import build_cnn", STAND_IN_CNN),
        ("from pyds.vision.cnn import build_spectrum_cnn", STAND_IN_SPECTRUM_CNN),
        ("from pyds.forecasting.foundation import chronos_embeddings", STAND_IN_EMBEDDINGS),
        ("EPOCHS = 10", "EPOCHS = 1"),
        ("SEEDS = (0, 1, 2)", "SEEDS = (0,)"),
    ],
    "30-text-generation-lstm": [
        ("EPOCHS = 20", "EPOCHS = 1"),
        ("TF_EPOCHS = 60", "TF_EPOCHS = 1"),
        ("MORE_SEEDS = (1, 2)", "MORE_SEEDS = (1,)"),
        # the chapter checks its download: point the check at the stand-in corpus, and score fewer characters
        ("6fb458f1232090904fb40fe944165e91", "CORPUS_MD5"),
        ("20_000", "50"),
    ],
    "36-few-labels": [
        ('images, labels, classes = load_eurosat("../data/eurosat")', STAND_IN_EUROSAT),
        ("backbone = load_dinov2().eval()", STAND_IN_DINOV2),
        ("TEST_PER_CLASS = 500", "TEST_PER_CLASS = 5"),
        ("SIZES = (10, 100, 1000)", "SIZES = (5, 10)"),
        ("SCRATCH_STEPS = {10: 600, 100: 1200, 1000: 4700}", "SCRATCH_STEPS = {5: 1, 10: 1}"),
        ("TUNE_STEPS = {10: 150, 100: 500, 1000: 1500}", "TUNE_STEPS = {5: 1, 10: 1}"),
        ("predictions[100, method, s]", "predictions[10, method, s]"),
        ("SEEDS = (0, 1, 2)", "SEEDS = (0,)"),
    ],
    "26-intents": [
        ('splits = load_banking77("../data/banking77")', STAND_IN_BANKING),
        ("RANK, RATE, EPOCHS = 8, 2e-4, 10", "RANK, RATE, EPOCHS = 2, 2e-4, 1"),
        ("TIMED = 500", "TIMED = 20"),
        ("SEEDS = (0, 1, 2)", "SEEDS = (0,)"),
    ],
    "07-uplift": [
        ('customers = load_hillstrom("../data/hillstrom")', STAND_IN_HILLSTROM),
        ("REPEATS = 20", "REPEATS = 1"),
    ],
    "27-search": [('documents, ids, splits = load_scifact("../data/scifact")', STAND_IN_SEARCH)],
    "05-survival": [
        ('data = load_cmapss("../data/cmapss")', STAND_IN_ENGINES),
        ("SEEDS = (0, 1, 2, 3, 4)", "SEEDS = (0,)"),
        ("SHARES = (0.0, 0.5, 0.8, 0.9)", "SHARES = (0.0, 0.8)"),
    ],
    "18-citations": [
        ('features, labels, citations, split = load_arxiv("../data/arxiv")', STAND_IN_PAPERS),
        ("EPOCHS = 300", "EPOCHS = 3"),
        ("WIDTH = 256", "WIDTH = 16"),
        ("SEEDS = (0, 1, 2)", "SEEDS = (0,)"),
    ],
    "04-tabular": [
        ('load = functools.partial(load_dataset, folder="../data/openml")', STAND_IN_TABLES),
        ("TABLES = DATASETS", "TABLES = DATASETS[:3]"),
        ("TRIALS = 30", "TRIALS = 2"),
        ("JOBS = -1", "JOBS = 1"),
    ],
    "31-lstm-vs-transformer": [
        ("7e90822eb8b1ee6fc904ec855a5ffdeb", "ENWIK_MD5"),
        ("SIZES = (250_000, 1_000_000, 4_000_000)", "SIZES = (20_000, 40_000)"),
        ("MEGABYTES = (1, 4, 16)", "MEGABYTES = (1, 2)"),
        ("SEEDS = (0, 1, 2)", "SEEDS = (0, 1)"),
        ("ONE_SEED_FROM = 4_000_000", "ONE_SEED_FROM = 40_000"),
        ("TUNE_STEPS, STEPS = 1000, 3000", "TUNE_STEPS, STEPS = 2, 4"),
        ("BATCH = 32", "BATCH = 4"),
        ("CONTEXT = 256", "CONTEXT = 16"),
        ("EVERY = 250", "EVERY = 2"),
        ("VALID_WINDOWS = 256", "VALID_WINDOWS = 4"),
        ("TEST_WINDOWS = 1000", "TEST_WINDOWS = 4"),
        ("SPEED_CHARACTERS = 256", "SPEED_CHARACTERS = 8"),
        ("SPLIT = (charlm.TRAIN_END, charlm.VALID_END)", "SPLIT = (3000, 4000)"),
    ],
    "32-long-memory": [
        ("7e90822eb8b1ee6fc904ec855a5ffdeb", "ENWIK_MD5"),
        ("BIG, SMALL = 1_600_000, 400_000", "BIG, SMALL = 20_000, 10_000"),
        ("CONTEXTS = (256, 1024, 4096)", "CONTEXTS = (128, 256, 512)"),
        ("TOKENS = 8192", "TOKENS = 1024"),
        ("STEPS, SMALL_STEPS = 12_000, 4_000", "STEPS, SMALL_STEPS = 2, 2"),
        ("TRIAL_STEPS = 400", "TRIAL_STEPS = 2"),
        ("EVERY = 1000", "EVERY = 1"),
        ("WINDOWS = 500", "WINDOWS = 4"),
        ("SPLIT = (charlm.TRAIN_END, charlm.VALID_END)", "SPLIT = (12_000, 16_000)"),
    ],
    "08-trust-under-shift": [
        ('data = {place: shift.load_acs("../data/acs", place) for place in PLACES}', STAND_IN_ACS),
        ("SEEDS = (0, 1, 2, 3, 4)", "SEEDS = (0,)"),
        ("LABELS = (100, 1000, 5000)", "LABELS = (100, 1000, 1200)"),
        ("REPS, ROWS = 40, 30_000", "REPS, ROWS = 2, 2_000"),
    ],
    "21-forecaster-on-a-budget": [
        ('sales, items = b.load_m5("../data/m5")', STAND_IN_M5),
        ("POOL, TEST = 8000, 4000", "POOL, TEST = 60, 40"),
        ("BUDGETS = (400, 1600, POOL)", "BUDGETS = (6, 12, POOL)"),
        ("SEEDS = (0, 1, 2, 3, 4)", "SEEDS = (0,)"),
        ("STEPS = 2000", "STEPS = 5"),
        ("WINDOWS = 8", "WINDOWS = 2"),
    ],
    "24-find-the-same-sound": [
        (
            'train_clips, train_labels = s.load_speech("../data/speech", "train", limit=TRAIN)',
            STAND_IN_SPEECH + "train_clips, train_labels = fake_speech(160, 0)",
        ),
        (
            'test_clips, test_labels = s.load_speech("../data/speech", "test")',
            "test_clips, test_labels = fake_speech(150, 1)",
        ),
        (
            'valid_clips, valid_labels = s.load_speech("../data/speech", "validation")',
            "valid_clips, valid_labels = fake_speech(150, 2)",
        ),
        ("TRAIN = 20_000", "TRAIN = 160"),  # also matches MATCH_TRAIN
        ("SEEDS = (0, 1, 2)", "SEEDS = (0,)"),
        ("EPOCHS, MATCH_EPOCHS = 8, 6", "EPOCHS, MATCH_EPOCHS = 1, 1"),
        ("QUERIES = 1_000", "QUERIES = 60"),
    ],
    "37-hyperspectral-pavia": [
        ('cube, labels = h.load_pavia("../data/pavia")', STAND_IN_PAVIA),
        ("SEEDS = (0, 1, 2, 3, 4)", "SEEDS = (0,)"),
        ("EPOCHS = 60", "EPOCHS = 1"),
        ("PER_CLASS = h.PER_CLASS", "PER_CLASS = 20"),
    ],
    "11-what-goes-with-what": [
        ('path = b.fetch_retail("../data/retail/retail.csv")', STAND_IN_RETAIL),
        ("SEEDS = (0, 1, 2)", "SEEDS = (0,)"),
        ("ITEM2VEC_EPOCHS = 8", "ITEM2VEC_EPOCHS = 1"),
        ("TRANSFORMER_EPOCHS = 25", "TRANSFORMER_EPOCHS = 1"),
        ("SUPPORTS = (0.02, 0.01, 0.005, 0.003)", "SUPPORTS = (0.05, 0.02)"),
    ],
    "13-finding-groups": [
        ('images, labels, classes = f.load_eurosat("../data/eurosat")', STAND_IN_EUROSAT_GROUPS),
        ('dino = g.dino_features(images, CACHE / "dinov2.npy")', STAND_IN_DINO_GROUPS),
        ("SEEDS = (0, 1, 2)", "SEEDS = (0,)"),
        ("PER_CLASS = 1000", "PER_CLASS = 50"),
        ("AUTOENCODER_EPOCHS = 20", "AUTOENCODER_EPOCHS = 1"),
        ("DEC_EPOCHS = 10", "DEC_EPOCHS = 1"),
        ("sizes = (10, 25, 50, 100, 200, 400, 800)", "sizes = (10, 25, 50)"),
        ("TSNE(2, perplexity=30,", "TSNE(2, perplexity=10, max_iter=250,"),
    ],
    "25-speech-on-a-budget": [
        (
            'train_clips, train_labels = s.load_speech("../data/speech", "train", limit=TRAIN)',
            STAND_IN_SPEECH + "train_clips, train_labels = fake_speech(240, 0)",
        ),
        (
            'test_clips, test_labels = asr.subset(*s.load_speech("../data/speech", "test"), TEST)',
            "test_clips, test_labels = fake_speech(240, 1)",
        ),
        ("SIZES = (100, 300, 1_000, 3_000, 10_000, 20_000)", "SIZES = (24, 48)"),
        ("SEEDS = (0, 1, 2)", "SEEDS = (0,)"),
        ("heard = asr.whisper_conditions(test_clips, CACHE)", STAND_IN_WHISPER),
    ],
    "28-search-then-read": [
        ("ids, titles, sentences, claims = rag.load_labelled(CACHE)", STAND_IN_RAG_DATA),
        ('encoder = se.load_encoder("BGE")', STAND_IN_RAG_MODELS),
        ("reranker = se.load_reranker()\nreaders = {name: rag.load_reader(name) for name in rag.READERS}", "pass"),
        ("TRAIN_CLAIMS = 250", "TRAIN_CLAIMS = 24"),
    ],
    "15-odd-row-out": [
        ("DATASETS = list(o.FILES)", STAND_IN_OUTLIERS),
        ("SEEDS = (0, 1, 2)", "SEEDS = (0,)"),
        ("regressor = o.load_regressor()", STAND_IN_TABPFN_REGRESSOR),
    ],
    "19-link-prediction": [
        ('features, labels, citations, split = graph.load_arxiv("../data/arxiv")', STAND_IN_ARXIV_LINKS),
        ("SEEDS = (0, 1, 2)", "SEEDS = (0,)"),
        ("TEST_POSITIVES = 3000", "TEST_POSITIVES = 100"),
        ("PARTNERS = 1000", "PARTNERS = 50"),
        ("STACK_EXAMPLES = 20_000", "STACK_EXAMPLES = 200"),
        ("walks_per_node=5, length=20", "walks_per_node=1, length=8"),
        ("AUTOENCODER_EPOCHS = 30", "AUTOENCODER_EPOCHS = 1"),
    ],
    "29-reading-receipts": [
        ('valid, test = rc.load_cord(CACHE, "validation"), rc.load_cord(CACHE, "test")', STAND_IN_RECEIPTS),
        (
            'tried = rc.tesseract_conditions(pictures, VALID_CACHE, ("as given",), SETTINGS)["as given"]',
            STAND_IN_RECEIPT_SETTINGS,
        ),
        (
            "words = rc.tesseract_conditions(images, CACHE)\ndonut = rc.donut_conditions(images, CACHE)",
            STAND_IN_RECEIPT_READERS,
        ),
    ],
    "33-distilling-a-language-model": [
        (
            'train = d.read_tokens(CACHE, "train", TEXT)',
            STAND_IN_DISTILL_TOKENS + 'train = d.read_tokens(CACHE, "train", TEXT)',
        ),
        ('"valid", 20_000', '"valid", 1_000'),
        ('"test", 64_000', '"test", 3_000'),
        ("TEXT, SMALL, MEDIUM = 4_000_000, 250_000, 1_000_000", "TEXT, SMALL, MEDIUM = 8_000, 2_000, 4_000"),
        ("STEPS, BATCH = 1500, 16", "STEPS, BATCH = 20, 4"),
        (
            'test_answers = d.ask_teacher("pythia-70m", test_windows, mapping, '
            'CACHE / "teacher-pythia-70m-test-64000")\n'
            'answers = d.ask_teacher("pythia-70m", d.windows_of(train[:MEDIUM]), mapping, '
            'CACHE / "teacher-pythia-70m-train-1000000")',
            STAND_IN_DISTILL_ANSWERS,
        ),
        (
            'runs = pd.DataFrame([json.loads(p.read_text()) for p in sorted(RUNS.glob("*.json"))])',
            STAND_IN_DISTILL_RUNS,
        ),
        ("teacher_model = d.load_teacher()", "teacher_model = lambda ids: ids.float().sum()"),
    ],
    "17-coldstart": [("results = c.run(FOLDER, print)", STAND_IN_COLDSTART)],
    "38-medical": [
        ("data = {name: m.prepare(FOLDER, name) for name in m.DATASETS}", STAND_IN_MEDICAL_DATA),
        (MEDICAL_RUNS, STAND_IN_MEDICAL_RUNS),
    ],
    "22-changepoint": [
        ("data = cp.load_tcpd(FOLDER)", STAND_IN_CHANGEPOINT_DATA),
        ("results = cp.load_results(FOLDER)", STAND_IN_CHANGEPOINT_RESULTS),
    ],
    "06-prognosis": [
        ('frame = p.load_support2("../data/prognosis")', STAND_IN_PROGNOSIS_DATA),
        ("SEEDS = range(10)", "SEEDS = range(2)"),
        (PROGNOSIS_RUNS, STAND_IN_PROGNOSIS_RUNS),
    ],
    "34-compression": [
        ("SIZES = (100_000, 1_000_000, 5_000_000)", "SIZES = (1_000, 5_000, 12_000)"),
        ("TEST_START = charlm.VALID_END", "TEST_START = 10_000"),
        ("SPEED_BYTES = 1_000_000", "SPEED_BYTES = 2_000"),
        ("SHOW_FROM = 1_000_000", "SHOW_FROM = 1_000"),
        ("7e90822eb8b1ee6fc904ec855a5ffdeb", "ENWIK_MD5"),
    ],
    "41-symbolic": [
        (SYMBOLIC_RUNS, STAND_IN_SYMBOLIC_RUNS),
    ],
    "40-molecules": [
        (MOLECULES_DATA, STAND_IN_MOLECULES_DATA + MOLECULES_DATA),
        ("tokeniser, molformer = m.load_molformer()", STAND_IN_MOLECULES_MODEL),
        (MOLECULES_RUNS, STAND_IN_MOLECULES_RUNS),
    ],
    "39-reading-dna": [
        (GENOME_LOAD, STAND_IN_GENOME_DATA + GENOME_LOAD),
        ('hyena = g.load_hyena("tiny")', STAND_IN_GENOME_MODEL),
        ('runs = pd.DataFrame([json.loads(p.read_text()) for p in sorted(RUNS.glob("*.json"))])', STAND_IN_GENOME_RUNS),
    ],
    "09-fairness-audit": [
        ('x, woman, y = fair.load("../data/acs", PLACE)', STAND_IN_FAIRNESS),
        ("SEEDS = (0, 1, 2, 3, 4)", "SEEDS = (0,)"),
        ("BANDS = (3, 5, 10, 20)", "BANDS = (5, 10)"),
    ],
}


def shorten(cells, shortcuts):
    """Apply a chapter's shortcuts to its code cells, and refuse one that matches nothing."""
    for long, short in shortcuts:
        matching = [c for c in cells if long in c.source]
        assert matching, f"no code cell holds {long!r}: update SHORTCUTS"
        for cell in matching:
            cell.source = cell.source.replace(long, short)


def test_every_chapter_has_its_shortcuts():
    assert set(SHORTCUTS) == {p.stem for p in CHAPTERS}


def test_shortcut_that_matches_nothing_is_refused():
    cell = nbformat.v4.new_code_cell("epochs=5")
    with pytest.raises(AssertionError, match="epochs=60"):
        shorten([cell], [("epochs=60", "epochs=1")])


@pytest.mark.notebooks
@pytest.mark.parametrize("name", SHORTCUTS)
def test_chapter_runs(sandbox, name):
    nb = nbformat.read(sandbox / "chapters" / f"{name}.ipynb", 4)
    stand_in = hashlib.md5((sandbox / "data/shakespeare.txt").read_bytes()).hexdigest()
    wikipedia = hashlib.md5((sandbox / "data/enwik8.zip").read_bytes()).hexdigest()
    shortcuts = [
        (long, short.replace("CORPUS_MD5", stand_in).replace("ENWIK_MD5", wikipedia)) for long, short in SHORTCUTS[name]
    ]
    shorten([c for c in nb.cells if c.cell_type == "code"], shortcuts)
    NotebookClient(nb, timeout=600, resources={"metadata": {"path": str(sandbox / "chapters")}}).execute()
