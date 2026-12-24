"""Reading a receipt: an OCR engine with hand-written rules against a small vision-language model.

The data are the 200 validation and test receipts of CORD v2 (Park and others, 2019; Naver Clova, CC BY 4.0):
photographs of Indonesian shop receipts, each with the words, the total, the subtotal, the tax and the list of items
marked up by hand. The old way reads the words with Tesseract (Smith, 2007; Apache-2.0), cuts them into rows and
applies rules written on the validation half. The new way is Donut (Kim and others, 2022; MIT), 201 million
parameters, which looks at the picture and writes the answer as JSON, in the version its authors fine-tuned on the
CORD training half (naver-clova-ix/donut-base-finetuned-cord-v2). Neither saw the test half while it was built.
"""

import csv
import io
import json
import os
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter, ImageOps

from pyds.core.data import fetch

DATASET = (
    "https://huggingface.co/datasets/naver-clova-ix/cord-v2/resolve/7f0115a4b758a71d6473b8d085751692da2fef98/data/"
)
FILES = {
    "validation": ("validation-00000-of-00001-cc3c5779fe22e8ca.parquet", "356c7ded10b3a11e0bbdcc11f4a9a6f3"),
    "test": ("test-00000-of-00001-9c204eb3f4e11791.parquet", "31645b04ce64f2aa2b9cea69d80b4ea4"),
}
DONUT = "naver-clova-ix/donut-base-finetuned-cord-v2"
DONUT_REVISION = "8003d433113256b4ce3a0f5bf604b29ff78a7451"
CONDITIONS = ("as given", "blurred", "half size", "tilted 5 degrees")
READINGS = {"psm 6": dict(psm=6), "psm 6, half size": dict(psm=6, widen=0.5), "psm 6, grey": dict(psm=6, grey=True)}


def read_truth(ground_truth):
    """From one receipt's markup: its words, total, subtotal, tax and items ((name, count, price) as written)."""
    marked = json.loads(ground_truth)
    parse = marked["gt_parse"]
    menu = parse.get("menu", [])
    menu = [menu] if isinstance(menu, dict) else menu
    one = lambda value: value[0] if isinstance(value, list) and value else value  # noqa: E731
    return {
        "words": [w["text"] for line in marked["valid_line"] for w in line["words"]],
        "total": one(parse.get("total", {}).get("total_price")),
        "subtotal": one(parse.get("sub_total", {}).get("subtotal_price")),
        "tax": one(parse.get("sub_total", {}).get("tax_price")),
        "items": [(str(one(m.get("nm", ""))), one(m.get("cnt")), one(m.get("price"))) for m in menu if "nm" in m],
    }


def load_cord(folder, split):
    """Download once and check. Returns a list of (picture, truth) for "validation" (100 receipts) or "test" (100)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    name, md5 = FILES[split]
    table = pd.read_parquet(fetch(DATASET + name, folder / f"{split}.parquet", md5))
    return [
        (Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB"), read_truth(row["ground_truth"]))
        for _, row in table.iterrows()
    ]


def degrade(image, condition):
    """The picture as given, or hurt: blurred, shrunk to half the width and height, or turned 5 degrees."""
    if condition == "as given":
        return image
    if condition == "blurred":
        return image.filter(ImageFilter.GaussianBlur(0.004 * image.width))
    if condition == "half size":
        return image.resize((image.width // 2, image.height // 2), Image.Resampling.LANCZOS)
    if condition == "tilted 5 degrees":
        return image.rotate(5, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(255, 255, 255))
    raise ValueError(condition)


def tesseract_words(image, psm=6, widen=1.0, grey=False):
    """Run Tesseract on the picture. Returns [(text, left, top, width, height)] in the picture's own pixels.

    `psm` is its page segmentation mode (6: one block of text, 4: a column of lines of varying size, 11: sparse text),
    `widen` scales the picture before reading, and `grey` makes it grey with the contrast stretched.
    """
    work = image
    if grey:
        work = ImageOps.autocontrast(ImageOps.grayscale(work))
    if widen != 1.0:
        work = work.resize((round(work.width * widen), round(work.height * widen)), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    work.save(buffer, format="PNG")
    done = subprocess.run(
        ["tesseract", "stdin", "stdout", "--psm", str(psm), "tsv"],
        input=buffer.getvalue(),
        capture_output=True,
        env={**os.environ, "OMP_THREAD_LIMIT": "1"},
        check=True,
    )
    words = []
    for row in csv.DictReader(io.StringIO(done.stdout.decode()), delimiter="\t", quoting=csv.QUOTE_NONE):
        text = (row["text"] or "").strip()
        if row["level"] == "5" and text:
            words.append((text, *(round(int(row[k]) / widen) for k in ("left", "top", "width", "height"))))
    return words


def rows_of(words):
    """Cut words into the rows of the page: a word joins the row whose height it shares. Returns one string a row."""
    rows = []
    for word in sorted(words, key=lambda w: w[2] + w[4] / 2):
        middle = word[2] + word[4] / 2
        if rows and abs(middle - rows[-1]["middle"]) < 0.6 * rows[-1]["height"]:
            row = rows[-1]
            row["words"].append(word)
            row["middle"] = np.mean([w[2] + w[4] / 2 for w in row["words"]])
            row["height"] = np.median([w[4] for w in row["words"]])
        else:
            rows.append({"words": [word], "middle": middle, "height": word[4]})
    return [" ".join(w[0] for w in sorted(row["words"], key=lambda w: w[1])) for row in rows]


def amount(text):
    """The digits of a written price ("60.000", "5,455", "Rp 1.000,-") as one string, or None if it has none."""
    digits = re.sub(r"\D", "", str(text)) if text is not None else ""
    return digits.lstrip("0") or ("0" if digits else None)


PRICE = re.compile(r"-?\d[\d.,]*\d|\d")
SHARE = re.compile(r"\d[\d.,]*\s*%")
NAMES = re.compile(
    r"(?P<subtotal>sub\s*-?\s*tot\w*|subt\w*)"
    r"|(?P<tax>\btax\b|\bpb ?[1il]\b|\bppn\b|pajak|\bvat\b)"
    r"|(?P<total>\b(?:grand\s*)?total\b|\bamount due\b|\bamt\b)",
    re.I,
)
COUNTS = re.compile(r"\s*(qty|item|quantity|pcs|cnt)", re.I)


def read_rules(words, last=True):
    """The rules: a row that names the subtotal, the tax or the total gives the first price after the name. Items
    are the rows above the first of these that end in a price. Returns the total, subtotal, tax and items (name,
    count, price) in the form `truth` has, with None for what the rules did not find."""
    rows = rows_of(words)
    found = {"total": None, "subtotal": None, "tax": None}
    stop = len(rows)
    for number, row in enumerate(rows):
        row = SHARE.sub(lambda m: " " * len(m.group()), row)  # a share such as 10% is not a price
        hits = [m for m in NAMES.finditer(row) if not (m.lastgroup == "total" and COUNTS.match(row, m.end()))]
        for hit, following in zip(hits, [m.start() for m in hits[1:]] + [len(row)], strict=False):
            price = PRICE.search(row, hit.end(), following)
            if price is None:
                continue
            key = hit.lastgroup
            if found[key] is None or (key == "total" and last):
                found[key] = amount(price.group())
            stop = min(stop, number)
    items = []
    for row in rows[:stop]:
        prices = PRICE.findall(row)
        letters = re.sub(r"[^A-Za-z]", "", row)
        if not prices or len(letters) < 3 or not re.search(r"\d[.,]\d{3}\b|\d{4,}", prices[-1]):
            continue
        name = row[: row.rfind(prices[-1])]
        count = re.match(r"\s*(\d{1,2})\s*[xX]?\s+\D", name)
        name = re.sub(r"^\s*\d{1,2}\s*[xX]?\s+(?=\D)", "", name)
        name = re.sub(r"[\s@xX\d.,]+$", "", name).strip()
        if name:
            items.append((name, count.group(1) if count else None, prices[-1]))
    return found | {"items": items}


def combine(readings):
    """The rules applied to several readings of one picture: each field comes from the first reading that has it, and
    the items from the reading with the most."""
    first, *others = [read_rules(words) for words in readings]
    for other in others:
        for key in ("total", "subtotal", "tax"):
            first[key] = first[key] or other[key]
        if len(other["items"]) > len(first["items"]):
            first["items"] = other["items"]
    return first


def tesseract_conditions(images, cache, conditions=CONDITIONS, readings=READINGS):
    """For each condition, the words Tesseract finds in each picture under each reading, kept in `cache` (a folder) so
    a rerun resumes. Returns {condition: {reading: [words for each picture]}}."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    out = {}
    for condition in conditions:
        path = cache / f"tesseract-{condition.replace(' ', '-')}.json"
        if not path.exists():
            begun = time.time()
            work = [degrade(image, condition) for image in images]
            found = {name: [tesseract_words(w, **kw) for w in work] for name, kw in readings.items()}
            path.write_text(json.dumps(found))
            print(f"tesseract {condition}: {time.time() - begun:.0f} s", flush=True)
        out[condition] = json.loads(path.read_text())
    return out


def from_donut(parsed):
    """Donut's JSON in the form `truth` has."""

    def one(value):
        return value[0] if isinstance(value, list) and value else value

    def asdict(value):
        value = one(value)
        return value if isinstance(value, dict) else {}

    menu = parsed.get("menu", [])
    menu = [menu] if isinstance(menu, dict) else (menu if isinstance(menu, list) else [])
    return {
        "total": one(asdict(parsed.get("total")).get("total_price")),
        "subtotal": one(asdict(parsed.get("sub_total")).get("subtotal_price")),
        "tax": one(asdict(parsed.get("sub_total")).get("tax_price")),
        "items": [
            (str(one(m.get("nm", ""))), one(m.get("cnt")), one(m.get("price")))
            for m in menu
            if isinstance(m, dict) and "nm" in m
        ],
    }


def name_of(text):
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def overlap(truth, found):
    """How many of the items a reading names and prices as the markup does, and how many just price (as multisets)."""
    both = Counter((name_of(n), amount(p)) for n, _, p in found if amount(p))
    right = Counter((name_of(n), amount(p)) for n, _, p in truth if amount(p))
    price_found = Counter(amount(p) for _, _, p in found if amount(p))
    price_right = Counter(amount(p) for _, _, p in truth if amount(p))
    return sum((both & right).values()), sum((price_found & price_right).values())


def score(truth, found):
    """One receipt's counts: whether each of the three fields is right (None if the markup has none), and the items."""
    out = {}
    for key in ("total", "subtotal", "tax"):
        out[key] = None if amount(truth[key]) is None else float(amount(found[key]) == amount(truth[key]))
    named, priced = overlap(truth["items"], found["items"])
    out |= {
        "named": named,
        "priced": priced,
        "found": sum(1 for _, _, p in found["items"] if amount(p)),
        "real": sum(1 for _, _, p in truth["items"] if amount(p)),
    }
    return out


def word_recall(truth_words, words):
    """The share of the markup's words (as multisets of letters and digits) that the reader found."""
    real = Counter(name_of(w) for w in truth_words if name_of(w))
    got = Counter(name_of(w[0]) for w in words if name_of(w[0]))
    return sum((real & got).values()) / max(sum(real.values()), 1)


def summarise(scores, draws=2000, seed=0):
    """Fields right as a share of the receipts that have them; item F1 (naming and pricing, and pricing alone). Each
    comes with a 95% interval from resampling the receipts."""

    def measures(chosen):
        rows = [scores[i] for i in chosen]
        out = {}
        for key in ("total", "subtotal", "tax"):
            values = [r[key] for r in rows if r[key] is not None]
            out[key] = float(np.mean(values)) if values else np.nan
        found, real = sum(r["found"] for r in rows), sum(r["real"] for r in rows)
        for label, key in (("items named and priced", "named"), ("items priced", "priced")):
            hit = sum(r[key] for r in rows)
            out[label] = 2 * hit / (found + real) if found + real else np.nan
        return out

    rng = np.random.default_rng(seed)
    base = measures(range(len(scores)))
    boot = [measures(rng.integers(0, len(scores), len(scores))) for _ in range(draws)]
    return {
        k: (base[k], np.nanpercentile([b[k] for b in boot], 2.5), np.nanpercentile([b[k] for b in boot], 97.5))
        for k in base
    }


def load_donut():
    from transformers import DonutProcessor, VisionEncoderDecoderModel

    processor = DonutProcessor.from_pretrained(DONUT, revision=DONUT_REVISION)
    model = VisionEncoderDecoderModel.from_pretrained(DONUT, revision=DONUT_REVISION).eval()
    return processor, model


def donut_read(processor, model, images, batch=4, log_every=10, tag=""):
    """Donut's JSON for each picture, with the seconds each took. Greedy decoding, as its authors did."""
    import torch

    start = processor.tokenizer("<s_cord-v2>", add_special_tokens=False, return_tensors="pt").input_ids
    parsed, seconds, begun = [], [], time.time()
    for first in range(0, len(images), batch):
        chunk = images[first : first + batch]
        pixels = processor(chunk, return_tensors="pt").pixel_values
        tick = time.time()
        with torch.no_grad():
            out = model.generate(
                pixels,
                decoder_input_ids=start.repeat(len(chunk), 1),
                max_length=model.decoder.config.max_position_embeddings,
                pad_token_id=processor.tokenizer.pad_token_id,
                eos_token_id=processor.tokenizer.eos_token_id,
                use_cache=True,
                num_beams=1,
            )
        for text in processor.batch_decode(out):
            text = text.replace(processor.tokenizer.eos_token, "").replace(processor.tokenizer.pad_token, "")
            text = re.sub(r"<s_cord-v2>", "", text, count=1)
            try:
                parsed.append(processor.token2json(text))
            except Exception:  # a broken tag sequence is an unreadable receipt, not an error
                parsed.append({})
        seconds += [(time.time() - tick) / len(chunk)] * len(chunk)
        done = first + len(chunk)
        if done % log_every < batch or done == len(images):
            print(
                f"donut {tag}: {done}/{len(images)}, {time.time() - begun:.0f} s so far, "
                f"{(time.time() - begun) / done * (len(images) - done):.0f} s to go",
                flush=True,
            )
    return parsed, seconds


def donut_conditions(images, cache, conditions=CONDITIONS, batch=4):
    """For each condition, Donut's JSON and seconds a receipt for the pictures, kept in `cache` (a folder) so a rerun
    resumes. Returns {condition: (parsed, seconds)}."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    out, loaded = {}, None
    for condition in conditions:
        path = cache / f"donut-{condition.replace(' ', '-')}.json"
        if not path.exists():
            loaded = loaded or load_donut()
            parsed, seconds = donut_read(
                *loaded, [degrade(image, condition) for image in images], batch=batch, tag=condition
            )
            path.write_text(json.dumps({"parsed": parsed, "seconds": seconds}))
        saved = json.loads(path.read_text())
        out[condition] = (saved["parsed"], saved["seconds"])
    return out
