import io
import json
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image, ImageDraw, ImageFont

from pyds.vision import receipts as r

MARKUP = json.dumps(
    {
        "gt_parse": {
            "menu": [
                {"nm": "Iced Tea", "cnt": "2", "price": "20.000"},
                {"nm": "Rice", "cnt": "1", "price": "15.000"},
            ],
            "sub_total": {"subtotal_price": "35.000", "tax_price": "3.500"},
            "total": {"total_price": "38.500"},
        },
        "valid_line": [{"words": [{"text": "Iced"}, {"text": "Tea"}]}, {"words": [{"text": "Total"}]}],
    }
)


def word(text, left, top, height=10):
    return (text, left, top, 5 * len(text), height)


def page(rows):
    """Words laid out one row to a line, as Tesseract would give them."""
    return [word(w, 10 + 40 * j, 20 * i) for i, row in enumerate(rows) for j, w in enumerate(row.split())]


def test_read_truth_takes_the_fields_and_a_single_item_given_as_a_dictionary():
    truth = r.read_truth(MARKUP)
    assert truth["total"] == "38.500" and truth["subtotal"] == "35.000" and truth["tax"] == "3.500"
    assert truth["items"] == [("Iced Tea", "2", "20.000"), ("Rice", "1", "15.000")]
    assert truth["words"] == ["Iced", "Tea", "Total"]
    single = json.dumps(
        {"gt_parse": {"menu": {"nm": "Tea", "price": "5"}, "total": {"total_price": ["5", "5"]}}, "valid_line": []}
    )
    parsed = r.read_truth(single)
    assert parsed["items"] == [("Tea", None, "5")] and parsed["total"] == "5" and parsed["subtotal"] is None


@pytest.mark.parametrize(
    "text, digits",
    [("60.000", "60000"), ("Rp 1.000,-", "1000"), ("5,455", "5455"), ("000", "0"), ("none", None), (None, None)],
)
def test_amount_keeps_the_digits(text, digits):
    assert r.amount(text) == digits


def test_rows_of_joins_words_that_share_a_height_and_orders_them_across():
    words = [word("Total", 10, 100), word("Tea", 10, 20), word("5.000", 80, 21), word("38.500", 90, 102)]
    assert r.rows_of(words) == ["Tea 5.000", "Total 38.500"]


def test_rules_read_the_price_after_each_name_and_skip_shares_and_counts():
    rows = [
        "Iced Tea 2 x 10.000 20.000",
        "Rice 15.000",
        "Subtotal 35.000",
        "Tax (10.0%) Rp 3.500",
        "Total Qty 3",
        "Total 38.500",
    ]
    found = r.read_rules(page(rows))
    assert found["subtotal"] == "35000" and found["tax"] == "3500" and found["total"] == "38500"
    assert [(n, p) for n, _, p in found["items"]] == [("Iced Tea", "20.000"), ("Rice", "15.000")]
    assert found["items"][0][1] is None  # the rules do not guess a count


def test_rules_count_a_leading_quantity_and_give_a_price_to_the_name_just_before_it():
    found = r.read_rules(page(["2 Rice 30.000", "Subtotal Total 30.000"]))
    assert found["items"][0][:2] == ("Rice", "2")
    assert found["subtotal"] is None and found["total"] == "30000"
    nothing = r.read_rules(page(["hello world"]))
    assert nothing == {"total": None, "subtotal": None, "tax": None, "items": []}


def test_rules_keep_the_last_total_unless_told_otherwise():
    rows = ["Total 10.000", "Total 12.000"]
    assert r.read_rules(page(rows))["total"] == "12000"
    assert r.read_rules(page(rows), last=False)["total"] == "10000"


def test_combine_fills_a_gap_from_a_later_reading_and_takes_the_longer_item_list():
    one = page(["Rice 15.000", "Total 15.000"])
    two = page(["Rice 15.000", "Tea 5.000", "Subtotal 20.000", "Total 20.000"])
    both = r.combine([one, two])
    assert both["total"] == "15000" and both["subtotal"] == "20000" and len(both["items"]) == 2


def test_from_donut_reads_lists_dictionaries_and_nonsense():
    parsed = {
        "menu": [{"nm": "Tea", "cnt": "1", "price": "5.000"}, {"cnt": "2"}],
        "sub_total": {"subtotal_price": "5.000", "tax_price": "500"},
        "total": [{"total_price": "5.500"}],
    }
    out = r.from_donut(parsed)
    assert out == {"total": "5.500", "subtotal": "5.000", "tax": "500", "items": [("Tea", "1", "5.000")]}
    assert r.from_donut({"menu": {"nm": "A", "price": "1"}})["items"] == [("A", None, "1")]
    assert r.from_donut({"menu": "text", "total": "x"}) == {"total": None, "subtotal": None, "tax": None, "items": []}


def test_score_counts_fields_and_items_and_leaves_out_what_the_markup_lacks():
    truth = r.read_truth(MARKUP)
    found = {
        "total": "38500",
        "subtotal": "36.000",
        "tax": None,
        "items": [("iced tea", "2", "20.000"), ("Fries", None, "15.000"), ("x", None, "")],
    }
    scores = r.score(truth, found)
    assert (scores["total"], scores["subtotal"], scores["tax"]) == (1.0, 0.0, 0.0)
    assert (scores["named"], scores["priced"], scores["found"], scores["real"]) == (1, 2, 2, 2)
    bare = r.score({"total": "5", "subtotal": None, "tax": None, "items": []}, found)
    assert bare["subtotal"] is None and bare["real"] == 0


def test_word_recall_counts_each_word_once_ignoring_case_and_marks():
    assert r.word_recall(["Iced", "Tea", "Tea"], [word("iced", 0, 0), word("TEA,", 0, 0)]) == pytest.approx(2 / 3)
    assert r.word_recall([], []) == 0


def test_summarise_gives_the_share_right_with_an_interval_around_it():
    perfect = {"total": 1.0, "subtotal": None, "tax": 0.0, "named": 2, "priced": 2, "found": 2, "real": 2}
    miss = {"total": 0.0, "subtotal": None, "tax": 0.0, "named": 0, "priced": 1, "found": 2, "real": 2}
    summary = r.summarise([perfect, miss] * 10, draws=200)
    value, low, high = summary["total"]
    assert value == 0.5 and low <= 0.5 <= high and low < high
    assert summary["tax"] == (0.0, 0.0, 0.0)
    assert np.isnan(summary["subtotal"][0])
    assert summary["items named and priced"][0] == 0.5 and summary["items priced"][0] == 0.75


def test_degrade_hurts_the_picture_and_refuses_what_it_does_not_know():
    image = Image.new("RGB", (80, 120), (200, 200, 200))
    assert r.degrade(image, "as given") is image
    assert r.degrade(image, "half size").size == (40, 60)
    assert r.degrade(image, "blurred").size == (80, 120)
    assert r.degrade(image, "tilted 5 degrees").size[0] > 80
    with pytest.raises(ValueError):
        r.degrade(image, "upside down")


def test_tesseract_words_parses_its_table_and_scales_the_boxes_back(monkeypatch):
    table = (
        "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
        '4\t1\t1\t1\t1\t0\t0\t0\t10\t10\t-1\t\n5\t1\t1\t1\t1\t1\t20\t40\t60\t10\t90\t"Total"\n'
        "5\t1\t1\t1\t1\t2\t100\t40\t60\t10\t90\t \n"
    )
    seen = {}

    def fake(command, **kwargs):
        seen["command"] = command
        seen["image"] = Image.open(io.BytesIO(kwargs["input"])).size
        return subprocess.CompletedProcess(command, 0, stdout=table.encode())

    monkeypatch.setattr(r.subprocess, "run", fake)
    words = r.tesseract_words(Image.new("RGB", (100, 200)), psm=4, widen=0.5, grey=True)
    assert seen["command"][:3] == ["tesseract", "stdin", "stdout"] and "4" in seen["command"]
    assert seen["image"] == (50, 100)
    assert words == [('"Total"', 40, 80, 120, 20)]


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="the Tesseract program is not installed")
def test_tesseract_reads_printed_words():
    image = Image.new("RGB", (500, 120), "white")
    ImageDraw.Draw(image).text((20, 30), "TOTAL 38.500", fill="black", font=ImageFont.load_default(size=48))
    assert r.read_rules(r.tesseract_words(image))["total"] == "38500"


def test_load_cord_reads_the_table_after_checking_the_file(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    Image.new("RGB", (30, 40), "white").save(buffer, format="PNG")
    table = pd.DataFrame({"image": [{"bytes": buffer.getvalue()}], "ground_truth": [MARKUP]})
    table.to_parquet(tmp_path / "test.parquet")
    monkeypatch.setattr(r, "fetch", lambda url, path, md5: path)
    receipts = r.load_cord(tmp_path, "test")
    assert len(receipts) == 1 and receipts[0][0].size == (30, 40) and receipts[0][1]["total"] == "38.500"


def test_tesseract_conditions_keep_their_work_and_resume(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(r, "tesseract_words", lambda image, **kw: calls.append(kw) or [("a", 1, 2, 3, 4)])
    image = Image.new("RGB", (40, 40))
    first = r.tesseract_conditions([image], tmp_path, conditions=("as given", "half size"))
    assert first["half size"]["psm 6"] == [[["a", 1, 2, 3, 4]]] and len(calls) == 2 * len(r.READINGS)
    r.tesseract_conditions([image], tmp_path, conditions=("as given", "half size"))
    assert len(calls) == 2 * len(r.READINGS)


class FakeTokenizer:
    pad_token, eos_token, pad_token_id, eos_token_id = "<pad>", "</s>", 0, 1

    def __call__(self, text, **kwargs):
        return type("Encoded", (), {"input_ids": torch.tensor([[5]])})


class FakeProcessor:
    tokenizer = FakeTokenizer()

    def __call__(self, images, return_tensors):
        return type("Batch", (), {"pixel_values": torch.zeros(len(images), 3, 4, 4)})

    def batch_decode(self, out):
        return [f"<s_cord-v2><s_total>{int(row[0])}</s_total></s></pad>" for row in out]

    def token2json(self, text):
        if "7" in text:
            raise ValueError("broken tags")
        return {"text": text}


class FakeModel:
    decoder = type("Decoder", (), {"config": type("Config", (), {"max_position_embeddings": 8})()})()

    def generate(self, pixels, decoder_input_ids, **kwargs):
        assert kwargs["num_beams"] == 1 and kwargs["max_length"] == 8
        return decoder_input_ids * (7 if pixels.sum() < 0 else 3)


def test_donut_read_decodes_each_picture_and_calls_an_unreadable_one_empty(capsys):
    images = [Image.new("RGB", (4, 4))] * 3
    parsed, seconds = r.donut_read(FakeProcessor(), FakeModel(), images, batch=2, log_every=1, tag="x")
    assert [list(p) for p in parsed] == [["text"]] * 3 and "<s_total>5" not in parsed[0]["text"]
    assert len(seconds) == 3 and "donut x: 3/3" in capsys.readouterr().out


def test_donut_conditions_run_once_and_resume(tmp_path, monkeypatch):
    runs = []

    def fake_read(processor, model, images, batch, tag):
        runs.append(tag)
        return [{"total": {"total_price": "1"}}] * len(images), [0.5] * len(images)

    monkeypatch.setattr(r, "load_donut", lambda: (None, None))
    monkeypatch.setattr(r, "donut_read", fake_read)
    image = Image.new("RGB", (20, 20))
    out = r.donut_conditions([image], tmp_path, conditions=("as given", "tilted 5 degrees"))
    assert out["as given"] == ([{"total": {"total_price": "1"}}], [0.5]) and runs == ["as given", "tilted 5 degrees"]
    r.donut_conditions([image], tmp_path, conditions=("as given", "tilted 5 degrees"))
    assert len(runs) == 2
