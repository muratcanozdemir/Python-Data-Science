"""The book's pages and the package agree: every chapter is registered, and every module sits in a subpackage."""

import re

from conftest import ROOT

CHAPTERS = sorted(p.name for p in (ROOT / "book/chapters").glob("*.ipynb"))


def test_every_chapter_is_in_the_table_of_contents():
    toc = (ROOT / "book/myst.yml").read_text()
    assert [c for c in CHAPTERS if f"chapters/{c}" not in toc] == []


def test_every_chapter_is_in_the_front_page_table():
    intro = (ROOT / "book/intro.md").read_text()
    assert [c for c in CHAPTERS if f"chapters/{c})" not in intro] == []


def test_no_chapter_is_registered_twice():
    toc = re.findall(r"chapters/(\S+\.ipynb)", (ROOT / "book/myst.yml").read_text())
    assert len(toc) == len(set(toc))


def test_included_source_files_exist():
    missing = []
    for notebook in (ROOT / "book/chapters").glob("*.ipynb"):
        for path in re.findall(r"literalinclude\} (\.\./\.\./\S+?)\\n", notebook.read_text()):
            if not (notebook.parent / path).resolve().exists():
                missing.append((notebook.name, path))
    assert missing == []


def test_modules_live_in_subpackages():
    assert [p.name for p in (ROOT / "src/pyds").glob("*.py") if p.name != "__init__.py"] == []
