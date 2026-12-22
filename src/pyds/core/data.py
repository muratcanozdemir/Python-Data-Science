"""Download public datasets once, and refuse files that are not what was published."""

import hashlib
import urllib.request
from pathlib import Path


def fetch(url, path, md5):
    path = Path(path)
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    if hashlib.md5(path.read_bytes()).hexdigest() != md5:
        raise ValueError(f"{path} is not the published file")
    return path
