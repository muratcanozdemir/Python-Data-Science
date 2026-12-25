"""Download public datasets once, and refuse files that are not what was published."""

import hashlib
import shutil
import ssl
import urllib.request
from pathlib import Path


def tls_context():
    """Certificate checks against Mozilla's list of authorities (the `certifi` package) when it is installed.

    Some data servers (GroupLens) send a certificate chain that the list of authorities on a laptop may not complete;
    this list does. Verification stays on either way.
    """
    try:
        import certifi
    except ImportError:
        return None
    return ssl.create_default_context(cafile=certifi.where())


def fetch(url, path, md5):
    path = Path(path)
    if not path.exists():
        partial = path.with_name(path.name + ".part")
        with urllib.request.urlopen(url, context=tls_context()) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        partial.replace(path)
    if hashlib.md5(path.read_bytes()).hexdigest() != md5:
        raise ValueError(f"{path} is not the published file")
    return path
