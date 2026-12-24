"""Resolve a model reference to a local ``.onnx`` file path.

Resolution rules used by the engine adapters:

1. an explicit local ``.onnx`` path (used as-is);
2. an ``http(s)://`` URL (downloaded once and cached);
3. a ``(hf_repo, filename)`` pair -> HuggingFace download pinned by revision.

Downloads are cached under ``$XDG_DATA_HOME/audiosronnx``
(``~/.local/share/audiosronnx``).
"""
from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from typing import Optional


#: seconds without data after which a URL download fails
TIMEOUT = 60


def xdg_data_home() -> str:
    return os.environ.get("XDG_DATA_HOME") or os.path.join(
        os.path.expanduser("~"), ".local", "share"
    )


def get_cache_dir(cache_dir: Optional[str] = None) -> str:
    path = cache_dir or os.path.join(xdg_data_home(), "audiosronnx")
    os.makedirs(path, exist_ok=True)
    return path


def is_onnx_path(name: str) -> bool:
    return name.lower().endswith(".onnx")


def is_url(name: str) -> bool:
    return name.startswith("http://") or name.startswith("https://")


def download_url(url: str, cache_dir: Optional[str] = None) -> str:
    """Download an ONNX file from a URL into the cache (skipped if a non-empty copy is there)."""
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]
    folder = os.path.join(get_cache_dir(cache_dir), "url", digest)
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, os.path.basename(url.split("?")[0]) or "model.onnx")
    if not os.path.isfile(dest) or os.path.getsize(dest) == 0:
        import urllib.request

        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            partial = os.path.join(tmp, "partial")
            with urllib.request.urlopen(url, timeout=TIMEOUT) as resp, open(partial, "wb") as f:
                shutil.copyfileobj(resp, f)
                # http.client reports no error when the server closes the connection too early
                expected = resp.headers.get("Content-Length")
                if expected is not None and f.tell() != int(expected):
                    raise ConnectionError(f"{url} sent {f.tell()} of {expected} bytes")
                if f.tell() == 0:
                    raise ConnectionError(f"{url} sent an empty body")
            os.replace(partial, dest)
    return dest


def _repair_blob_link(pointer: str, store: str) -> None:
    """Make the snapshot link ``pointer`` resolve, if only a link into ``store`` is broken.

    huggingface_hub links ``blobs/<etag>`` of a repo to the shared ``store`` by a path
    relative to the repo folder as named. When that folder is a symlink, the system follows
    the link from the target of the folder, where the file is not. A copy takes its place.
    """
    if os.path.exists(pointer) or not os.path.islink(pointer):
        return
    blob = os.path.normpath(os.path.join(os.path.dirname(pointer), os.readlink(pointer)))
    if os.path.exists(blob) or not os.path.islink(blob):
        return
    source = os.path.normpath(os.path.join(os.path.dirname(blob), os.readlink(blob)))
    if not os.path.realpath(source).startswith(os.path.realpath(store) + os.sep):
        return
    if os.path.isfile(source):
        with tempfile.TemporaryDirectory(dir=os.path.dirname(blob)) as tmp:
            copy = os.path.join(tmp, "blob")
            shutil.copy(source, copy)
            os.replace(copy, blob)


def hf_download(
    repo: str,
    filename: str,
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> str:
    """Download ``filename`` from a HuggingFace repo, cached and pinned by revision."""
    from huggingface_hub import hf_hub_download

    hf_cache = os.path.join(get_cache_dir(cache_dir), "hf")
    folder = os.path.join(hf_cache, "models--" + repo.replace("/", "--"))
    store = os.path.join(hf_cache, "blobs")
    # offline, the hub does not return a file behind a broken link: repair before the call too
    try:
        commit = revision or "main"
        ref = os.path.join(folder, "refs", commit)
        if os.path.isfile(ref):
            with open(ref) as f:
                commit = f.read().strip()
        _repair_blob_link(os.path.join(folder, "snapshots", commit, *filename.split("/")), store)
    except OSError:
        pass  # another process repaired it, or the folder is read-only: the hub decides
    path = hf_hub_download(repo_id=repo, filename=filename, revision=revision, cache_dir=hf_cache)
    try:
        _repair_blob_link(path, store)
    except OSError:
        if not os.path.exists(path):
            raise
    return path


def resolve(
    ref: str,
    *,
    hf_repo: Optional[str] = None,
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> str:
    """Resolve ``ref`` (a local path, a URL, or a filename within ``hf_repo``).

    When ``ref`` is a plain filename and ``hf_repo`` is given, the file is fetched
    from HuggingFace. A local ``.onnx`` path or an ``http(s)://`` URL is used directly.
    """
    if is_url(ref):
        return download_url(ref, cache_dir)
    if is_onnx_path(ref) and os.path.isfile(ref):
        return ref
    if hf_repo:
        return hf_download(hf_repo, ref, revision, cache_dir)
    if os.path.isfile(ref):
        return ref
    raise FileNotFoundError(
        f"cannot resolve model reference {ref!r} (no local file, URL, or hf_repo)"
    )
