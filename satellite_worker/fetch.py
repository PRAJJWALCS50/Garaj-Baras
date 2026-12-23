"""
Get one Meteosat-9 scene from the EUMETSAT Data Store and turn it into the two
channels we need on our North India grid.

    newest_product(time)  -> the scan nearest/just before `time`
    download_native()     -> the scene's .nat file (whole Earth disk, large)
    to_grid()             -> (t039, t108) float32 arrays on config.GRID
Login (EUMETSAT's current method, EUMDAC guide v6.1, Nov 2026): your EUMETSAT
User Portal username + password -> OAuth2 token. Environment variables:
    EUMETSAT_USERNAME / EUMETSAT_PASSWORD   (preferred; also EUMDAC_USER / EUMDAC_PW)
    EUMETSAT_KEY / EUMETSAT_SECRET          (legacy API key: search works, downloads may 403)
"""
import os
import shutil
import time
import zipfile
from http.client import IncompleteRead
from datetime import timedelta
from pathlib import Path

import numpy as np
import requests
from urllib3 import exceptions as ue

import config as C


def credentials_present():
    env = os.environ.get
    return bool((env("EUMETSAT_USERNAME") or env("EUMDAC_USER")) and (env("EUMETSAT_PASSWORD") or env("EUMDAC_PW"))) \
        or bool(env("EUMETSAT_KEY") and env("EUMETSAT_SECRET"))


def make_token():
    """OAuth2 token from username/password (current method), else legacy API key."""
    import eumdac
    env = os.environ.get
    user = env("EUMETSAT_USERNAME") or env("EUMDAC_USER")
    pw = env("EUMETSAT_PASSWORD") or env("EUMDAC_PW")
    oauth = getattr(getattr(eumdac, "token", None), "OAuth2Token", None)
    if user and pw and oauth is not None:
        tok = oauth()
        res = tok.set_credentials(eumdac.token.Creds(user=user, pw=pw))
        return res if res is not None else tok
    key, secret = env("EUMETSAT_KEY"), env("EUMETSAT_SECRET")
    if key and secret:
        return eumdac.AccessToken((key, secret))
    if user and pw:
        raise RuntimeError("installed eumdac has no OAuth2Token - run: pip install -U eumdac")
    raise RuntimeError("no EUMETSAT credentials (EUMETSAT_USERNAME/PASSWORD or EUMETSAT_KEY/SECRET)")


def collection():
    import eumdac
    return eumdac.DataStore(make_token()).get_collection(C.EUMETSAT_COLLECTION)


def _start(p):
    return p.sensing_start.replace(tzinfo=None)


def newest_product(coll, when, back_min=C.SEARCH_BACK_MIN):
    """Latest scan that started within `back_min` minutes before `when` (UTC)."""
    prods = list(coll.search(dtstart=when - timedelta(minutes=back_min), dtend=when))
    return max(prods, key=_start) if prods else None


def nearest_product(coll, when, window_min=12):
    """Scan nearest to `when` (for historical tests)."""
    prods = list(coll.search(dtstart=when - timedelta(minutes=window_min),
                             dtend=when + timedelta(minutes=window_min)))
    return min(prods, key=lambda p: abs((_start(p) - when).total_seconds())) if prods else None


def scan_time(product):
    return _start(product)


class IncompleteDownload(IOError):
    """A stream ended early or returned an invalid byte range."""


DOWNLOAD_ATTEMPTS = 3
DOWNLOAD_BACKOFF_S = 5
DOWNLOAD_CHUNK_BYTES = 1024 * 1024


def _causes(exc):
    while exc is not None:
        yield exc
        exc = exc.__cause__


def _http_status(exc):
    # EUMDAC wraps HTTPError in ProductError; do not retry bad credentials.
    for error in _causes(exc):
        response = getattr(error, "response", None)
        if response is not None:
            return getattr(response, "status_code", None)
        info = getattr(error, "extra_info", None) or {}
        if "status" in info:
            return info["status"]
    return None


def _retryable(exc):
    status = _http_status(exc)
    if status is not None:
        return status in (408, 429, 500, 502, 503, 504)
    transient = (
        IncompleteDownload, IncompleteRead, EOFError, ConnectionError, TimeoutError,
        ue.ProtocolError, ue.ReadTimeoutError, ue.ConnectTimeoutError, ue.IncompleteRead,
        requests.exceptions.ConnectionError, requests.exceptions.Timeout,
        requests.exceptions.ChunkedEncodingError, requests.exceptions.ContentDecodingError,
    )
    return any(isinstance(error, transient) for error in _causes(exc))


def _download(product, target: Path, entry=None):
    """Fetch a complete immutable scan, resuming an interrupted byte stream.

    EUMDAC's open(chunk=(start, end)) uses an HTTP Range request. Only append
    when the server returns the exact requested Content-Range; a server that
    ignores Range and responds 200 is treated as a fresh full download.
    A .part file can never be mistaken for a completed satellite scene.
    """
    partial = target.with_name(target.name + ".part")
    total = None
    partial.unlink(missing_ok=True)
    try:
        for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
            offset = partial.stat().st_size if partial.exists() else 0
            if total is None or not 0 < offset < total:
                offset = 0
                partial.unlink(missing_ok=True)
            kwargs = {"custom_headers": {"Accept-Encoding": "identity"}}
            if entry is not None:
                kwargs["entry"] = entry
            if offset:
                kwargs["chunk"] = (offset, total)
            try:
                with product.open(**kwargs) as src:
                    status = getattr(src, "status", 200)
                    headers = getattr(src, "headers", {})
                    identity = headers.get("Content-Encoding", "identity").lower() in ("", "identity")
                    if status == 206 and offset:
                        expected = f"bytes {offset}-{total - 1}/{total}"
                        if not identity or headers.get("Content-Range") != expected:
                            total = None  # next attempt must restart from zero
                            raise IncompleteDownload("invalid resume Content-Range")
                        mode = "ab"
                    elif status == 200:
                        # Range unsupported, or this is the first full request.
                        mode = "wb"
                        length = headers.get("Content-Length")
                        total = int(length) if identity and length and length.isdigit() else None
                    else:
                        total = None
                        raise IncompleteDownload(f"unexpected download status {status}")

                    with partial.open(mode) as dst:
                        shutil.copyfileobj(src, dst, length=DOWNLOAD_CHUNK_BYTES)
                    size = partial.stat().st_size
                    if size == 0 or (total is not None and size != total):
                        raise IncompleteDownload(f"received {size} of {total} bytes")
                partial.replace(target)
                return target
            except Exception as exc:
                # Some entry endpoints reject Range instead of ignoring it.
                restart = bool(offset and _http_status(exc) in (400, 416))
                if restart:
                    total = None
                if attempt == DOWNLOAD_ATTEMPTS or not (restart or _retryable(exc)):
                    raise
                saved = partial.stat().st_size if partial.exists() else 0
                print(f"[fog-worker] download attempt {attempt}/{DOWNLOAD_ATTEMPTS} "
                      f"failed ({type(exc).__name__}); {saved / 1e6:.1f} MB received, "
                      "retrying", flush=True)
                time.sleep(DOWNLOAD_BACKOFF_S * attempt)
    finally:
        partial.unlink(missing_ok=True)


def download_native(product, workdir: Path) -> Path:
    """Fetch only the .nat entry when the API allows it, else the zip."""
    try:
        nat = [e for e in product.entries if e.lower().endswith(".nat")]
    except Exception:
        nat = []
    if nat:
        return _download(product, workdir / Path(nat[0]).name, entry=nat[0])

    zpath = _download(product, workdir / "product.zip")
    # Extract only the wanted entry using its basename, not arbitrary paths.
    with zipfile.ZipFile(zpath) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".nat"))
        target = workdir / Path(name).name
        with z.open(name) as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=DOWNLOAD_CHUNK_BYTES)
    zpath.unlink()
    return target


def area_definition(grid=C.GRID):
    from pyresample import create_area_def
    from fogmask import grid_axes
    lats, lons = grid_axes(grid)
    h = grid["res"] / 2
    return create_area_def(
        "igp", {"proj": "longlat", "datum": "WGS84"},
        area_extent=[grid["lon_min"] - h, grid["lat_min"] - h, grid["lon_max"] + h, grid["lat_max"] + h],
        shape=(len(lats), len(lons)),
    )


def to_grid(nat_path: Path):
    """
    Our grid as a dict of float32 arrays:
      t039, t108, t120 : brightness temperature (K)
      vis06, nir16 : reflectance (satpy percent; fogmask converts) - daytime method
    """
    from satpy import Scene
    scn = Scene(filenames=[str(nat_path)], reader=C.SATPY_READER)
    names = {"t039": C.CH_039, "t108": C.CH_108, "t120": C.CH_120, "vis06": C.CH_VIS06, "nir16": C.CH_NIR16}
    scn.load(list(names.values()))
    res = scn.resample(area_definition(), resampler="nearest", radius_of_influence=C.RESAMPLE_RADIUS_M)
    return {k: np.asarray(res[ch].values, dtype=np.float32) for k, ch in names.items()}
