"""parquet caching keyed by a hash of the inputs (file size + mtime and the parameters that matter)."""
import hashlib
import json
from pathlib import Path

import polars as pl


def file_stamp(*paths):
    """size + mtime fingerprint of input files, used to invalidate caches."""
    return [[str(p), p.stat().st_size, p.stat().st_mtime_ns] for p in map(Path, paths)]


def cache_key(**payload):
    """short stable hash of a json-serialisable payload."""
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:12]


def cached_parquet(path, key, compute, force=False):
    """load a parquet cache when its stored key matches, otherwise compute, save and return it."""
    path, meta = Path(path), Path(path).with_suffix('.json')
    if not force and path.exists() and meta.exists() and json.loads(meta.read_text()).get('key') == key:
        return pl.read_parquet(path)
    table = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(path)
    meta.write_text(json.dumps({'key': key}))
    return table
