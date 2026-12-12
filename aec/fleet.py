"""Load opt-in endpoint configuration without probing or starting inference.

Usage in a future, explicitly started task:
    LeanRunner(load_endpoints(config_path), out_dir).run(jobs)

Each LeanRunner owns its own counters. A limit is not a cross-process quota or
a KV-memory guarantee. Existing three-endpoint jobs are deliberately unchanged.
"""
import json
from pathlib import Path
from urllib.parse import urlsplit

from .lean_runner import Endpoint


def load_endpoints(path: str | Path) -> list[Endpoint]:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    model = config.get("model")
    rows = config.get("endpoints")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("nonempty model alias required")
    if not isinstance(rows, list) or not rows:
        raise ValueError("nonempty endpoint list required")
    names, urls, result = set(), set(), []
    for row in rows:
        name, url, limit = row.get("name"), row.get("base_url"), row.get("limit")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("unique nonempty endpoint names required")
        if not isinstance(url, str):
            raise ValueError("endpoint URL must be text")
        url = url.rstrip("/")
        parts = urlsplit(url)
        if (parts.scheme not in ("http", "https") or not parts.hostname
                or parts.username or parts.password or parts.query or parts.fragment
                or parts.path or parts.port is None):
            raise ValueError("base URL must be scheme://host:port, without credentials")
        if url in urls:
            raise ValueError("duplicate endpoints would double-count admission")
        if type(limit) is not int or not 1 <= limit <= 128:
            raise ValueError("per-process endpoint limit must be an integer in 1..128")
        names.add(name)
        urls.add(url)
        result.append(Endpoint(url, model, limit))
    return result
