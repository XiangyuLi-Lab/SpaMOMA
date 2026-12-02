"""Cache the dataset-local RoMa inference experts by weight and device identity."""

import json
from collections import OrderedDict
from pathlib import Path

import torch

from .get_matcher import Roma

_MATCHER_CACHE = OrderedDict()


def clear_matcher_cache():
    _MATCHER_CACHE.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_cached_matcher(weights_path, conf, use_cache):
    path = Path(weights_path).expanduser().resolve()
    identity = (str(path), path.stat().st_mtime_ns, path.stat().st_size)
    options = {
        k: v
        for k, v in conf.items()
        if k not in ("seed", "max_keypoints", "match_threshold")
    }
    dino = options.get("dinov2_path")
    if dino and Path(dino).is_file():
        st = Path(dino).stat()
        options["dinov2_identity"] = (st.st_size, st.st_mtime_ns)
    device = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"
    cache_key = (identity, json.dumps(options, sort_keys=True, default=str), device)
    if use_cache and cache_key in _MATCHER_CACHE:
        matcher = _MATCHER_CACHE.pop(cache_key)
        _MATCHER_CACHE[cache_key] = matcher
        matcher.conf.update(conf)
        return matcher
    matcher = Roma(conf=conf, weights_path=str(path))
    if use_cache:
        _MATCHER_CACHE[cache_key] = matcher
        while len(_MATCHER_CACHE) > 2:
            _MATCHER_CACHE.popitem(last=False)
    return matcher
