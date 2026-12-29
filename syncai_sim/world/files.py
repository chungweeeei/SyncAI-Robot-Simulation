"""The files around a map: what it is called, its per-map YAML in config/, and
the .npz caches built from it."""

from __future__ import annotations

import os

import numpy as np


def map_name(map_dir: str) -> str:
    """map/<name>/ -> <name>: what its cache and its config files are named after."""
    return os.path.basename(os.path.normpath(map_dir))


def read_map_yaml(path: str) -> dict:
    """A per-map config file; {} when the map has none."""
    if not os.path.isfile(path):
        return {}
    import yaml

    with open(path) as f:
        return yaml.safe_load(f) or {}


def stamp(path: str) -> list[int]:
    """[size, mtime] of a file: what a cache built from it is keyed on."""
    st = os.stat(path)
    return [st.st_size, int(st.st_mtime)]


def save_npz(path: str, compress: bool = False, **arrays) -> None:
    """Written beside `path` and moved over it, so that a build cut short never
    leaves half a file to be loaded."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp.npz"
    (np.savez_compressed if compress else np.savez)(tmp, **arrays)
    os.replace(tmp, path)
