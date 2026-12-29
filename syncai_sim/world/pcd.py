"""Reading `map/<name>/map.pcd`, the point cloud the map was built from."""

from __future__ import annotations

import numpy as np


def read_pcd(path: str, intensity: bool = False):
    """(N, 3) float32 xyz of a binary PCD with float32 x y z first (Point-LIO /
    clean_map's); with `intensity`, also its (N,) intensity field (zeros if none)."""
    with open(path, "rb") as f:
        hdr: dict[str, list[str]] = {}
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: no DATA line")
            parts = line.decode("ascii", "replace").split()
            if not parts or parts[0].startswith("#"):
                continue
            hdr[parts[0]] = parts[1:]
            if parts[0] == "DATA":
                break
        fields = hdr["FIELDS"]
        if hdr["DATA"][0] != "binary" or fields[:3] != ["x", "y", "z"] \
                or any(t != "F" for t in hdr["TYPE"]) or any(s != "4" for s in hdr["SIZE"]):
            raise ValueError(f"{path}: expected binary float32 fields x y z ..., got "
                             f"{hdr['DATA']} {fields} {hdr['TYPE']} {hdr['SIZE']}")
        n = int(hdr["POINTS"][0])
        data = np.fromfile(f, dtype=np.float32, count=n * len(fields)).reshape(n, -1)
    if not intensity:
        return data[:, :3]
    i = data[:, fields.index("intensity")] if "intensity" in fields else np.zeros(n, np.float32)
    return data[:, :3], i
