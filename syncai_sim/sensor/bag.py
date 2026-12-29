"""A rosbag2 sqlite file read by hand, no ROS on the path: its messages, and a
cursor over one CDR blob. livox_bag.py reads the lidar's messages with it,
visuals/bag_camera.py the camera's, on the Mac as well as in the container.

rosbag2's sqlite3 storage is one table of CDR blobs. CDR here is XCDR1, little
endian: a 4-byte encapsulation header, then every primitive aligned to its own
size counted from the end of that header; a string is its uint32 length
including the NUL, then the bytes; a sequence its uint32 count, then the
elements.
"""

from __future__ import annotations

import glob
import os
import re
import sqlite3
import struct

import numpy as np


def bag_files(bag: str) -> list[str]:
    """The .db3 files of a rosbag2 directory in recording order (or the one
    file given). The compressed copies (.db3.zstd) are not read: `zstd -d`
    them first, as rosbag2 would."""
    if os.path.isfile(bag):
        return [bag]
    files = glob.glob(os.path.join(bag, "*.db3"))
    if not files:
        raise FileNotFoundError(f"no .db3 under {bag} (only .zstd? decompress them first)")

    def key(p):
        m = re.search(r"_(\d+)\.db3$", p)
        return int(m.group(1)) if m else 0
    return sorted(files, key=key)


def iter_messages(bag: str, topic: str):
    """Yield (bag timestamp ns, blob) of `topic` in time order over the bag's files."""
    for path in bag_files(bag):
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            row = con.execute("SELECT id FROM topics WHERE name = ?", (topic,)).fetchone()
            if row is None:
                continue
            cur = con.execute("SELECT timestamp, data FROM messages WHERE topic_id = ? "
                              "ORDER BY timestamp", (row[0],))
            yield from cur
        finally:
            con.close()


class CdrReader:
    """A cursor over one CDR-serialised message."""

    def __init__(self, blob: bytes):
        self.b = bytes(blob)
        self.off = 4  # past the encapsulation header; alignment counts from here

    def _align(self, n: int) -> None:
        self.off += (-(self.off - 4)) % n

    def _unpack(self, fmt: str, size: int):
        self._align(size)
        v = struct.unpack_from("<" + fmt, self.b, self.off)[0]
        self.off += size
        return v

    def u8(self) -> int:
        return self._unpack("B", 1)

    def u32(self) -> int:
        return self._unpack("I", 4)

    def u64(self) -> int:
        return self._unpack("Q", 8)

    def i32(self) -> int:
        return self._unpack("i", 4)

    def f64(self) -> float:
        return self._unpack("d", 8)

    def f64s(self, n: int) -> np.ndarray:
        self._align(8)
        v = np.frombuffer(self.b, dtype="<f8", count=n, offset=self.off)
        self.off += 8 * n
        return v.astype(np.float64)

    def string(self) -> str:
        n = self.u32()
        s = self.b[self.off:self.off + max(n - 1, 0)].decode()
        self.off += n
        return s

    def raw(self, n: int) -> bytes:
        v = self.b[self.off:self.off + n]
        self.off += n
        return v

    def header(self) -> tuple[float, str]:
        """std_msgs/Header -> (stamp in seconds, frame_id)."""
        sec, nsec = self.i32(), self.u32()
        return sec + nsec * 1e-9, self.string()
