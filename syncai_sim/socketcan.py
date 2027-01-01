"""Raw SocketCAN: one frame's bytes and a bus's socket, for the two devices the
sim is on CAN (locomotion/can_link.py the motors, sensor/bms_link.py the BMS)."""

from __future__ import annotations

import errno
import socket
import struct

# struct can_frame: can_id, can_dlc, 3 pad bytes, 8 data bytes.
FRAME_FMT = "=IB3x8s"
FRAME_SIZE = struct.calcsize(FRAME_FMT)  # 16


def pack_frame(cid: int, data: bytes = b"") -> bytes:
    return struct.pack(FRAME_FMT, cid, len(data), data.ljust(8, b"\0"))


def unpack_frame(frame: bytes) -> tuple[int, bytes]:
    cid, dlc, data = struct.unpack(FRAME_FMT, frame[:FRAME_SIZE])
    return cid, data[:dlc]


def open_bus(ifname: str) -> socket.socket:
    """A non-blocking raw CAN socket on `ifname`."""
    if not hasattr(socket, "AF_CAN"):
        raise OSError(errno.EAFNOSUPPORT, "this platform has no SocketCAN (Linux only)")
    s = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
    try:
        s.bind((ifname,))
    except OSError:
        s.close()
        raise
    s.setblocking(False)
    return s


def open_buses(link: str, interfaces) -> list[socket.socket]:
    """`open_bus` on each interface, or the sim stops saying which `link`
    (joint_link, bms_link) wants what."""
    socks: list[socket.socket] = []
    try:
        for name in interfaces:
            socks.append(open_bus(name))
    except OSError as err:
        for s in socks:
            s.close()
        raise SystemExit(
            f"{link} can: cannot open {name}: {err}. The interface must exist where "
            f"the sim runs (scripts/vcan_up.sh makes it, again after a restart of "
            f"the machine or Docker's VM)") from err
    return socks
