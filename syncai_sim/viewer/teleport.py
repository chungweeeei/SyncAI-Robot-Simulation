"""The panel's teleport back to the spawn (web_view.py), queued from the
viewer's thread and applied on the main loop. The panel drives nothing else:
the controller has its own `syncai_ctl teleop`."""

from __future__ import annotations


class Teleport:
    def __init__(self, spawn):
        self.spawn = spawn  # x, y, z, yaw: where `home` puts the robot
        self._pending = []  # closures applied under the sim lock

    def home(self) -> None:
        """From the panel (any thread)."""
        x, y, z, yaw = self.spawn
        self._pending.append(lambda sim: sim.teleport(x, y, yaw, z))

    def apply(self, sim) -> None:
        """On the main loop, under the sim lock."""
        for fn in self._pending:
            fn(sim)
        self._pending.clear()
