"""SyncAI robot simulation: the G23 in MuJoCo on a real site's voxels as the
robot's hardware and nothing more: its motors and BMS on SocketCAN, its body
IMU on a serial port, its MID360 on the Livox protocol, and a browser viewer.
See README.md and docs/architecture.md."""

import os

# The repository root: config/, cache/ and run/ hang off it.
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
