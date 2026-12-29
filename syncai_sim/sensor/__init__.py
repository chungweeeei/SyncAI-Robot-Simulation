"""What the robot measures, never what is drawn: the MID360's recorded pattern
fired against the voxel grid (`lidar.py`, `prop_rays.py`, `livox_bag.py`) and
sent as the lidar itself does (`livox_link.py`); the body's record
(`proprioception.py`) and the devices that report it, the IMU on its serial
port (`imu_serial.py`) and the battery's BMS on its CAN bus (`bms_link.py`).
`bag.py` reads the rosbag2 files the recordings come in."""
