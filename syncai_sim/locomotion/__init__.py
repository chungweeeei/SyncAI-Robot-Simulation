"""The joints handed to a controller process: J60 motors on four SocketCAN
buses (`can_link.py`), or the hardware link's datagrams (`hardware_link.py`).
The sim decides no joint command of its own; the controller (RL or MPC) is the
other end, and the motors are `actuator/`."""
