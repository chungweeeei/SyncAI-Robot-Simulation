# The layers

What the sim is made of, one subpackage per layer, and what crosses between
them. The rule that organises it: **the voxel grid is the truth, MuJoCo is the
robot, the props and the feet's floor, the browser is the picture, and the
joints are commanded by a controller process** at the other end of the
robot's CAN buses, whose RL or MPC decides. The sim is the robot's hardware: it
decides no motion of its own.

```
   map/<name>/octomap.bt, map.pcd, poses.txt, the mapping bag
          │
          ▼
   world/        octomap -> VoxelGrid: the TRUTH for lidar rays, the ground
   (truth)       under the robot (numba)
          │
          ├──────────────► visuals/   tiles, the intensity shading, the
          │                (picture)  photo look — drawn by the host's
          │                           browser (viewer/), read by nothing
          │                           that senses or stands
          ▼
   terrains/     the feet's floor: measured heights, flights fitted as
                 staircases, a pool of voxel boxes moved under the robot
          │
          ▼
   scene/        one MjSpec: the robot (entity/), the collision plates for
                 props, the props, the terrain pool — cached as MJB; the site's
                 picture is NOT in it (contype / conaffinity table in scene.py)
          │
          ▼
   ┌─────────────────────────── MuJoCo ────────────────────────────┐
   │   mj_step on 1 ms steps, paced to the wall clock              │
   └───────────┬───────────────────────────────────────┬───────────┘
               │ reads                                 ▲ writes
               ▼                                       │
   sensor/                                       actuator/
     proprioception.py  the body IMU, q/dq/tau,    motors.py  JointCommand
                        the base's truth, foot               (q_des dq_des kp
                        contacts: one float32                kd tau_ff) ->
                        record per step; posture;            tau = kp(q_des-q)
                        the trunk's contact                  + kd(dq_des-dq)
     lidar.py           the MID360's pattern cast            + tau_ff, clamped
                        on world/ (never mj_multiRay)        (J60 envelope or
               │                                             the URDF effort)
               │                                       ▲
               ▼                                       │ JointCommand
   locomotion/hardware_link.py   every step's record out, the controller's
                     command in with `joint_link: udp` (the stand-in; the
                     robot's controllers come in over CAN, below)
               │
   locomotion/can_link.py   `joint_link: can`: the same joints as J60 motors on
                     four SocketCAN buses, one per leg, as on the robot — the
                     controller's REAL hardware layer runs against this; the
                     record above still goes out (IMU, truth, contacts)
               │
   sensor/imu_serial.py   `imu_link: serial`: the body IMU as the robot's
                     Yesense, frames streamed on a pseudo-terminal
   sensor/bms_link.py     `bms_link: can`: the pack's BMS on can0, asked and
                     answering; the charge falls with what the joints draw
   sensor/livox_link.py   `lidar_link: livox`: each scan and the lidar's IMU as
                     a MID360 sends them, to the workspace's Livox driver
               │
   driver/udp_driver.py   the bench's MODE / AXES lines to the
                     controller's command port as ASCII
               │
   envs/simulator.py   the composition root: one tick, scan, spawn, teleport
               │
       ┌───────┴────────┐
   __main__.py       viewer/web_view.py + teleport.py
   (the main loop:   (the browser; the panel's teleport)
    wall clock, the
    links)
```

## One physics tick

```
terrain patch moved if due
-> JointCommand = link.poll(sim_time)       the controller's newest, or damping
                or can.poll(sim_time, sensors)   joint_link can: the frames that came
                                                 in are answered, each motor's command
                                                 (or none: disabled, timed out) returned
-> motors.apply(JointCommand)
-> props walked -> mj_step -> sim_time += dt
-> sensors.read(epoch + sim_time); link.send(sensors)
-> imu_serial.tick, bms.tick                imu_link serial / bms_link can: a frame
                                            when one is due, the BMS's requests answered
-> the lidar pose recorded -> state read back (posture, collisions, falls)
```

The 55-float record is built in place and sent as one datagram per step.
cmd_vel never reaches the body: it goes to the controller (its own
`syncai_ctl`, or the bench's AXES through driver/udp_driver.py), which turns
it into joint commands.

Everything the sim tells the outside goes over UDP (the state datagram, the
Livox protocol) or, as the robot's own devices, SocketCAN (`joint_link: can`,
`bms_link: can`) and a serial port (`imu_link: serial`).

## What a controller needs from the sim

One state datagram per physics step, one command back: the fields, their order and
why each is there are the docstring of `locomotion/hardware_link.py`, checked byte
for byte by `tests/test_hardware_link.py`.

Two things the link does that a motor driver would not: a **watchdog**
(100 ms without a command → damping, kp 0 / kd 2, logged once), so a dead
controller does not leave its last torque on the joints; and a **short
catch-up burst** (`max_catch_up_s`, 8 ms), so a late loop does not
flood the controller with states.

The robot's controllers drive the joints over CAN, so this link's command half
has no user but the stand-in; its state datagram is what the benches read. How to
run either is in README, "Running".

Measured with g2-device-control's PPO policy (2026-11-15), the policy's doing and
not the sim's: turning in place drifts, 0.32-0.38 m after 180 deg to the left and
0.15-0.21 m to the right, so the robot ends away from a goal that ends in a turn.
