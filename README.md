# SyncAI-Robot-Simulation

A MuJoCo simulation of the SyncAI robot (the G23 quadruped) on a **real,
mapped site**. **The sim is the robot's hardware and nothing more**: it sends
out what the robot's sensors measure and applies the joint commands it is sent.
Turning a velocity into joint commands (RL or MPC) and the state machine around
it belong to the robot's controller, a process of its own. The sim talks to the
outside over **UDP, SocketCAN and a serial port only**; there is no ROS in it.

The site's `octomap.bt` (written by `syncai_mapping`'s `clean_map --octomap 1`)
becomes a voxel world; the G23, from the workspace's own URDF, stands on a patch
of those voxels on twelve motor-driven joints; a Livox MID360 is ray-cast
against the voxels at 10 Hz with the scan pattern recorded from the real one.
The picture is drawn by the host's browser: nothing renders in the container.

Started with no argument the sim is every one of the robot's links as the robot
has it, so the robot's controller and the workspace's nav stack connect to it
unchanged:

| link | parameter | what it is |
|---|---|---|
| the joints | `joint_link: can` | twelve J60 motors on `can1..can4`, one bus per leg ("The joints on CAN") |
| the body IMU | `imu_link: serial` | the robot's Yesense, streaming on a serial port ("The IMU and the BMS") |
| the battery | `bms_link: can` | the pack's BMS, answering on `can0` (same section) |
| the lidar | `lidar_link: livox` | a MID360 / MID360s on the Livox protocol ("The sim as the robot's lidar") |
| the state datagram | always | the body's whole record on UDP 30010 every physics step, with the base's truth and the foot contacts, which are on no bus: what a bench measures a controller against (`locomotion/hardware_link.py`) |

`-p joint_link:=udp` takes the joint commands on UDP 20001 in place of the CAN
buses, for a host with no CAN interfaces; only the stand-in controller of
`scripts/controller_bench.py` speaks it.

## Layout

One subpackage per layer; `docs/architecture.md` draws them and one physics tick.

```
Dockerfile, docker-compose.yml     one container on the host's network: Ubuntu 22.04 + MuJoCo + numba + viser
docker-compose.syncai-control.yml  laid over SyncAI-Robot-Control's own compose file: what differs for it on the sim
docker-compose.controller.yml      the same for g2-device-control
docker-compose.workspace.yml       the same for the workspace's robot container: its driver manager on SyncAI-Robot-Control's protocol
.env.example                       ROBOT_WS (the workspace checkout), the instance INI, what starts
config/
  instances/sim01.ini                the instance INI: the map, the spawn, the lidar's model and IP
  params/sim_params.yaml             every parameter, with why it is what it is; always loaded
  params/scenes/                     a profile per made site
  controller/syncai_control.toml     SyncAI-Robot-Control's config on the sim
  workspace/                         the robot container's instance INI and driver manager file on the sim
  maps/                              a file per map, by its name: ramps/ (sloping floors), stair_walks/ (stairs the mapping track never climbed), stair_shapes/ (stairs measured on site), friction/ (slippery floors), colour/ (what the camera saw per voxel; a README in it)
  lidar/                             the MID360's recorded pattern (a README in it)
syncai_sim/                        the package (python3 -m syncai_sim)
  __main__.py, config.py             the wall-clock main loop; the parameters and the INI
  world/                             octomap.bt -> the voxel grid, the truth for rays and ground (build, btree, voxel_grid, greedy_mesh, storeys; pcd and files: reading map.pcd, the caches)
  terrains/                          what the feet stand on: measured heights and fitted flights (surface_heights, stairs), friction zones, the boxes under the feet (terrain_patch)
  entity/robot.py                    the workspace's URDF -> MJCF; the body's physics knobs
  scene/scene.py                     robot + plates + props + terrain boxes in one MjSpec, cached
  sensor/                            what the robot measures (lidar, prop_rays, proprioception) and the devices that say it (livox_link, imu_serial, bms_link); bag, livox_bag: recordings
  actuator/motors.py                 the PD closed every step, the motor model
  locomotion/                        the joints' links: can_link, hardware_link; each with a stand-in controller
  driver/udp_driver.py               the bench's ASCII lines (MODE, AXES) to a controller
  envs/                              simulator (step, scan, spawn, teleport), placement, pacing
  viewer/, visuals/                  the browser viewer; the site's picture, read by nothing that senses or stands
scripts/
  sim_entry.sh, vcan_up.sh           the container's command; the vcan interfaces, made on the host
  controller_bench.py                the sim headless with a stand-in or beside a real controller: falls, posture, the links' counters
  spin_sleep.sh, spin_sleep.c        OrbStack only: a shim that ends a controller's sleeps on time
  make_scenes.py, blend_scene.py     test sites by script; a site from a Blender model
  lidar_pattern.py, colour_map.py    rebuild config/lidar's pattern and a config/maps/colour table from a bag
docs/architecture.md               the layers, one physics tick, what a controller needs from the sim
.claude/skills/                    MuJoCo references for Claude Code
tests/                             pytest; test_simulator_site runs the whole sim on the workspace's map/dp (skips without it)
cache/, scenes/, run/, log/        generated, gitignored: per-map builds, made sites, the IMU's link, bench reports
```

## Setup

The host needs Docker (Desktop or OrbStack on a Mac) and a checkout of the
workspace, for its maps (`map/<name>/`, each with an `octomap.bt`) and the
robot's URDF and meshes (`src/syncai_bringup`). Nothing in the workspace is
built, run or written.

```bash
cp .env.example .env            # ROBOT_WS = the workspace checkout (default: ../SyncAI-Robot-Workspace)
docker compose build
scripts/vcan_up.sh              # the robot's CAN interfaces, can0..can4; again after a restart of the machine / Docker's VM
docker compose up -d            # the sim + its viewer: http://localhost:8080
docker compose logs -f sim
docker compose exec sim bash    # cwd is the workspace root
```

The container is on the host's network, because the sim is the robot's devices
there. It needs the vcan interfaces (without them it stops at start and says
which one) and the lidar's IP as an address of the host ("The sim as the robot's
lidar" adds it on a Mac; `-p lidar_link:=none` runs without).

`.env` holds what starts: `SIM_ARGS` gives the sim arguments, `SIM_AUTOSTART=0`
starts nothing; the container stays up whatever the sim does.
`SIM_INSTANCE_INI` (default `config/instances/sim01.ini`) picks the map (`[map]
name`), the spawn (`[initial_pose]`; z is the ground's height, a hint for which
floor) and the lidar (`[sensor.lidar]`). It is a single-file mount: edit it in
place, do not rename over it.

## Running

Inside the container. The sim that came up with it holds the viewer's port, the
UDP ports and the CAN buses; to start another by hand, bring the container up
with `SIM_AUTOSTART=0`.

```bash
python3 -m syncai_sim                              # the robot
python3 -m syncai_sim --headless --seconds 30      # no viewer
python3 -m syncai_sim.world map/dp                 # (re)build a map's voxel world and print its stats
python3 -m pytest /home/syncrobotic/sim/tests
```

The first run on a map builds its caches (dp: the voxel world ~20 s, the floor's
heights ~10 s, the browser's tiles ~10 s behind the running sim); later starts
take about a second.

**Settings.** `config.PARAM_DEFAULTS`, then `config/params/sim_params.yaml`
(which documents every key), then each `--profile` in order, then `-p
key:=value`. The only other flags are `--headless` and `--seconds`.

**The viewer** (`viewer/web_view.py`, port `web_view_port`) sends the site and
the robot's meshes once and then only poses, 20 times a second. Left-drag
orbits, scroll zooms. The panel has the storey switch (auto: the robot's storey
and those below it), follow-robot, the site (voxels / mesh) and look (ramp /
photo) switches, the last scan, the boxes under the feet, the lidar map, the
status, and the teleport back to the spawn. It drives nothing.

**With no controller** the motors are never enabled and the robot lies down. The
bench runs the sim headless with a stand-in, or beside a controller that speaks
g2-device-control's ASCII lines:

```bash
B=/home/syncrobotic/sim/scripts/controller_bench.py
python3 $B --fake-controller --seconds 5                                                  # the stand-in on the CAN buses
python3 $B -p joint_link:=udp -p imu_link:=none -p bms_link:=none --fake-controller --seconds 5   # on UDP: no CAN interface needed
python3 $B --send "MODE Z" --axes 0.5 0 0 --seconds 15                                    # beside a controller
```

### The robot's controller in its own container

A controller runs from its own, unchanged compose file; what the sim makes
different for it is one file here, laid over that. Start the sim first: a
controller enables the motors once, at its start.

**SyncAI-Robot-Control**, the current one:

```bash
# on the host, from this directory
scripts/vcan_up.sh
docker compose up -d
control() { docker compose -f ../SyncAI-Robot-Control/docker-compose.yml -f docker-compose.syncai-control.yml "$@"; }
control up --build -d
control exec controller syncai_ctl stand-up
control exec controller syncai_ctl lma        # from standing, the MPC takes over
control exec controller syncai_ctl ppo        # or, from standing: the PPO policy, flat ground
control exec controller syncai_ctl himloco    # or HimLoco, stairs
control exec controller syncai_ctl teleop     # drive from the keyboard, Esc ends it
```

It takes its settings from one file, `config/controller/syncai_control.toml`
here. `syncai_ctl` also has `state`, `lie-down`, `damping`, `estop`,
`reset-safety`, `auto | stance | trot` (the MPC's gait) and `velocity VX VY WZ`.

The two policies' `.onnx` files are not in git: put them in SyncAI-Robot-Control's
`policy/` (its `policy/README.md` names them and their checksums). The settings
file here enables both, and the controller stops at its start when one is missing;
without them, delete `[controllers.ppo]` and `[controllers.himloco]` from it.

**g2-device-control**, the one before it, is started the same way with
`../g2-device-control/docker-compose.yml` and `docker-compose.controller.yml`,
and is driven by the ASCII lines (`MODE Z` stands, `AXES vx vy wz` walks).
Measured with it on OrbStack (2026-11-14): standing in RL in 2.0 s, 2.77 m in
8 s of `AXES 0.4 0 0`, 0 falls, no CAN timeout.

What either overlay settles:

* **The IMU's pseudo-terminal across containers.** A container has its own
  devpts, so both mount the host's `/dev/pts`, and the link to the terminal is
  written in this checkout's `run/`, which the controller's container mounts at
  `/run/syncai`. Docker's `devices:` cannot pass a pseudo-terminal through, so
  it is reset.
* **No homing** (`startup_homing = false`; `G2_SKIP_HOMING=1`). The sim's motors
  power up homed, and the model's stops are the URDF's limits, not the folded
  leg's: homing against them leaves every HipY 0.82 rad off (`can_link.py`).
* **The nav stack's addresses** (g2-device-control only). driver_manager sends
  to 192.168.1.120:50051 and listens on 192.168.1.103:50010; both must be
  addresses of the host, added as the lidar's is (below).
  SyncAI-Robot-Control's defaults are 127.0.0.1:50051 and 127.0.0.1:50010.
* **1 kHz on OrbStack.** Its VM wakes a sleeper on a 3 ms tick, so a controller's
  1 kHz loop runs at 334 Hz. `scripts/spin_sleep.sh` builds a shim into `run/`
  that spins the last 3.5 ms of every sleep; `SYNCAI_SPIN_SLEEP` (or
  `G2_SPIN_SLEEP`) `=/run/syncai/spin_sleep.so` before the controller's `docker
  compose` loads it: 997-999 Hz, for about 1.3 cores. Not needed on Linux.
* **The Mac must be idle, or the controller trips on stale sensors.** When
  macOS takes a vCPU away, the sim or the controller's IMU reader stalls, and
  past the controller's 50 ms sensor watchdog that is `ImuStale` (or
  `JointsStale`): Damping and the safety lock, a fall if it happens on a stair.
  Measured on an M1 Pro (6 P + 2 E), standing in PPO (2027-01-01): on 8 vCPUs
  7-8 trips in 240 s; on 6 (`orb config set cpu 6`, then `orb stop`; the vcan
  interfaces and loopback addresses go with the VM) 0 in 240 s on a quiet host,
  but 59 in 300 s with a compiler running on the host (load 14, sim and
  controller only) and 122 in 1200 s under the whole stack on a busy host.
  Fewer vCPUs than performance cores helps; it does not make it safe. Pinning
  the controller to one vCPU did not help (7 trips in 240 s).

### The joints on CAN

On the robot the controller reaches its motors over four CAN buses, one per
leg, three J60s on each, and commands them at 1 kHz. The sim is those
motors (`joint_link: can`; `locomotion/can_link.py` is the
specification): it answers on `can1..can4` with the J60's frames, so the
same hardware layer that drives the robot drives the sim, with what that
brings — the protocol's quantisation (a position command resolves 1.2 mrad;
a zero velocity command decodes to −2.4 mrad/s), feedback only when
commanded, motors that give no torque until they are enabled, a CAN timeout
per motor that disables it until its fault is cleared, and a leg that is
lost alone when its bus is.

| bus | leg | joints | motor ids |
|---|---|---|---|
| `can1` | HR | 9..11 | 2, 3, 4 = HipX, HipY, Knee |
| `can2` | FR | 3..5 | |
| `can3` | FL | 0..2 | |
| `can4` | HL | 6..8 | |

A motor's position is its own: zero at the homed pose (the leg folded
against its stops) and positive the way it is mounted, so `motor = sign x
(joint − home)`; the table of signs and homes is in the module, and
`StandInCanController` there is the whole mapping in one place. The IMU is
not on a CAN bus (a serial port on the robot: the next section), nor are
the base's truth or the foot contacts: the hardware link's state datagram
(30010) is still sent every step and carries them.

The interfaces are virtual (vcan) and must exist on the host the sim and
the controller share, both on the host's network:

```bash
scripts/vcan_up.sh                         # on the host: can0..can4 (a privileged container on a Mac); again after a VM restart
docker compose up -d
scripts/vcan_up.sh down                    # remove them
```

Checked on OrbStack (2026-11-13): the stand-in stands the robot on dp through
the four buses, 0 falls in 5 s. `ip link set can2 down` on the host is a leg
lost: its motors time out and disable themselves, and stay limp when the bus is
back until the controller clears the fault and enables them again.

vcan has no bitrate, arbitration or error frames; `can_delay_ms` and
`can_drop_rate` (one value per bus) put a bus's latency and losses back. Not
modelled: the order of the frames inside one 1 ms step, bus load, the motor's
bandwidth setting and its temperature. The frames and the timeout are the J60
manual's; the module's docstring lists the four things that are assumed.

### The IMU and the BMS

The robot's controller reads two more devices beside its motors, neither on
the legs' buses, and the sim is both:

* **`imu_link: serial`** — the body IMU is a Yesense unit on a UART
  (`/dev/ttyTHS1`, 115200 baud) that streams 49-byte frames of acceleration,
  angular rate and Euler angles. The sim opens a pseudo-terminal, links
  `imu_serial_port` (`run/syncai_imu` of this checkout) to it and writes
  the same frames from the body's record, 200 a second
  (`sensor/imu_serial.py` is the specification, byte-compatible with the
  controller's reader). The reader runs in the sim's container or in one
  that shares the host's `/dev/pts` and `run/` with it, as the controller's
  does (above); a real serial device named by `imu_serial_port` is written
  instead. A port nobody reads keeps no backlog: more than 50 ms of
  unread frames is dropped, as a UART would have lost them.
* **`bms_link: can`** — the battery's BMS (Foxlink Jeff-8S3P) is alone on
  `can0`, extended frames, and silent until asked: a frame with an item's
  id is answered with that item, `0x87` starts the cycle of all of them
  (cell voltages, temperatures, pack voltage, current, state, SOC / SOH)
  and `0x86` stops it (`sensor/bms_link.py`, from the vendor's protocol
  document). Behind the numbers is a small battery: the charge falls with
  the power the robot draws — an idle 40 W plus each joint's mechanical
  power and winding heat, the latter from the J60 manual's resistance and
  torque constants — so standing on dp reads about 4 A at 31.7 V.

Assumed, because nothing at hand says: the IMU's rate (200 Hz), the BMS cycle's
period (100 ms), the pack's capacity (15 Ah) and the idle draw. There is no
noise or bias on the IMU, no voltage sag and no thermal model, and the BMS never
trips.

### The sim as the robot's lidar

The sim answers the Livox driver as the robot's lidar does (`lidar_link:
livox`, the default): discovery on 56000, commands on 56100, points from 56300 and the
IMU from 56400, every packet in the SDK's own format (`sensor/livox_link.py`
documents the protocol and where each rule is in the vendored SDK). The
workspace's nav session runs unchanged against it — bringup's driver,
Point-LIO, the localizer, lio_bridge — and the robot's pose in the map, the
planner and anything built on them (the console's route preview, a goal)
follow the sim's body. Measured on dp (2026-11-05):
IMU at 199 Hz, Point-LIO at 9.8 Hz, `map -> base_link` within 4 cm of the
sim's pose.

The lidar's IP and model are the instance INI's `[sensor.lidar]` (the ones
bringup writes into the driver's JSON; `livox_lidar_ip` /
`livox_lidar_type` override them). The model matters: the JSON is keyed by
it, so a MID360 (dev_type 9) answering a driver configured for a MID360s
(35) is ignored without a word. Two addresses must exist on the host the
sim and the robot container share (both on host networking): the lidar's
IP, which the sim binds, and the driver's `host_ip` (bringup.yaml,
192.168.1.103), which the SDK binds and whose packets the SDK refuses to
take as a device's. On a Mac (OrbStack) neither is there; add them to the
VM's loopback, then restart the robot container so its driver can bind:

```bash
docker run --rm --net host --privileged alpine ip addr add 192.168.1.103/32 dev lo
docker run --rm --net host --privileged alpine ip addr add 192.168.1.172/32 dev lo
docker restart robot01
docker compose up -d
```

`[livox] found by the driver` and `[livox] configured: ...` in the sim's log
say the driver has taken it; the status line counts the packets. Time is
the device's own (PTP, `time_type` 1), the host's epoch clock tied to sim
time, because Point-LIO stamps the pose with it and lio_bridge stamps its
TF with the host's clock; a sim that falls behind the wall moves it forward
(`reanchors` in the status line), never back. The localizer starts from
its own last pose or the INI's `[initial_pose]`, which is where the sim
spawns the robot, so the two agree at the start.

### Test sites: level ground, ramps, a 15 cm stair, slippery floors, a course, all of them

`scripts/make_scenes.py` writes six sites as a mapped one is written
(`octomap.bt`, `map.pcd`, `poses.txt`) into `scenes/<name>/`, generated and
gitignored, and the files a mapped site keeps here (`config/maps/ramps/<name>.yaml`,
`config/maps/friction/<name>.yaml`, `config/maps/stair_walks/<name>.yaml` and
`config/maps/stair_shapes/<name>.yaml` for stairs15 and all) and
a profile per site (`config/params/scenes/<name>.yaml`: the map, the spawn).
The sim reads them like any map, so nothing in it knows they are made.

| site | what | spawn |
|---|---|---|
| `flat` | 20 x 8 m of level floor, walls round it, four pillars to the sides | (0, 0) facing +x |
| `slope` | four lanes side by side, 5 / 10 / 15 / 20 deg (y 3.6 / 1.2 / -1.2 / -3.6) up to a 0.5 m platform 2 m long and down again; walls between them | (0, 1.2), the 10 deg lane ahead |
| `stairs15` | six 0.15 m risers on 0.30 m treads (x 3.0 .. 4.5) up to a 0.9 m platform 3 m long, six down (x 7.5 .. 9.0), 1.6 m wide between walls | (0, 0) facing the stair |
| `friction` | level floor, four lanes side by side (y 3 / 1 / -1 / -3), each with a strip of sliding friction 0.6 / 0.4 / 0.2 / 0.1 from x 3 to 9 | (0, 1), the 0.4 lane ahead |
| `course` | one corridor along x: friction 0.4 (x 2 .. 5), friction 0.2 (x 5 .. 8), a 0.5 m hill at x 9.5 (10 deg up, 15 deg down), a second at x 17.5 (10 deg both ways) whose way up has friction 0.4 | (0, 0) facing +x |
| `all` | the five above as bays side by side, each as it is on its own, open onto a 6 m level apron (x -6 .. 0): from +y flat (y 10.3 .. 17.7), friction (2.0 .. 10.0), slope (-7.7 .. 1.7), stairs15 (-13.4 .. -8.0), course (-17.7 .. -13.7); a bay's y is its own scene's plus 14.0 / 6.0 / -3.0 / -10.7 / -15.7 | (-3, 0) on the apron, facing the slope's 5 deg lane |

A floor's friction is a file of boxes per map (`config/maps/friction/<map>.yaml`,
`terrains/friction.py`): inside one, the terrain boxes under the feet take its
sliding friction and decide the contact's (MuJoCo would otherwise take the
larger of floor and foot, and the feet's is 1.0); elsewhere, and on every map
without such a file, nothing changes. Another lane: `-p spawn:=[0,-3,0,0]`;
in `all`, the stair's foot: `-p spawn:=[1,-10.7,0,0]`.

```bash
python3 /home/syncrobotic/sim/scripts/make_scenes.py           # in the container, once (or after editing it)
python3 -m syncai_sim --profile /home/syncrobotic/sim/config/params/scenes/stairs15.yaml
SIM_ARGS="--profile /home/syncrobotic/sim/config/params/scenes/slope.yaml" docker compose up -d
```

Checked 2026-11-15: the stair is built as six risers of 0.150 m on 0.300 m
treads, and the feet's floor down each slope lane is 0.3-0.4 cm off the design
on average, at worst 0.7 / 1.2 / 1.8 / 2.2 cm on 5 / 10 / 15 / 20 deg, at the
kinks, which the ramps' smoothing rounds.
A ramp is still 0.1 m columns under the feet (`terrains/terrain_patch.py`):
risers of 0.1 tan(angle), 0.9 cm at 5 deg and 3.6 cm at 20 deg. Only the
sim knows these sites: the workspace's localizer has no map of them, so
drive with `syncai_ctl teleop`, not with goals.

### A site from a Blender model

`scripts/blend_scene.py`, run by Blender on the host, writes a modelled site
the way a mapped one is written, into `scenes/<name>/` (gitignored), plus
`site.glb`, the model as the viewer shows it, a file per storey (`site_1.glb`, ...;
`visual_mesh: mesh`; the panel's Site switch goes to the voxels and back). The
model's mesh is a picture only: the lidar, the ground and the contacts are the
0.1 m voxels sampled from it.
Its light is baked from the model's own lamps (Cycles, on the Mac's GPU), so it
looks as it does in Blender; glass, metal and what glows are lit by the viewer.
The profile (`config/params/scenes/<name>.yaml`) is written by hand.

Two sites are made so: `map_1221`, the building's 1F and 2F with the stairs
between them, and `dp_1f`, the older model of 1F alone.

```bash
b() { /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --disable-autoexec --python-exit-code 1 "$@"; }
# map_1221, on the host, ~12 min, from the USD gs_sdf exports (its materials are baked already; gs_sdf's
# restore/README.md). The numbers are a spot of open, level floor per storey (x y z), one over the other
b -P scripts/blend_scene.py -- --usd ../gs_sdf/blender/building_1221_c_usd/building_1221_c.usda \
    map_1221 0.2 2.9 0 0.2 2.9 5.45
SIM_ARGS="--profile /home/syncrobotic/sim/config/params/scenes/map_1221.yaml" docker compose up -d
```

It is named after the workspace's `map/map_1221`, the scan it was modelled from, but its
frame is the model's: 1F at 0, 2F at 5.45, the restaurant at -0.25. From the scan's frame
to it: turn 1.85 degrees about z, then up 0.553 m; the scan also has 2F 0.23 m too high and
the corridor to the restaurant turned 0.5 degrees (gs_sdf's `restore/frames.py`). So
waypoints, keepouts and an initial pose of `map/map_1221` do not apply as they are. The two
share `cache/map_1221` and `config/maps/*/map_1221.yaml`, whose stair walks are in the
model's frame: move them aside to run the sim on the scan itself. Checked 2027-01-01: 4.1 M voxels; from the
spawn the floor is one piece, 1F with the restaurant and the cafe, and 2F over the stairs
(0.25 m clearance); the three stairs are fitted with 33 risers each, as modelled, residuals
3-5 mm; the stand-in controller stood 5 s at eight places on both storeys, two landings
and the corridor's slope, no falls, x0.99 of real time; the picture (6.3 M triangles,
348 MB) ran at 60 fps in Chrome on an M4 Pro.

With the whole stack on it (the same day, navigation on the workspace's `map/map_1221`):
SyncAI-Robot-Control climbed each of the three stairs from 1F to 2F on HimLoco without a
fall, steered along the stair walks; the localizer stood within 0.02-0.23 m of the sim's
pose; goals on 1F, in the restaurant and on 2F were walked to. Navigation does not get from
1F to 2F: the planner's route turns 0.1 m from the wall on the west stairwell's first
landing, and enters the showroom's stair from its side, under the flight. Going down
was tried once and stopped on a landing. The scene's own `octomap.bt` is no map to navigate
on: it has no free space, which the planner asks for.

```bash
# dp_1f, on the host, b() as above; ~9 min in all
G=../gs_sdf_1225; M=$G/blender/1f_full_rebuilt_model_j.blend; W=$(mktemp -d)
# the model's procedural materials baked to textures (gs_sdf's scripts), into $W/sim.blend
b $M -P $G/small/photo_color.py -- dump $W
b $M -P $G/small/isaac_export.py -- $W/isaac $W/dump.npz $W/sim.blend
# the last three numbers are a spot of open, level floor (x y z)
b $W/sim.blend -P scripts/blend_scene.py -- dp_1f 5 5 0.17
SIM_ARGS="--profile /home/syncrobotic/sim/config/params/scenes/dp_1f.yaml" docker compose up -d
```

`dp_1f` is dp's first floor in the model's own, levelled frame: not `map/dp`'s, so
its waypoints and keepouts do not apply. Checked 2026-12-30 (model j): 2.72 M voxels; the
floor reachable from the spawn is one piece of 1649 m2 (0.25 m clearance),
north hall to restaurant; the feet's heights on it are within 0.08 cm of the
model for 99 % of columns; SyncAI-Robot-Control walked 15 m of it on PPO and
HimLoco, no falls, x1.00 of real time.

What to trust it for: heights are the model's, but an edge (a wall, a table, a
kerb) is where the 0.1 m grid puts it, up to 10 cm off, so no gap is to be
judged by it. Glass is a wall, to the lidar too. Print and mats are left out.
Stairs are voxel steps until a walk over them is written
(`config/maps/stair_walks/`): `map_1221` has one per stair, `dp_1f` none. All
of it is fixed; what should move has to be a prop.

### The whole stack around it

The sim, the controller (g2-device-control then), the workspace's robot
container, the backend and the frontend ran together on one Mac (OrbStack,
2026-11-14/15), each from its own compose file: goals sent through the backend
were walked on dp. The same has not been recorded with SyncAI-Robot-Control.

1. `scripts/vcan_up.sh` and the host's addresses: the lidar's and the driver's
   (above) and, for g2-device-control, 192.168.1.120, added the same way. Again
   after a restart of the machine or the VM.
2. The sim, then the controller.
3. The robot container, the backend, the frontend.
   The robot container from here, with `docker-compose.workspace.yml` over the
   workspace's compose file: it drops the GPU runtime and the cameras, and mounts
   `config/workspace/driver_manager_g23.yaml` over the driver manager's G23 file
   (`robot_protocol: g23_sim`, the controller on loopback). The package's own file is
   the real robot's, still on the text gait controller. Build the workspace first.
   `config/workspace/robot.ini` goes over the workspace's `config/system.ini`: the map
   to navigate on, the initial pose and the lidar, as it stands for the `map_1221`
   scene; edit it for another site. `config/state`, the localizer's last pose, is a
   tmpfs: a restarted sim is back at its spawn, not where the last run ended.

> [!WARNING]
> Never restart the sim alone. Its time and pose start over and its motors power
> up disabled: restart the controller with it, and Point-LIO (the backend's
> `POST /api/v1/robot/restart`), whose odometry otherwise diverges.

What was measured there, so nobody measures it twice:

* **The sim runs at x0.95 of real time on OrbStack** with the lidar on: the VM's
  3 ms timer tick plus a 6-7 ms scan exceed the 8 ms a late loop may catch up.
  Not fixed.
* **The body walks at 0.82 of the commanded AXES** forwards under
  g2-device-control's PPO policy, as the real robot does (0.78-0.82). That is
  why driver_manager scales its commands by 1.40: right on the sim too.
* **Turning in place drifts** under that policy: 0.32-0.38 m displaced after
  180 deg to the left, 0.15-0.21 m to the right, more at a slower turn. That,
  not the navigation, is why the robot ends away from a goal that ends in a
  turn. Standing still it does not drift. Not checked on the real robot.

## The world, the robot, the rules

**World** (`world/`). `octomap.bt` is parsed into a dense voxel grid and cleaned
so that it agrees with what the mapping robot physically passed through: one-column
posts are clipped (the mapper's own feet), whatever stands in the volume its body
swept along `poses.txt` is erased, and floor the lidar never saw is filled. That
grid is the truth for the lidar and the ground, asked by numba kernels
(`world/voxel_grid.py`; 20 k rays in about 1.3 ms). Returns on surface voxels are
placed at the voxel's mid-height, which keeps the 0.1 m steps of a mapped floor
from reading as obstacles. MuJoCo gets only the large merged boxes, as **collision
plates** for props. The numbers for a map are in `cache/<map>/world.json`.

**Lidar** (`sensor/lidar.py`). Each scan fires the directions the robot's own
MID360 fired, twenty recorded frames in turn (`config/lidar/README.md`), each ray
from where the lidar was when it fired. The viewer's cloud is in the end-of-scan
frame, as Point-LIO's `body_cloud` is. `lidar_pattern: random` fires uniform
directions instead.

**The feet's floor** (`terrains/`). A pool of voxel boxes is moved under the
robot as it walks, each column's top at the floor's measured height inside its
voxel, not at the 0.1 m grid. In order:

1. The median of `map.pcd` in each voxel, smoothed without blurring edges; a
   voxel with no point takes its neighbours'. The bare grid turns dp's tilted
   floor into a strip of blocks every ~13 m, where PPO fell 4 times out of 4.
2. Steps between two mapping passes that drifted apart in height are ramped
   where the mapping track walked level over them.
3. Every flight the track climbed is fitted as a staircase of equal risers and
   treads, stood on as fixed boxes (`stairs: fitted`).

What the map cannot say is a file per map, in `config/maps/`: `stair_walks/` (a stair the
track never climbed), `stair_shapes/` (risers and treads measured on site),
`ramps/` (floors that slope across voxel layers), `friction/`. A fault in the
octomap itself is fixed in the map: the workspace's `docs/octomap-repair.md`.

There is no step rule: whether a flight is climbed is up to the controller. A
collision is the trunk touching the site. A fall (|roll| > 30°, |pitch| > 45°, the
controller's own limits) is counted and logged; a teleport puts the robot back.

**The body's physics, as knobs** (`motor_model`, `trunk_inertial`, `foot_solref`,
`foot_friction`, `integrator`, `cmd_delay_ms`, `torque_bw_hz`; `entity/robot.py`,
`actuator/motors.py`). The defaults are what the vendor's own MuJoCo simulation
in `g2_deploy_rs` models the G23 with: the J60's torque-speed envelope, inertia
and friction, its torso (9.368 kg against the URDF's 8.03, 2.5x the pitch
inertia), its contact, at 1 kHz. In an A/B on dp's first flight (2026-10-26,
HimLoco, 140 runs) no configuration fell and the pitch moved by a few degrees;
the stiffer contact and the finer step made the robot stall more. Which torso is
the robot's is still to be weighed.

The body stands lower than the planner thinks: `lidar_top_imu` rides **~0.44 m**
over the ground, where the planner's and controllers' `lidar_height` is 0.481.
Worth measuring on the real G23.

**The picture** (`visuals/`). `visual_mesh` picks the site: `voxels`, what the sim
senses, or `mesh`, the map's own `site.glb` where it has one. `visual_look` picks
the voxels' colour: `ramp`, by height, shaded by the lidar's intensity (floor
lines, door frames and stair nosings show); or `photo`, what the mapping run's
camera saw, from `config/maps/colour/<map>.npz` (`config/maps/colour/README.md`; grey where
it never looked). The site goes to the browser as 10 m tiles per storey, a texel
per voxel face. The feet stand on the measured floor, so the robot can look a few
centimetres off the drawn one. The storeys come from `poses.txt`
(`world/storeys.py`).

**Robot** (`entity/robot.py`). MuJoCo loads the workspace's `G23.urdf` itself,
with two compiler switches injected. The body's IMU is on `base_link`, the
MID360's on `lidar_top_imu`; the sensors' places are the URDF's, never copied.

**Props.** `props_json` lists boxes and cylinders: a free body can be pushed; one
with `waypoints` walks between them, as a person for the planner to avoid.

## Decisions worth knowing

* **Hardware only.** The sim once ran the robot's ONNX policies itself, or carried
  a rigid statue by rules. An MPC cannot be ported that way, and a second copy of
  the controller only has to be kept in step with the robot's. The price: nothing
  walks until a controller is on the joints.
* **CAN and a serial port beside UDP, no ROS.** They let the controller's real
  hardware layer be what is tested (its packing, its mapping, its timeouts)
  instead of a path only the sim exercises. The ROS node of before went when
  the work moved to controllers.
* **The robot's links are the defaults.** The robot is the only thing anyone
  starts. What the sim makes different for a controller is a compose file here,
  never a switch in the controller.
* **Rays and ground against voxels, not MuJoCo.** `mj_multiRay` scans every geom
  per ray (20 k plates: hundreds of ms a scan), and against the site as one mesh
  its BVH needed 325 ms for the 20 k rays the voxels answer in 1.3 ms. The site's
  mesh in the model also cost 628 MB of MJB and 5 s of compile; without it, 20 MB
  and about a second.
* **The browser draws.** X11 to XQuartz fails at GLX context creation, and
  software rendering in the container drew dp at 120-180 ms a frame for three
  cores. MuJoCo's own ways out need a GPU the container does not have, or a
  module its wheels lack (issue #3580).
* **Wall clock.** Fixed 1 ms steps paced to real time; a late loop catches up in
  bursts of at most 8 ms and drops the rest (`envs/pacing.py`: a carried debt put
  the MID360's stamps 0.45 s ahead).
* **One BLAS thread.** numpy's OpenBLAS workers spin-waited between small matrix
  calls: 350 % CPU headless, 47 % with `OPENBLAS_NUM_THREADS=1` (`__main__.py`).
