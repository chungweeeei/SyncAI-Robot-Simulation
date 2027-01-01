"""config.py: the instance INI, and one set of defaults wherever they are written."""

from dataclasses import asdict

import pytest

from syncai_sim.config import (DEFAULT_PROFILE, PARAM_DEFAULTS, IniSettings, build_sim_config,
                               load_profile, read_ini)


@pytest.mark.parametrize("lines, expect", [
    ("source: mid360s", "mid360s"), ("type: MID360s", "mid360s"),
    ("source: mid360s\ntype: mid360", "mid360s"), ("", "")])
def test_the_lidar_is_the_workspaces_source_or_the_old_type(tmp_path, lines, expect):
    ini = tmp_path / "system.ini"
    ini.write_text(f"[sensor.lidar]\nip: 192.168.1.172\n{lines}\n")
    assert read_ini(str(ini)).lidar_type == expect


def test_the_defaults_are_the_same_everywhere():
    from syncai_sim.entity.robot import RobotConfig
    from syncai_sim.envs.simulator import SimConfig

    assert load_profile(DEFAULT_PROFILE) == PARAM_DEFAULTS
    ini = IniSettings(path="", workspace_root="/ws", map_dir="/ws/map/m", initial_pose=None)
    built = build_sim_config(ini, PARAM_DEFAULTS)
    bare = SimConfig(map_dir=built.map_dir, cache_dir=built.cache_dir, urdf_path=built.urdf_path)
    assert asdict(built) == asdict(bare)
    robot = RobotConfig(urdf_path="")
    for name in ("motor_model", "trunk_inertial", "foot_solref", "foot_friction"):
        assert getattr(robot, name) == getattr(bare, name), name
