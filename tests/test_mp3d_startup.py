"""CPU checks for robot startup profiles and the legacy MP3D H1 asset path."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from OmniNav.core.robot.articulation_action import ArticulationAction
from OmniNavExt.controllers.h1_move_by_speed_controller import H1MoveBySpeedController
from OmniNavExt.envset.config_loader import EnvsetConfigLoader
from OmniNavExt.robots.carter_v1 import CarterV1Robot
from OmniNavExt.robots.h1 import H1Robot


def test_only_missing_mp3d_h1_asset_uses_packaged_path(tmp_path, monkeypatch):
    monkeypatch.setattr(EnvsetConfigLoader, "_apply_scene_root_asset_path", lambda path: None)
    legacy = "GitCaches/UniNavBench/UniNav/assets/robots/h1/h1.usd"
    packaged = tmp_path / "robots/h1/h1.usd"
    packaged.parent.mkdir(parents=True)
    packaged.touch()

    def resolve(category, path, kind="h1"):
        entry = {"type": kind, "usd_path": path}
        scenario = {"scene": {"category": category}, "robots": {"entries": [entry]}}
        EnvsetConfigLoader.normalize_scenario_paths(scenario, tmp_path)
        return entry["usd_path"]

    assert resolve("MP3D", legacy) == str(packaged)
    with pytest.raises(FileNotFoundError):
        resolve("GRScenes", legacy)
    with pytest.raises(FileNotFoundError):
        resolve("MP3D", "custom/h1.usd")
    with pytest.raises(FileNotFoundError):
        resolve("MP3D", legacy, "carter_v1")
    original = tmp_path / legacy
    original.parent.mkdir(parents=True)
    original.touch()
    assert resolve("MP3D", legacy) == str(original)


def test_carter_uses_same_medical_asset_only_if_original_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(EnvsetConfigLoader, "_apply_scene_root_asset_path", lambda path: None)
    filename = "male_adult_medical_01/male_adult_medical_01.usd"
    root = tmp_path / "Characters"
    packaged = root / ("original_" + filename)
    packaged.parent.mkdir(parents=True)
    packaged.touch()
    (tmp_path / "carter.usd").touch()

    def resolve(category, path):
        humans = {"count": 1, "asset_root": {"path": "Characters"}, "assets": {"Character": path}}
        entry = {"type": "carter_v1", "usd_path": "carter.usd"}
        scenario = {"scene": {"category": category}, "robots": {"entries": [entry]}, "virtual_humans": humans}
        EnvsetConfigLoader.normalize_scenario_paths(scenario, tmp_path)
        return humans["assets"]["Character"]

    assert resolve("MP3D", filename) == "original_" + filename
    with pytest.raises(FileNotFoundError):
        resolve("GRScenes", filename)
    with pytest.raises(FileNotFoundError):
        resolve("MP3D", "other/unknown.usd")
    (root / filename).parent.mkdir()
    (root / filename).touch()
    assert resolve("MP3D", filename) == filename


def test_h1_forgets_previous_episode():
    ctrl = H1MoveBySpeedController.__new__(H1MoveBySpeedController)
    ctrl._old_policy_obs = np.ones(471)
    ctrl._old_joint_positions = np.ones(19, dtype=np.float32)
    ctrl.applied_joint_positions = np.full(19, 2.0)
    ctrl._apply_times_left = 3
    ctrl.reset()
    assert ctrl._apply_times_left == 0 and ctrl.applied_joint_positions is None
    np.testing.assert_array_equal(ctrl._old_policy_obs, np.zeros(471))
    np.testing.assert_array_equal(ctrl._old_joint_positions, np.zeros(19))
    assert ctrl._old_joint_positions.dtype == np.float32


@pytest.mark.parametrize("cls", [H1Robot, CarterV1Robot])
def test_robot_reset_and_warmup(cls, monkeypatch):
    monkeypatch.setitem(sys.modules, "isaacsim.core.utils.types", SimpleNamespace(ArticulationAction=ArticulationAction))
    robot = cls.__new__(cls)
    profile = robot.get_startup_profile()
    assert set(profile.scenes) == {"mp3d", "grscenes"}
    assert profile.sync_before_reset and profile.needs_floor and profile.controlled_warmup
    h1 = cls is H1Robot
    names = list(reversed(H1MoveBySpeedController.joint_names_sim)) if h1 else ["right_wheel", "left_wheel"]
    art = Mock(dof_names=names, num_dof=len(names))
    robot.articulation = Mock(unwrap=lambda: art)
    robot._robot_scale = np.ones(3)
    controller = Mock(sub_controllers=[])
    robot.controllers = {"move_by_speed": controller}
    robot.reset_for_episode((2, 3, 10), (1, 0, 0, 0), floor_z=0.5)
    root = art.set_world_pose.call_args.args[0]
    np.testing.assert_allclose(root, [2, 3, 1.50 if h1 else 0.75])
    for setter, size in ((art.set_linear_velocity, 3), (art.set_angular_velocity, 3), (art.set_joint_velocities, len(names))):
        np.testing.assert_array_equal(setter.call_args.args[0], np.zeros(size))
    controller.reset.assert_called_once_with()
    if h1:
        expected = [0.8 if "knee" in n else -0.4 if "hip_pitch" in n or "ankle" in n else 0.0 for n in names]
        np.testing.assert_allclose(art.set_joint_positions.call_args.args[0], expected)
        np.testing.assert_allclose(art.apply_action.call_args.args[0].joint_positions, expected)
    else:
        art.set_joint_positions.assert_not_called()
    robot.apply_warmup_action()
    controller.action_to_control.assert_called_with([0.0, 0.0, 0.0])
    if not h1:
        robot.articulation.apply_wheel_actions.assert_called_with(controller.action_to_control.return_value)
    robot._robot_scale[2] = 0.5
    robot.reset_for_episode((2, 3, 10), (1, 0, 0, 0), floor_z=-3.0)
    np.testing.assert_allclose(art.set_world_pose.call_args.args[0], [2, 3, -2.50 if h1 else -2.875])
    robot.reset_for_episode((2, 3, 10), (1, 0, 0, 0), floor_z=None)
    assert art.set_world_pose.call_args.args[0][2] == 10


@pytest.mark.parametrize(
    "options, expected",
    [
        ({}, ["warmup", "route"]),
        ({"defer_routes": True}, ["warmup", "route"]),
        ({"defer_routes": False}, ["route", "warmup"]),
        (None, ["warmup"]),
    ],
)
def test_episode_route_schedule(monkeypatch, options, expected):
    from OmniNavExt.envset.core import PhysicsManager
    from OmniNavExt.envset.runtime_hooks import EnvsetTaskRuntime as runtime
    from bench.evaluator.bench_runner import BenchRunner

    runner = SimpleNamespace(_stage=object())
    scenario = {"scene": {"units_in_meters": 1.0}}
    events = []
    if options is not None:
        scenario["virtual_humans"] = {
            **options,
            "count": 1,
            "move_routes": [{"name": "Character", "commands": ["Character Idle 1.0"]}],
        }
    # Simulate a route queued by the task loader before character registration.
    pending = {} if options is None else {"Character": ["old command"]}
    monkeypatch.setattr(runtime, "_pending_routes", pending)
    for name in ("clear_virtual_humans", "_setup_virtual_characters", "initialize_virtual_humans",
                 "register_robots_as_dynamic_obstacles", "_subscribe_route_events"):
        monkeypatch.setattr(runtime, name, Mock())
    monkeypatch.setattr(PhysicsManager, "wait_for_articulations", Mock(return_value=True))

    def flush():
        assert pending.pop("Character") == ["Character Idle 1.0"]
        events.append("route")

    def stabilize(*args, after_warmup):
        assert not pending
        events.append("warmup")
        if after_warmup:
            after_warmup()

    monkeypatch.setattr(runtime, "_flush_routes", flush)
    bench = BenchRunner.__new__(BenchRunner)
    bench._start_episode(runner, scenario, SimpleNamespace(stabilize=stabilize))

    assert events == expected
    assert not pending
    runtime.clear_virtual_humans.assert_called_once_with(stage=runner._stage)
    runtime.register_robots_as_dynamic_obstacles.assert_called_once_with(runner)
