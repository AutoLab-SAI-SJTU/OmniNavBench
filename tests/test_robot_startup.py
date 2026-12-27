"""Simulator-free checks for the benchmark's episode reset contract."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from OmniNav.core.robot.articulation_action import ArticulationAction
from OmniNav.core.robot.robot import BaseRobot
from OmniNavExt.controllers.aliengo_move_by_speed_controller import AliengoMoveBySpeedController
from OmniNavExt.robots.aliengo import AliengoRobot
from OmniNavExt.robots.carter_v1 import CarterV1Robot
from OmniNavExt.robots.h1 import H1Robot
from bench.evaluator.startup import EpisodeStartup, PhysicsManager


def test_stance_and_control_targets_follow_native_joint_order(monkeypatch):
    monkeypatch.setitem(sys.modules, "isaacsim.core.utils.types", SimpleNamespace(ArticulationAction=ArticulationAction))
    robot = AliengoRobot.__new__(AliengoRobot)
    names = [f"{leg}_{joint}_joint" for leg in ("RR", "FL", "RL", "FR") for joint in ("calf", "hip", "thigh")]
    art = Mock(dof_names=names, num_dof=12)
    robot.articulation = SimpleNamespace(unwrap=lambda: art)
    robot.controllers = {}
    robot._robot_scale = np.ones(3)
    robot.reset_for_episode((2, 3, 1.8), (1, 0, 0, 0), floor_z=1.0)
    np.testing.assert_allclose(art.set_world_pose.call_args.args[0], [2, 3, 1.4])
    np.testing.assert_allclose(art.set_joint_positions.call_args.args[0], [-1.5, 0, 0.8] * 4)
    np.testing.assert_array_equal(art.apply_action.call_args.args[0].joint_positions,
                                  art.set_joint_positions.call_args.args[0])
    for setter, size in ((art.set_linear_velocity, 3), (art.set_angular_velocity, 3), (art.set_joint_velocities, 12)):
        np.testing.assert_array_equal(setter.call_args.args[0], np.zeros(size))


def test_shared_and_nested_controllers_reset_once():
    events = []
    shared = SimpleNamespace(sub_controllers=[], reset=lambda: events.append("speed"))
    parent = SimpleNamespace(sub_controllers=[shared], reset=lambda: events.append("rotate"))
    robot = BaseRobot.__new__(BaseRobot)
    robot.controllers = {"rotate": parent, "speed": shared}
    robot.reset_controllers()
    assert events == ["rotate", "speed"]


def test_history_does_not_leak_into_next_command():
    ctrl = AliengoMoveBySpeedController.__new__(AliengoMoveBySpeedController)
    ctrl.obs_keys = []
    ctrl.policy_input_obs_num = 270
    ctrl._old_policy_obs = np.ones(270)
    ctrl._old_joint_positions = np.ones(12, dtype=np.float32)
    ctrl._apply_times_left = 2
    ctrl.applied_joint_positions = np.ones(12)
    ctrl.reset()
    assert not ctrl._old_policy_obs.any()
    assert not ctrl._old_joint_positions.any()
    assert ctrl._old_joint_positions.shape == (12,)
    assert ctrl._old_joint_positions.dtype == np.float32
    assert ctrl._apply_times_left == 0
    assert ctrl.applied_joint_positions is None
    assert not any(ctrl.get_obs().values())


@pytest.fixture
def start_scenario(monkeypatch):
    monkeypatch.setattr(PhysicsManager, "query_ground_height", Mock(return_value=0.0))
    pose = {"position": [0, 0, 0.4], "orientation_deg": 0}
    return {"scene": {"category": "MP3D"}, "robots": {"entries": [{"initial_pose": pose}]}}


def make_dog():
    robot = AliengoRobot.__new__(AliengoRobot)
    robot.controllers = {"move_by_speed": Mock()}
    robot.articulation = Mock()
    robot.config = SimpleNamespace(prim_path="/World/dog")
    robot.reset_for_episode = Mock()
    return robot


@pytest.mark.parametrize("hz, count", [(120, 24), (240, 48)])
@pytest.mark.parametrize("early_failure", [False, True])
def test_controlled_timing_and_late_light_fallback(early_failure, hz, count, start_scenario):
    events = []
    light = Mock(side_effect=[RuntimeError("not ready"), None] if early_failure else [None])
    robot = make_dog()
    runner = Mock()
    runner.dt = 1 / hz
    runner.warm_up.side_effect = lambda **kw: events.append(kw["steps"])
    runner.current_tasks = {"t": SimpleNamespace(robots={"dog": robot})}
    startup = EpisodeStartup("dog", {"category": "MP3D"}, light)
    startup.prepare_light(runner)
    startup.stabilize(runner, start_scenario, 20, 5, lambda: events.append("routes"))
    runner.warm_up.assert_any_call(steps=1, render=False, physics=True)
    assert events == [1] * (count + 1) + ["routes"]
    assert light.call_count == 1 + int(early_failure)
    assert robot.controllers["move_by_speed"].action_to_control.call_args_list == [call([0.0, 0.0, 0.0])] * count


@pytest.mark.parametrize("scene, robot_cls, steps", [
    ({"category": "GRScenes"}, BaseRobot, [20]),
    ({"category": "other"}, AliengoRobot, [20]),
    ({"category": "MP3D"}, BaseRobot, [20, 5]),
])
def test_passive_startup(scene, robot_cls, steps):
    robot = robot_cls.__new__(robot_cls)
    robot.articulation = Mock()
    runner = Mock()
    runner.current_tasks = {"t": SimpleNamespace(robots={"bot": robot})}
    startup = EpisodeStartup("bot", scene, Mock())
    startup.prepare_light(runner)
    startup.stabilize(runner, {}, 20, 5)
    assert runner.warm_up.call_args_list == [call(steps=n, render=True, physics=True) for n in steps]


@pytest.mark.parametrize("category, units", [("GRScenes", 0.01), ("MP3D", 1.0)])
@pytest.mark.parametrize("robot_cls, height, hz", [
    (AliengoRobot, 0.52, 120),
    (H1Robot, 1.08, 120),
    (CarterV1Robot, 0.24, 30),
])
def test_robot_resets_in_meters_before_controlled_warmup(monkeypatch, category, units, robot_cls, height, hz):
    scene = {"category": category, "units_in_meters": units}
    xyz = [2.60, 0.76, height]
    pose = {"position": [v / units for v in xyz], "orientation_deg": 180}
    scenario = {"scene": scene, "robots": {"entries": [{"initial_pose": pose}]}}
    events = []
    robot = robot_cls.__new__(robot_cls)
    robot.articulation = Mock()
    robot.config = SimpleNamespace(prim_path="/World/bot")
    robot.reset_for_episode = Mock(side_effect=lambda *a, **kw: events.append("reset"))
    robot.apply_warmup_action = lambda: events.append("zero")
    runner = Mock(dt=1 / hz, current_tasks={"task": SimpleNamespace(robots={"bot": robot})})
    runner.warm_up.side_effect = lambda **kw: events.append("render" if kw["render"] else "sync")
    query = Mock(side_effect=lambda *args: events.append("ray") or 1.25)
    monkeypatch.setattr(PhysicsManager, "query_ground_height", query)
    light = Mock()
    startup = EpisodeStartup("bot", scene, light)
    startup.prepare_light(runner)
    startup.stabilize(runner, scenario, 20, 5, lambda: events.append("routes"))
    use_light = category == "MP3D"
    steps = (25 if use_light else 20) if robot_cls is CarterV1Robot else 24
    assert events == ["sync", "ray", "reset"] + ["zero", "render"] * steps + ["routes"]
    np.testing.assert_allclose(query.call_args.args[0], xyz)
    assert query.call_args.args[1:] == (scene, "/World/bot")
    np.testing.assert_allclose(robot.reset_for_episode.call_args.args[0], xyz)
    assert robot.reset_for_episode.call_args.kwargs["floor_z"] == 1.25
    assert light.call_count == int(use_light)


def test_reacquire_robot_after_timeline_start(start_scenario):
    task = SimpleNamespace(robots={})
    runner = Mock(dt=1 / 120, current_tasks={"empty": SimpleNamespace(robots={}), "task": task})
    startup = EpisodeStartup("dog", {"category": "MP3D"}, Mock())
    startup.prepare_light(runner)
    robot = make_dog()
    task.robots["dog"] = robot
    startup.stabilize(runner, start_scenario, 20, 5)
    robot.reset_for_episode.assert_called_once()
    assert robot.articulation.apply_action.call_count == 24


def test_legacy_controller_without_reset_does_not_hide_children():
    calls = []
    child = SimpleNamespace(reset=lambda: calls.append("child"))
    robot = BaseRobot.__new__(BaseRobot)
    robot.controllers = {"legacy": SimpleNamespace(sub_controllers=[child])}
    robot.reset_controllers()
    assert calls == ["child"]


def test_initial_pose_uses_xyz_and_scene_scale():
    robot = BaseRobot.__new__(BaseRobot)
    robot.articulation = Mock(num_dof=4)
    robot.articulation.get_world_pose.return_value = ([0, 0, 1.2], [1, 0, 0, 0])
    runner = SimpleNamespace(current_tasks={"t": SimpleNamespace(robots={"bot": robot})})
    scene = {"category": "GRScenes", "units_in_meters": 0.01}
    pose = {"position": [125, -200, 80, 77], "orientation_deg": -90}
    scenario = {"scene": scene, "robots": {"entries": [{"initial_pose": pose}]}}
    startup = EpisodeStartup("bot", scene, Mock())
    startup.reset_pose(runner, scenario)
    args = robot.articulation.set_world_pose.call_args.args
    np.testing.assert_allclose(args[0], [1.25, -2, 1.2])
    np.testing.assert_allclose(args[1], [2**-0.5, 0, 0, -(2**-0.5)])
    np.testing.assert_array_equal(robot.articulation.set_joint_velocities.call_args.args[0], np.zeros(4))


@pytest.mark.parametrize("scene, expected", [
    ({"category": " Matterport3D "}, "mp3d"),
    ({"category": " GRScenes-100 "}, "grscenes"),
    ({"usd_path": "GRScenes/room.usd"}, "grscenes"),
    ({"navmesh_root_prim_path": "/Root/House"}, "grscenes"),
    ({"category": "other", "navmesh_root_prim_path": "/Root"}, "other"),
    ({"use_matterport": True, "usd_path": "GRScenes/room.usd"}, "mp3d"),
])
def test_scene_detection_is_consistent(scene, expected):
    from OmniNavExt.envset.core.physics_manager import is_grscenes
    from OmniNavExt.envset.core.scene_manager import is_matterport_scenario

    assert EpisodeStartup("dog", scene, Mock()).scene == expected
    assert is_grscenes(scene) == (expected == "grscenes")
    assert is_matterport_scenario(scene) == (expected == "mp3d")


@pytest.mark.parametrize("units", [0, -1, "cm", float("nan"), float("inf")])
def test_invalid_units_do_not_silently_become_meters(start_scenario, units):
    from bench.evaluator.startup import _initial_pose

    start_scenario["scene"]["units_in_meters"] = units
    with pytest.raises(ValueError, match="units_in_meters"):
        _initial_pose(start_scenario)


@pytest.mark.parametrize("missing", ["robot", "articulation", "position", "orientation_deg"])
def test_incomplete_startup_never_runs_warmup_or_routes(start_scenario, missing):
    robot = make_dog()
    robots = {"dog": robot}
    if missing == "robot":
        robots.clear()
    elif missing == "articulation":
        robot.articulation = None
    else:
        del start_scenario["robots"]["entries"][0]["initial_pose"][missing]
    runner = Mock(current_tasks={"t": SimpleNamespace(robots=robots)})
    startup = EpisodeStartup("dog", start_scenario["scene"], Mock())
    routes = Mock()
    error = RuntimeError if missing in ("robot", "articulation") else ValueError
    with pytest.raises(error, match="dog"):
        startup.stabilize(runner, start_scenario, 20, 5, routes)
    runner.warm_up.assert_not_called()
    routes.assert_not_called()
    robot.reset_for_episode.assert_not_called()


def test_articulation_timeout_stops_before_stabilization(monkeypatch):
    from OmniNavExt.envset.runtime_hooks import EnvsetTaskRuntime
    from bench.evaluator.bench_runner import BenchRunner

    monkeypatch.setattr(EnvsetTaskRuntime, "reconcile_virtual_humans", Mock())
    monkeypatch.setattr(EnvsetTaskRuntime, "register_robots_as_dynamic_obstacles", Mock())
    monkeypatch.setattr(PhysicsManager, "wait_for_articulations", Mock(return_value=False))
    startup = Mock()
    with pytest.raises(TimeoutError, match="episode-1"):
        BenchRunner.__new__(BenchRunner)._start_episode(Mock(), {"id": "episode-1"}, startup)
    startup.stabilize.assert_not_called()
