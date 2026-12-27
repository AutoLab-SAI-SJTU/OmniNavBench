"""Regression tests for world stepping and controller lifetime without starting Isaac Sim."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import yaml

from OmniNav.core.robot.controller import BaseController, create_controllers
from OmniNav.core.robot.robot import BaseRobot
from OmniNav.core.runner import SimulatorRunner
from OmniNavExt.configs.robots.aliengo import AliengoRobotCfg
from OmniNavExt.configs.robots.h1 import H1RobotCfg
from OmniNavExt.controllers.aliengo_move_by_speed_controller import AliengoMoveBySpeedController
from OmniNavExt.controllers.h1_move_by_speed_controller import H1MoveBySpeedController


@pytest.mark.parametrize("interval, flags", [
    (1, [True, True, True, True, True, True]),
    (2, [False, True, False, True, False, True]),
    (3, [False, False, True, False, False, True]),
])
def test_render_interval_counts_physics_updates(interval, flags):
    runner = SimulatorRunner.__new__(SimulatorRunner)
    runner._world = Mock(_current_tasks={})
    runner.env_num = 0
    runner.get_obs = Mock(return_value=[])
    runner.render_interval = interval
    runner.render_trigger = 0
    for _ in flags:
        runner.step()
    for _ in range(interval):
        runner.step(render=False)
    assert runner._world.step.call_args_list == [call(render=x) for x in flags + [False] * interval]


def test_reuse_resets_the_exact_robot_not_a_prefix():
    cfg = SimpleNamespace(name="keyboard_aliengo_0", position=(0, 1, 2), orientation=(1, 0, 0, 0))
    robot = Mock()
    SimulatorRunner._reset_reused_robots({"keyboard_aliengo": robot}, [cfg])
    robot._reset_base_motion.assert_called_once_with(cfg.position, cfg.orientation)
    with pytest.raises(ValueError, match="Cannot reuse"):
        SimulatorRunner._reset_reused_robots({"keyboard_aliengo_extra": robot}, [cfg])
    with pytest.raises(ValueError, match="Cannot reuse"):
        SimulatorRunner._reset_reused_robots({"keyboard_aliengo": robot}, [cfg, cfg])
    assert robot._reset_base_motion.call_count == 1


@pytest.fixture(params=[
    (H1RobotCfg, H1MoveBySpeedController),
    (AliengoRobotCfg, AliengoMoveBySpeedController),
], ids=["h1", "aliengo"])
def robot_with_controllers(monkeypatch, request):
    cfg_cls, speed_cls = request.param
    monkeypatch.setattr(speed_cls, "__init__", BaseController.__init__)
    cfg = cfg_cls()
    robot = BaseRobot(cfg, None)
    robot.controllers = create_controllers(cfg, robot, None)
    return cfg, robot, robot.controllers


def test_one_speed_history_per_robot(robot_with_controllers):
    cfg, robot, controllers = robot_with_controllers
    speed = controllers["move_by_speed"]
    assert controllers["rotate"].sub_controllers[0] is speed
    assert controllers["move_to_point"].sub_controllers[0] is speed
    assert controllers["go_toward_point"].sub_controllers[0] is speed
    assert controllers["move_along_path"].sub_controllers[0].sub_controllers[0] is speed
    assert create_controllers(cfg, BaseRobot(cfg, None), None)["move_by_speed"] is not speed


def test_reset_clears_nested_navigation_goals(robot_with_controllers):
    _, robot, controllers = robot_with_controllers
    speed = controllers["move_by_speed"]
    speed.reset = Mock()
    path = controllers["move_along_path"]
    path.path_points, path.path_point_idx, path.current_path_point = [[1, 2], [3, 4]], 1, [3, 4]
    point = path.sub_controllers[0]
    point.goal_position, point.last_threshold = np.ones(3), 0.8
    turn = controllers["rotate"]
    turn.goal_orientation, turn.threshold = np.ones(4), 1.0
    go = controllers["go_toward_point"]
    go._phase, go._goal_position, go._goal_yaw = "done", np.ones(3), 2.0
    go._last_command, go._last_command_id = (0, 1), 1
    robot.reset_controllers()
    speed.reset.assert_called_once_with()
    assert not path.path_points and path.path_point_idx == 0 and path.current_path_point is None
    assert point.goal_position is point.last_threshold is None
    assert turn.goal_orientation is None and turn.threshold == turn.config.threshold
    assert go._phase == "move" and go._goal_position is go._goal_yaw is None
    assert go._last_command is go._last_command_id is None


def test_replay_command_and_path_from_new_origin(robot_with_controllers):
    _, robot, controllers = robot_with_controllers
    speed = controllers["move_by_speed"]
    speed.reset = Mock()
    go = controllers["go_toward_point"]
    path = controllers["move_along_path"]
    go._last_command, go._last_command_id = (0, 1), 1
    robot.reset_controllers()
    robot.get_pose = Mock(return_value=(np.array([5.0, 1.0, 0.0]), np.array([1, 0, 0, 0])))
    speed.forward = Mock()
    go.action_to_control([0, 1, 1])
    np.testing.assert_allclose(go._goal_position, [6, 1, 0])
    assert go._phase == "move"
    speed.forward.assert_called_once()
    assert speed.forward.call_args.kwargs["forward_speed"] > 0

    points = [[5.0, 1.0, 0.0], [6.0, 1.0, 0.0]]
    path.action_to_control([points])
    assert path.path_point_idx == 1
    robot.reset_controllers()
    robot.get_pose.return_value = (np.array([4.0, 1.0, 0.0]), np.array([1, 0, 0, 0]))
    path.action_to_control([points])
    assert path.path_point_idx == 0
    np.testing.assert_array_equal(path.current_path_point, points[0])
    assert not path.get_obs()["finished"]


def test_conflicting_speed_configs_are_rejected(robot_with_controllers):
    cfg, robot, controllers = robot_with_controllers
    speed = controllers["move_by_speed"]
    rotate_cfg = next(c for c in cfg.controllers if c.name == "rotate")
    rotate_cfg.sub_controllers[0] = speed.config.model_copy(update={"policy_weights_path": "another.pt"})
    with pytest.raises(ValueError, match="Conflicting"):
        create_controllers(cfg, robot, None)


def test_reset_failure_never_starts_navigation():
    from bench.evaluator.startup import EpisodeStartup

    startup = EpisodeStartup("dog", {"category": "MP3D"}, Mock())
    startup.reset_pose = Mock(side_effect=ValueError("unexpected joints"))
    runner, routes = Mock(), Mock()
    with pytest.raises(ValueError, match="unexpected joints"):
        startup.stabilize(runner, {}, 20, 5, routes)
    routes.assert_not_called()
    runner.warm_up.assert_not_called()


@pytest.mark.parametrize("cls, joints, obs", [
    (H1MoveBySpeedController, 19, 471),
    (AliengoMoveBySpeedController, 12, 270),
])
def test_default_policy_updates_at_60_hz(cls, joints, obs):
    import torch

    path = Path(__file__).resolve().parents[1] / "configs/aliengoh1_test.yaml"
    sim = yaml.safe_load(path.read_text())["simulator"]
    assert sim["rendering_interval"] == 1
    assert sim["physics_dt"] == sim["rendering_dt"] == 1 / 120
    base, robot = Mock(), Mock()
    robot.get_robot_base.return_value = base
    robot.get_ankle_height.return_value = 0.0
    base.get_pose.return_value = (np.array([0, 0, 1]), np.array([1, 0, 0, 0], dtype=np.float32))
    base.get_linear_velocity.return_value = base.get_angular_velocity.return_value = np.zeros(3, np.float32)
    robot.articulation.get_joint_positions.side_effect = lambda: np.zeros(joints)
    robot.articulation.get_joint_velocities.return_value = np.zeros(joints)
    ctrl = cls.__new__(cls)
    ctrl.robot_ref = lambda: robot
    ctrl.joint_subset = None
    ctrl.gym_adapter = SimpleNamespace(sim2gym=lambda x: x, gym2sim=lambda x: x)
    ctrl._old_policy_obs = np.ones(obs)
    ctrl._old_joint_positions = np.ones(joints)
    ctrl._policy = Mock(return_value=torch.zeros(1, joints))
    ctrl.reset()
    for step in range(1, 26):
        ctrl.forward()
        assert ctrl._policy.call_count == (step + 1) // 2
    assert ctrl._apply_times_left == 1
    ctrl.reset()
    ctrl.forward()
    assert ctrl._policy.call_count == 14


@pytest.mark.parametrize("kind, size", [("linear", 3), ("angular", 3), ("world", 6)])
def test_velocity_setters_reach_native_articulation(kind, size):
    from OmniNav.core.robot.isaacsim.articulation import IsaacsimArticulation

    wrapper = IsaacsimArticulation.__new__(IsaacsimArticulation)
    wrapper._articulation = Mock()
    values = np.arange(size, dtype=np.float32)
    name = f"set_{kind}_velocity"
    getattr(wrapper, name)(values)
    getattr(wrapper._articulation, name).assert_called_once_with(values)


def test_reused_robot_preserves_unspecified_orientation():
    robot = BaseRobot.__new__(BaseRobot)
    art = Mock(num_dof=3)
    robot.articulation = Mock(unwrap=lambda: art)
    ctrl = Mock(sub_controllers=[])
    robot.controllers = {"speed": ctrl}
    cfg = SimpleNamespace(name="r_0", position=(3.0, 1.0, 2.0), orientation=None)
    SimulatorRunner._reset_reused_robots({"r": robot}, [cfg])
    np.testing.assert_array_equal(art.set_world_pose.call_args.args[0], cfg.position)
    assert art.set_world_pose.call_args.args[1] is None
    for method in [art.set_linear_velocity, art.set_angular_velocity, art.set_joint_velocities]:
        np.testing.assert_array_equal(method.call_args.args[0], np.zeros(3))
    ctrl.reset.assert_called_once_with()
