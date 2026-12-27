from collections import OrderedDict

import numpy as np

from OmniNav.core.robot.articulation import IArticulation
from OmniNav.core.robot.articulation_subset import ArticulationSubset
from OmniNav.core.robot.rigid_body import IRigidBody
from OmniNav.core.robot.robot import BaseRobot, StartupProfile
from OmniNav.core.scene.scene import IScene
from OmniNav.core.util import log
from OmniNavExt.configs.robots.h1 import PELVIS_SPAWN_HEIGHT, STANDING_ANGLES, H1RobotCfg
from bench.configs.execution import RobotExecutionProfile


@BaseRobot.register('H1Robot')
class H1Robot(BaseRobot):
    def __init__(self, config: H1RobotCfg, scene: IScene):
        if not isinstance(config, H1RobotCfg):
            config_dict = {}
            fields_to_copy = getattr(config, "__fields_set__", set())
            if not fields_to_copy:
                fields_to_copy = {
                    "name",
                    "type",
                    "prim_path",
                    "usd_path",
                    "position",
                    "orientation",
                    "scale",
                    "controllers",
                    "sensors",
                }
            for field in fields_to_copy:
                if not hasattr(config, field):
                    continue
                val = getattr(config, field)
                if field == "sensors" and val is None:
                    # Keep default H1RobotCfg sensors when envset provides None.
                    continue
                if field in ["position", "orientation", "scale"] and isinstance(val, (list, np.ndarray)):
                    val = tuple(val)
                config_dict[field] = val
            config = H1RobotCfg(**config_dict)
        super().__init__(config, scene)
        self._start_position = np.array(config.position) if config.position is not None else None
        self._start_orientation = np.array(config.orientation) if config.orientation is not None else None

        log.debug(f'h1 {config.name}: position    : ' + str(self._start_position))
        log.debug(f'h1 {config.name}: orientation : ' + str(self._start_orientation))

        usd_path = config.usd_path

        log.debug(f'h1 {config.name}: usd_path         : ' + str(usd_path))
        log.debug(f'h1 {config.name}: config.prim_path : ' + str(config.prim_path))

        self._robot_scale = np.array([1.0, 1.0, 1.0])
        if config.scale is not None:
            self._robot_scale = np.array(config.scale)
        self.articulation = IArticulation.create(
            prim_path=config.prim_path,
            name=config.name,
            position=self._start_position,
            orientation=self._start_orientation,
            usd_path=usd_path,
            scale=self._robot_scale,
        )

        self.articulation.set_enabled_self_collisions(True)

    def post_reset(self):
        super().post_reset()
        self._robot_base = self._rigid_body_map[self.config.prim_path + '/pelvis']
        self._robot_right_ankle = self._rigid_body_map[self.config.prim_path + '/right_ankle_link']
        self._robot_left_ankle = self._rigid_body_map[self.config.prim_path + '/left_ankle_link']
        self.set_gains()

    @staticmethod
    def get_startup_profile() -> StartupProfile:
        return StartupProfile(
            scenes=("mp3d", "grscenes"), sync_before_reset=True, needs_floor=True,
            controlled_warmup=True, warmup_seconds=0.2,
        )

    def reset_for_episode(self, position, orientation, *, floor_z: float | None) -> None:
        """Start in the locomotion policy's neutral, bent-knee stance."""
        names = list(self.articulation.unwrap().dof_names)
        if len(names) != len(STANDING_ANGLES) or set(names) != STANDING_ANGLES.keys():
            raise ValueError(f"Unexpected H1 joints: {names}")
        angles = np.array([STANDING_ANGLES[name] for name in names], dtype=np.float32)
        x, y, z = position
        if floor_z is not None:
            z = floor_z + PELVIS_SPAWN_HEIGHT * self.get_robot_scale()[2]
        self._reset_base_motion((x, y, z), orientation, angles)

    def apply_warmup_action(self) -> None:
        self.apply_action({"move_by_speed": [0.0, 0.0, 0.0]})

    def get_ankle_height(self):
        return np.min([self._robot_right_ankle.get_pose()[0][2], self._robot_left_ankle.get_pose()[0][2]])

    def get_robot_scale(self):
        return self._robot_scale

    def get_robot_base(self) -> IRigidBody:
        return self._robot_base

    def get_pose(self):
        return self._robot_base.get_pose()

    def apply_action(self, action: dict):
        """
        Args:
            action (dict): inputs for controllers.
        """
        for controller_name, controller_action in action.items():
            if controller_name not in self.controllers:
                raise KeyError(
                    f'unknown controller {controller_name} in action; '
                    f'available={list(self.controllers.keys())}'
                )
            controller = self.controllers[controller_name]
            control = controller.action_to_control(controller_action)
            self.articulation.apply_action(control)

    def get_obs(self) -> OrderedDict:
        position, orientation = self._robot_base.get_pose()

        controllers_obs, sensors_obs = super()._get_controllers_and_sensors_obs()
        # custom
        obs = {'position': position, 'orientation': orientation, 'controllers': controllers_obs, 'sensors': sensors_obs}
        return self._make_ordered(obs)

    def set_gains(self):
        """
        Set default stiffness (kps) and damping (kds) for joints.
        """
        joint_names = np.array(list(STANDING_ANGLES))

        joint_subset = ArticulationSubset(self.articulation, joint_names)

        kps = np.array(
            [
                200.0,
                200.0,
                300.0,
                200.0,
                200.0,
                100.0,
                100.0,
                200.0,
                200.0,
                100.0,
                100.0,
                300.0,
                300.0,
                100.0,
                100.0,
                40.0,
                40.0,
                100.0,
                100.0,
            ]
        )
        kds = np.array([5.0, 5.0, 6.0, 5.0, 5.0, 2.0, 2.0, 5.0, 5.0, 2.0, 2.0, 6.0, 6.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0])

        self.articulation.set_gains(kps=kps, kds=kds, joint_indices=joint_subset.joint_indices)
        # VERY important!!! additional physics parameter
        self.articulation.set_solver_position_iteration_count(4)
        self.articulation.set_solver_velocity_iteration_count(0)

    @staticmethod
    def get_execution_profile() -> RobotExecutionProfile:
        """Execution tuning for H1."""
        return RobotExecutionProfile(
            max_lin_vel=1.0,
            max_ang_vel=1.5,
            step_lin_dist=0.5,
            step_ang_deg=15.0,
            finish_pos_eps=0.05,
            finish_rot_eps_deg=3.0,
        )
