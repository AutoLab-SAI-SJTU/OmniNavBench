import weakref
from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import Any, Dict, List, Union

import numpy as np

from OmniNav.core.config.robot import ControllerCfg, RobotCfg
from OmniNav.core.robot.articulation_action import ArticulationAction
from OmniNav.core.robot.articulation_subset import ArticulationSubset
from OmniNav.core.robot.robot import BaseRobot
from OmniNav.core.scene.scene import IScene
from OmniNav.core.util import log


class BaseController(ABC):
    """Base class of controller."""

    controllers = {}
    # Opt in only for locomotion policies that own one continuous history per robot.
    share_per_robot = False

    def __init__(self, config: ControllerCfg, robot: BaseRobot, scene: IScene):
        """Initialize the controller.

        Args:
            config (ControllerCfg): controller configuration.
            robot (BaseRobot): robot owning the controller.
            scene (IScene): scene interface.

        """
        self.sub_controllers = None
        self.scene = scene
        if config.name is None:
            raise ValueError('must specify controller name.')
        self._obs = {}
        self.robot_ref = weakref.ref(robot)  # Use `weakref` to prevent memory leaks caused by circular references
        self.config = config
        self.sub_controllers: List[BaseController]
        self.obs_keys = []

    @abstractmethod
    def action_to_control(self, action: Union[np.ndarray, List]) -> ArticulationAction:
        """Convert input action (in 1d array format) to joint signals to apply.

        Args:
            action (Union[np.ndarray, List]): input control action.

        Returns:
            ArticulationAction: joint signals to apply
        """
        raise NotImplementedError()

    def get_obs(self) -> OrderedDict[str, Any]:
        """Get observation of controller.

        Returns:
            OrderedDict[str, Any]: observation key and value.
        """
        return OrderedDict()

    @classmethod
    def register(cls, name: str):
        """
        Register an controller class with the given name(decorator).

        Args:
            name(str): name of the controller
        """

        def wrapper(controller_class):
            """
            Register the controller class.
            """
            cls.controllers[name] = controller_class
            return controller_class

        return wrapper

    @property
    def robot(self):
        return self.robot_ref()

    def reset(self) -> None:
        """Forget episode state. Stateless controllers need no reset."""

    def cleanup(self):
        """
        Operations that need to be cleaned up before switching scenes (or resetting)
        """
        pass

    def _make_ordered(self, obs: Dict = None) -> OrderedDict:
        if obs is None:
            return OrderedDict()
        if not self.obs_keys:
            self.obs_keys = [i for i in obs.keys()]
        return OrderedDict((key, obs[key]) for key in self.obs_keys)

    def get_joint_subset(self) -> ArticulationSubset | None:
        """Get the joint subset controlled by the controller.

        Returns:
            ArticulationSubset: joint subset.
        """
        if hasattr(self, 'joint_subset'):
            return self.joint_subset
        if not hasattr(self, 'sub_controllers'):
            return None
        if self.sub_controllers is None or len(self.sub_controllers) == 0:
            return None
        return self.sub_controllers[0].get_joint_subset()


def create_controllers(robot_cfg: RobotCfg, robot: BaseRobot, scene: IScene) -> OrderedDict[str, BaseController]:
    """Create all controllers of one robot.

    Args:
        robot_cfg (RobotCfg): config of the robot.
        robot (BaseRobot): robot instance.
        scene (Scene): scene from isaac sim.

    Returns:
        Dict[str, BaseController]: dict of controllers with controller name as key.
    """
    controller_map = {}
    shared = {}

    def build(cfg):
        cls = BaseController.controllers[cfg.type]
        key = (cfg.type, cfg.name)
        if cls.share_per_robot and key in shared:
            existing = shared[key]
            if existing.config != cfg:
                raise ValueError(f"Conflicting shared controller settings: {key}")
            return existing
        controller = cls(config=cfg, robot=robot, scene=scene)
        if cls.share_per_robot:
            shared[key] = controller
        if cfg.sub_controllers:
            controller.sub_controllers = [build(child) for child in cfg.sub_controllers]
        return controller

    for controller_cfg in robot_cfg.controllers or ():
        controller_name = controller_cfg.name
        controller_map[controller_name] = build(controller_cfg)
        log.debug(f'[create_controllers] {controller_name} loaded')

    return OrderedDict(controller_map)
