"""Shared episode startup. Scene loading and timeline ownership stay with BenchRunner."""

import math

import numpy as np

from OmniNavExt.envset.core.physics_manager import PhysicsManager
from OmniNavExt.envset.core.scene_manager import scene_category, should_use_camera_light
from OmniNavExt.envset.unit_utils import resolve_env_unit_scale, scale_env_position


def _initial_pose(scenario):
    """Use the episode annotation, never the previous task config or an expert waypoint."""
    entries = scenario.get("robots", {}).get("entries", [])
    if not entries:
        return None
    pose = entries[0].get("initial_pose", {})
    pos = pose.get("position") or pose.get("xyz")
    yaw = pose.get("orientation_deg")
    if pos is None or yaw is None:
        return None
    scene = scenario.get("scene") or {}
    scale = resolve_env_unit_scale(scene.get("units_in_meters", 1.0))
    if len(pos) < 2:
        raise ValueError("initial_pose must include at least X and Y")
    # Historical records include both XY and XYZ with trailing metadata.
    xyz = scale_env_position((pos[0], pos[1], pos[2] if len(pos) >= 3 else 0.0), scale)
    half = math.radians(float(yaw)) / 2.0
    if not all(map(math.isfinite, (*xyz, half))):
        raise ValueError("initial_pose coordinates and orientation_deg must be finite")
    return xyz, (math.cos(half), 0.0, 0.0, math.sin(half))


def _reset_passive(articulation, xyz, orientation):
    """Keep the live physics height when the legacy articulation exposes it."""
    x, y, z = xyz
    if hasattr(articulation, "get_world_pose"):
        z = float(articulation.get_world_pose()[0][2])
    elif hasattr(articulation, "get_world_poses"):
        z = float(articulation.get_world_poses()[0][0][2])
    articulation.set_world_pose((x, y, z), orientation)
    articulation.set_linear_velocity(np.zeros(3))
    articulation.set_angular_velocity(np.zeros(3))
    articulation.set_joint_velocities(np.zeros(articulation.num_dof))


class EpisodeStartup:
    """One robot and one scene per episode, including when a scene is reused."""

    def __init__(self, robot_name, scene_cfg, set_light):
        self.robot_name = robot_name
        self.scene = scene_category(scene_cfg)
        self.set_light = set_light
        self.use_light = should_use_camera_light(scene_cfg)
        self.early_light = False

    def robot_for(self, runner):
        for task in runner.current_tasks.values():
            robots = getattr(task, "robots", None)
            if robots and self.robot_name in robots:
                return robots[self.robot_name]
        return None

    def _bind_robot(self, runner):
        self.robot = self.robot_for(runner)
        profile = self.robot.get_startup_profile() if self.robot is not None else None
        self.profile = profile if profile and self.scene in profile.scenes else None
        self.controlled = bool(self.profile and self.profile.controlled_warmup)

    def prepare_light(self, runner):
        """Try lighting before play so the last controlled steps also prime the cameras."""
        self._bind_robot(runner)
        if self.controlled and self.use_light:
            try:
                self.set_light()
                self.early_light = True
            except Exception as exc:
                print(f"[BenchRunner] Will retry camera lighting during warmup: {exc}")

    def reset_pose(self, runner, scenario):
        # Timeline startup can replace the task's articulation or the robot itself.
        self._bind_robot(runner)
        if self.robot is None or self.robot.articulation is None:
            raise RuntimeError(f"Robot '{self.robot_name}' has no live articulation after timeline start")
        pose = _initial_pose(scenario)
        if pose is None:
            if self.profile is None:
                return  # Legacy passive scenes may supply the pose directly in the task.
            raise ValueError(f"Robot '{self.robot_name}' requires initial_pose.position or xyz and orientation_deg")
        position, orientation = pose
        if self.profile is None:
            _reset_passive(self.robot.articulation, position, orientation)
            return

        # Flush pending stage edits (e.g. character creation) before writing the root pose.
        if self.profile.sync_before_reset:
            runner.warm_up(steps=1, render=False, physics=True)
        floor_z = None
        if self.profile.needs_floor:
            prim_path = str(getattr(self.robot.config, "prim_path", "") or "")
            floor_z = PhysicsManager.query_ground_height(position, scenario.get("scene") or {}, prim_path)
            if floor_z is None:
                print("[BenchRunner] Ground not found; using the annotated height")
        self.robot.reset_for_episode(position, orientation, floor_z=floor_z)

    def _warm_up(self, runner, steps):
        if not self.controlled:
            runner.warm_up(steps=steps, render=True, physics=True)
            return
        for _ in range(steps):
            self.robot.apply_warmup_action()
            runner.warm_up(steps=1, render=True, physics=True)

    def stabilize(self, runner, scenario, steps, light_steps, after_warmup=None):
        self.reset_pose(runner, scenario)
        late_light = self.use_light and not self.early_light
        count = steps + (light_steps if self.use_light else 0)
        if self.controlled and self.profile.warmup_seconds is not None:
            count = max(1, round(self.profile.warmup_seconds / runner.dt))
        print(f"[BenchRunner] Warmup: {count} steps, controlled={self.controlled}")
        late_steps = min(light_steps, count) if late_light else 0
        if count > late_steps:
            self._warm_up(runner, count - late_steps)
        if late_light:
            self.set_light()
            if late_steps:
                self._warm_up(runner, late_steps)
        if after_warmup is not None:
            after_warmup()
