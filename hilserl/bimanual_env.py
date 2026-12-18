"""BimanualRobotEnv: gym env for bi_so_follower in JOINT space (plan step 2 of the bimanual HIL-SERL draft).

Why not lerobot.rl.gym_manipulator.RobotEnv: it reads `robot.bus.motors` (one arm) and uses a 3-dim end-effector
action. bi_so_follower is two SOFollower arms with no `.bus`, so this env uses only the generic Robot API:
`robot.action_features`, `robot.get_observation()`, `robot.send_action()`.

  observation: {"observation.state": float32[12], "observation.images.<cam>": uint8 [128,128,3] for each camera}
  action:      float32[12] absolute joint targets, same order/units as robot.action_features
               (left_* first, then right_*; degrees + gripper 0-100 with use_degrees=True)
  reward:      always 0.0 here; the reward classifier is plugged in later (plan step 3/4)
  interventions: info[TeleopEvents.IS_INTERVENTION] is always False here; leader takeover is plan step 3.

Real-robot check (moves nothing unless you pass --move):
  python bimanual_env.py --robot.type=bi_so_follower --robot.id=bimanual_follower <same --robot.* args as record>
"""
import logging
import time
from dataclasses import dataclass

import cv2
import gymnasium as gym
import numpy as np

from lerobot.cameras import opencv  # noqa: F401  (registers the "opencv" camera type)
from lerobot.configs import parser
from lerobot.robots import RobotConfig, bi_so_follower  # noqa: F401  (registers bi_so_follower)
from lerobot.robots.utils import make_robot_from_config
from lerobot.teleoperators.utils import TeleopEvents
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE
from lerobot.utils.robot_utils import precise_sleep


class BimanualRobotEnv(gym.Env):
    OBS_RETRIES = 5  # camera read attempts per step before giving up
    OBS_RETRY_WAIT_S = 0.2

    def __init__(
        self,
        robot,
        reset_pose: dict[str, float] | None = None,
        reset_time_s: float = 5.0,
        image_size: tuple[int, int] = (128, 128),
        fps: int = 10,
        max_episode_steps: int | None = None,
        action_low: float | np.ndarray = -np.inf,
        action_high: float | np.ndarray = np.inf,
    ) -> None:
        super().__init__()
        self.robot = robot
        if not self.robot.is_connected:
            self.robot.connect()

        self.joint_names = list(robot.action_features)  # e.g. left_shoulder_pan.pos ... right_gripper.pos
        # Camera names as they appear in observations (left_wrist, right_wrist, top). NOT robot.cameras: the bimanual
        # robot merges both arms' camera dicts there, so the two `wrist` cameras collide and lose their prefixes.
        self.image_keys = [k for k, v in robot.observation_features.items() if isinstance(v, tuple)]
        self.image_size = tuple(image_size)  # (H, W), 128x128 because the reward classifier needs it
        self.reset_pose = reset_pose  # {joint_name: value}; None = do not move on reset
        self.reset_time_s = reset_time_s
        self.dt = 1.0 / fps
        self.max_episode_steps = max_episode_steps
        self.current_step = 0

        if reset_pose is not None:
            missing = set(self.joint_names) - set(reset_pose)
            if missing:
                raise ValueError(f"reset_pose is missing joints: {sorted(missing)}")

        n = len(self.joint_names)
        self.action_space = gym.spaces.Box(low=action_low, high=action_high, shape=(n,), dtype=np.float32)
        h, w = self.image_size
        spaces = {OBS_STATE: gym.spaces.Box(-np.inf, np.inf, shape=(n,), dtype=np.float32)}
        for k in self.image_keys:
            spaces[f"{OBS_IMAGES}.{k}"] = gym.spaces.Box(0, 255, shape=(h, w, 3), dtype=np.uint8)
        self.observation_space = gym.spaces.Dict(spaces)

    def _get_observation(self) -> dict:
        # A USB camera can stall for a moment (lerobot raises TimeoutError when its latest frame is > 500 ms old).
        # Retry a few times with a fresh read (never reuse an old frame); only raise if it stays stuck.
        for attempt in range(self.OBS_RETRIES):
            try:
                raw = self.robot.get_observation()
                break
            except TimeoutError:
                if attempt == self.OBS_RETRIES - 1:
                    raise
                logging.warning("camera frame too old, retrying (%d/%d)", attempt + 1, self.OBS_RETRIES - 1)
                time.sleep(self.OBS_RETRY_WAIT_S)
        obs = {OBS_STATE: np.array([raw[j] for j in self.joint_names], dtype=np.float32)}
        h, w = self.image_size
        for k in self.image_keys:
            img = np.asarray(raw[k])
            obs[f"{OBS_IMAGES}.{k}"] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        return obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        if self.reset_pose is not None:
            self._move_to(self.reset_pose, self.reset_time_s)
        self.current_step = 0
        return self._get_observation(), {TeleopEvents.IS_INTERVENTION: False}

    def _move_to(self, target: dict[str, float], duration_s: float) -> None:
        """Linear ramp from the current joints to `target` using send_action (honours max_relative_target)."""
        raw = self.robot.get_observation()
        start = np.array([raw[j] for j in self.joint_names], dtype=np.float64)
        end = np.array([target[j] for j in self.joint_names], dtype=np.float64)
        steps = max(int(duration_s / 0.033), 1)
        for i in range(1, steps + 1):
            pose = start + (end - start) * i / steps
            self.robot.send_action({j: float(v) for j, v in zip(self.joint_names, pose, strict=True)})
            precise_sleep(0.033)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (len(self.joint_names),):
            raise ValueError(f"action must have shape ({len(self.joint_names)},), got {action.shape}")
        t0 = time.perf_counter()
        self.robot.send_action({j: float(v) for j, v in zip(self.joint_names, action, strict=True)})
        precise_sleep(max(self.dt - (time.perf_counter() - t0), 0.0))
        obs = self._get_observation()
        self.current_step += 1
        truncated = self.max_episode_steps is not None and self.current_step >= self.max_episode_steps
        return obs, 0.0, False, truncated, {TeleopEvents.IS_INTERVENTION: False}

    def close(self) -> None:
        if self.robot.is_connected:
            self.robot.disconnect()


@dataclass
class CheckConfig:
    robot: RobotConfig
    steps: int = 20
    move: bool = False  # if True, send the CURRENT position as action for `steps` steps (holds still)


@parser.wrap()
def main(cfg: CheckConfig):
    env = BimanualRobotEnv(make_robot_from_config(cfg.robot), fps=10)
    try:
        obs, info = env.reset()
        print("joints:", env.joint_names)
        print("obs keys/shapes:", {k: v.shape for k, v in obs.items()})
        print("action_space:", env.action_space)
        if cfg.move:
            for _ in range(cfg.steps):
                obs, r, term, trunc, info = env.step(obs[OBS_STATE])  # hold current pose
            print(f"{cfg.steps} hold steps ok; reward={r} info={info}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
