"""Real-robot test of the leader takeover (plan step 3). No policy, no classifier, nothing saved.

The "policy" just holds the follower's current pose, so you can practise the DAgger-style handover:
  enter -> PAUSED (leaders are driven to the follower pose), space -> CORRECTING (you move the leaders,
  followers copy), space -> PAUSED, enter -> back to AUTONOMOUS (hold).  esc = stop.

Run with the same --robot.* / --teleop.* args as record_with_timer.py (needs an interactive terminal).
"""
from dataclasses import dataclass

import numpy as np

from bimanual_env import BimanualRobotEnv
from bimanual_takeover import LeaderTakeover
from lerobot.cameras import opencv  # noqa: F401  (registers the "opencv" camera type)
from lerobot.configs import parser
from lerobot.robots import RobotConfig, bi_so_follower  # noqa: F401
from lerobot.robots.utils import make_robot_from_config
from lerobot.teleoperators import TeleoperatorConfig, bi_so_leader, make_teleoperator_from_config  # noqa: F401
from lerobot.utils.constants import OBS_STATE


@dataclass
class TakeoverTestConfig:
    robot: RobotConfig
    teleop: TeleoperatorConfig
    fps: int = 10


@parser.wrap()
def main(cfg: TakeoverTestConfig):
    env = BimanualRobotEnv(make_robot_from_config(cfg.robot), fps=cfg.fps)
    teleop = make_teleoperator_from_config(cfg.teleop)
    teleop.connect()
    takeover = LeaderTakeover(teleop, env.joint_names)
    takeover.start()
    try:
        obs, _ = env.reset()
        last_phase = None
        while not takeover.stop_requested.is_set():
            state = obs[OBS_STATE]
            action = takeover.act(policy_action=state, current_follower_action=state)  # "policy" = hold
            obs, _, _, _, info = env.step(action)
            if takeover.phase != last_phase:
                print(f"\nphase: {takeover.phase.value}  intervention={takeover.is_intervention}", flush=True)
                last_phase = takeover.phase
    except KeyboardInterrupt:
        pass
    finally:
        takeover.shutdown()
        teleop.disconnect()
        env.close()


if __name__ == "__main__":
    main()
