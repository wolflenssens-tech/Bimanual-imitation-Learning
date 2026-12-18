"""Run a trained bimanual HIL-SERL policy on the robot: no learner, no corrections, no classifier (option A).
Same yaml as the actor (robot, cameras, fps, reset); the model comes from the Hub or a local checkpoint folder.

  python bimanual_run_policy.py --config_path=SO-101.hilserl.yaml --model=wolfL/bimanual_hilserl_v001 --policy.device=cpu

Stop with Ctrl+C. The policy outputs delta joint actions, so max_delta_deg must match training: it is read from
bimanual_meta.json inside the model (written by bimanual_push_model.py), else from the yaml.
"""
import json
import logging
import os
import time
from dataclasses import dataclass

import numpy as np
import torch

from bimanual_env import BimanualRobotEnv
from bimanual_rl import BimanualRLConfig, delta_to_target, obs_to_tensors
from lerobot.configs import parser
from lerobot.utils.constants import OBS_STATE

META_FILE = "bimanual_meta.json"


@dataclass
class RunPolicyConfig(BimanualRLConfig):
    model: str = ""  # Hub repo id or local folder with config.json / model.safetensors (a checkpoint's pretrained_model/)
    episodes: int = 1  # episodes to run; each lasts env.processor.reset.control_time_s


def read_meta(model: str) -> dict:
    """bimanual_meta.json from a local folder or Hub repo; {} when absent."""
    try:
        if os.path.isdir(model):
            path = os.path.join(model, META_FILE)
            if not os.path.exists(path):
                return {}
        else:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(model, META_FILE)
        with open(path) as f:
            return json.load(f)
    except Exception as e:  # missing file on the Hub raises EntryNotFoundError
        logging.info(f"no {META_FILE} in {model} ({type(e).__name__}); using the yaml value")
        return {}


def run_episode(env, policy_fn, max_delta: float, should_stop=lambda: False) -> int:
    """Reset, then step until the env truncates. Returns the number of steps taken."""
    obs, _ = env.reset()
    steps = 0
    while not should_stop():
        state = obs[OBS_STATE]
        target = delta_to_target(policy_fn(obs), state, max_delta)
        obs, _, terminated, truncated, _ = env.step(target)
        steps += 1
        if terminated or truncated:
            break
    return steps


@parser.wrap()
def main(cfg: RunPolicyConfig):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.gaussian_actor.modeling_gaussian_actor import GaussianActorPolicy
    from lerobot.robots.utils import make_robot_from_config
    from lerobot.utils.device_utils import get_safe_torch_device

    if not cfg.model:
        raise SystemExit("pass --model=<hub repo id or local pretrained_model folder>")
    max_delta = float(read_meta(cfg.model).get("max_delta_deg", cfg.max_delta_deg))
    device = get_safe_torch_device(cfg.policy.device, log=True)

    policy = GaussianActorPolicy.from_pretrained(cfg.model).to(device).eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=cfg.model)
    keys = list(policy.config.input_features)

    def policy_fn(obs: dict) -> np.ndarray:
        with torch.no_grad():
            batch = pre.process_observation(obs_to_tensors(obs, keys, device))
            action = post.process_action(policy.select_action(batch))
        return action.reshape(-1).cpu().numpy()

    env_cfg, reset = cfg.env, cfg.env.processor.reset
    robot = make_robot_from_config(env_cfg.robot)
    env = BimanualRobotEnv(
        robot,
        reset_pose=None if reset is None or reset.fixed_reset_joint_positions is None else dict(
            zip(list(robot.action_features), reset.fixed_reset_joint_positions, strict=True)),
        reset_time_s=reset.reset_time_s if reset else 5.0,
        fps=env_cfg.fps,
        max_episode_steps=int(reset.control_time_s * env_cfg.fps) if reset else None,
    )
    logging.info(f"running {cfg.model} (max_delta_deg={max_delta}, device={device})")
    try:
        for ep in range(cfg.episodes):
            steps = run_episode(env, policy_fn, max_delta)
            logging.info(f"episode {ep + 1}/{cfg.episodes}: {steps} steps")
            if ep + 1 < cfg.episodes:
                time.sleep(reset.reset_time_s if reset else 5.0)  # time to reset the blocks by hand
    except KeyboardInterrupt:
        logging.info("stopped")
    finally:
        env.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
