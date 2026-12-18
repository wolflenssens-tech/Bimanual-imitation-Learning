"""Live classifier test on the laptop: teleoperate with the leaders, print classifier success in the terminal.

Leader arms drive the followers (like recording, but nothing is saved). Every step the 3 cameras (resized to
128x128 by BimanualRobotEnv) go through the reward classifier on CPU; the terminal shows the probability and
prints SUCCESS / not success when the state changes. No policy, no dataset, no upload.

CPU is enough: the classifier is a small ResNet10 on three 128x128 images per step.

Run (same --robot.* / --teleop.* args as record_with_timer.py):
  python live_classifier_test.py --robot.type=bi_so_follower ... --teleop.type=bi_so_leader ... \
      --model=wolfL/bimanual_reward_classifier --stats_repo=wolfL/bimanual_classifier --threshold=0.7
Add --dump_dir=live_dump to save what the classifier sees (3 tiles per PNG, order = classifier keys).
Stop with Ctrl+C.
"""
import json
import os
import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download

from bimanual_env import BimanualRobotEnv
from lerobot.cameras import opencv  # noqa: F401  (registers the "opencv" camera type)
from lerobot.configs import parser
from lerobot.rewards.classifier.modeling_classifier import Classifier
from lerobot.robots import RobotConfig, bi_so_follower  # noqa: F401
from lerobot.robots.utils import make_robot_from_config
from lerobot.teleoperators import TeleoperatorConfig, bi_so_leader, make_teleoperator_from_config  # noqa: F401


@dataclass
class LiveConfig:
    robot: RobotConfig
    teleop: TeleoperatorConfig
    model: str = "wolfL/bimanual_reward_classifier"
    stats_repo: str = "wolfL/bimanual_classifier"  # dataset whose meta/stats.json the classifier was trained with
    threshold: float = 0.7
    hold_steps: int = 3  # consecutive steps above threshold before it counts as SUCCESS
    fps: int = 10
    device: str = "cpu"
    dump_dir: str = ""  # if set: every dump_every steps save the 3 images the classifier sees (one PNG, p in the name)
    dump_every: int = 10


@parser.wrap()
def main(cfg: LiveConfig):
    model = Classifier.from_pretrained(cfg.model).to(cfg.device).eval()
    keys = [k for k in model.config.input_features if k.startswith("observation.image")]
    with open(hf_hub_download(cfg.stats_repo, "meta/stats.json", repo_type="dataset")) as f:
        stats = json.load(f)
    mean = {k: torch.tensor(stats[k]["mean"], dtype=torch.float32).view(3, 1, 1) for k in keys}
    std = {k: torch.tensor(stats[k]["std"], dtype=torch.float32).view(3, 1, 1) for k in keys}

    env = BimanualRobotEnv(make_robot_from_config(cfg.robot), fps=cfg.fps)
    teleop = make_teleoperator_from_config(cfg.teleop)
    teleop.connect()
    missing = [k for k in keys if k not in env.observation_space.spaces]
    if missing:
        raise SystemExit(f"classifier expects cameras the env does not provide: {missing}")

    try:
        obs, _ = env.reset()
        above, success, step = 0, False, 0
        if cfg.dump_dir:
            os.makedirs(cfg.dump_dir, exist_ok=True)
        print("Teleoperate; Ctrl+C to stop.")
        while True:
            act = teleop.get_action()
            obs, *_ = env.step(np.array([act[j] for j in env.joint_names], dtype=np.float32))
            xs = []
            for k in keys:
                img = torch.from_numpy(obs[k]).permute(2, 0, 1).float() / 255.0  # HWC uint8 -> CHW [0,1]
                xs.append(((img - mean[k]) / (std[k] + 1e-8)).unsqueeze(0).to(cfg.device))
            with torch.no_grad():
                p = float(model.predict(xs).probabilities.reshape(-1)[0])
            if cfg.dump_dir and step % cfg.dump_every == 0:  # tiles in classifier key order: 
                tiles = np.hstack([obs[k] for k in keys])
                cv2.imwrite(os.path.join(cfg.dump_dir, f"{step:05d}_p{p:.2f}.png"), cv2.cvtColor(tiles, cv2.COLOR_RGB2BGR))
            step += 1
            above = above + 1 if p > cfg.threshold else 0
            now = above >= cfg.hold_steps
            print(f"\rp(success)={p:.2f}  {'SUCCESS' if now else 'not success'}      ", end="", flush=True)
            if now != success:
                print(f"\n>>> {'SUCCESS detected' if now else 'back to not success'} (p={p:.2f})")
                success = now
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        teleop.disconnect()
        env.close()


if __name__ == "__main__":
    main()
