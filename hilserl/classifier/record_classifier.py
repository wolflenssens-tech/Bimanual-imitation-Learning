"""Record a reward-classifier dataset with both arms, labelled while you record (draft plan step 4).

The two-arm counterpart of `python -m lerobot.rl.gym_manipulator` with mode=record and terminate_on_success=false, which
only supports one arm. The leaders drive the followers through BimanualRobotEnv, so the images are 128x128 and resized
exactly like in live_classifier_test.py and the actor: no resize step is needed afterwards.

Keys:  right arrow = success: records success_time_s more seconds labelled 1.0, saves, goes to the next episode
       up arrow    = failed: saves the episode with every frame labelled 0.0, goes to the next episode
Frames before the right arrow are 0.0 (next.reward). An episode without a key press ends after episode_time_s as failed.
Ctrl+C stops early: saved episodes are kept, the unfinished one is dropped, nothing is pushed.
The keys are global on Windows: do not use the arrows in another window while recording.

Run (same --robot.* / --teleop.* args as live_classifier_test.py):
  python hilserl/classifier/record_classifier.py --robot.type=bi_so_follower ... --teleop.type=bi_so_leader ... \
      --repo_id=wolfL/bimanual_classifier_v2 --num_episodes=20
Run `$env:SVT_LOG="1"` first in PowerShell, or the video encoder floods the terminal and hides the prompts.
Add --resume=true to add episodes to a dataset that is already on this computer.
"""
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # hilserl/, for bimanual_env

from bimanual_env import BimanualRobotEnv  # noqa: E402  (also registers opencv cameras and bi_so_follower)
from lerobot.configs import parser  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.robots import RobotConfig  # noqa: E402
from lerobot.robots.utils import make_robot_from_config  # noqa: E402
from lerobot.teleoperators import (  # noqa: E402, F401
    TeleoperatorConfig,
    bi_so_leader,
    make_teleoperator_from_config,
)
from lerobot.utils.constants import ACTION, DONE, HF_LEROBOT_HOME, OBS_STATE, REWARD  # noqa: E402
from lerobot.utils.keyboard_input import create_key_listener  # noqa: E402


@dataclass
class RecordConfig:
    robot: RobotConfig
    teleop: TeleoperatorConfig
    repo_id: str
    task: str = "Place a block in front, then stack another block on top of it"
    num_episodes: int = 20  # episodes to record in this run
    episode_time_s: float = 60.0  # without a key press, an episode is saved as failed after this time
    success_time_s: float = 2.0  # keeps recording (label 1.0) this long after the right arrow
    reset_time_s: float = 8.0
    fps: int = 10  # same as the live test and the actor
    resume: bool = False  # add to an existing local dataset
    push_to_hub: bool = False
    private: bool = True


class Keys:
    """Remembers key presses between steps. `press` is called from the keyboard thread."""

    def __init__(self):
        self.clear()

    def clear(self) -> None:
        self.success = self.failed = False

    def press(self, key: str) -> None:
        if self.success or self.failed:
            return  # the first key of an episode counts
        if key == "right":
            self.success = True
            beep(1200)
        elif key == "up":
            self.failed = True


def beep(freq: int) -> None:
    try:
        import winsound
    except ImportError:
        return
    threading.Thread(target=winsound.Beep, args=(freq, 200), daemon=True).start()


def dataset_features(env: BimanualRobotEnv) -> dict:
    n = len(env.joint_names)
    feats = {
        ACTION: {"dtype": "float32", "shape": (n,), "names": list(env.joint_names)},
        OBS_STATE: {"dtype": "float32", "shape": (n,), "names": list(env.joint_names)},
        REWARD: {"dtype": "float32", "shape": (1,), "names": None},
        DONE: {"dtype": "bool", "shape": (1,), "names": None},
    }
    for k, space in env.observation_space.spaces.items():
        if k != OBS_STATE:
            feats[k] = {"dtype": "video", "shape": tuple(space.shape), "names": ["height", "width", "channels"]}
    return feats


def open_dataset(cfg: RecordConfig, env: BimanualRobotEnv, root: Path) -> LeRobotDataset:
    feats = dataset_features(env)
    if not cfg.resume:
        return LeRobotDataset.create(cfg.repo_id, cfg.fps, feats, root=root, robot_type=env.robot.robot_type,
                                     streaming_encoding=True, encoder_threads=2)
    ds = LeRobotDataset.resume(cfg.repo_id, root=root, streaming_encoding=True, encoder_threads=2)
    have = {k: tuple(v["shape"]) for k, v in ds.meta.features.items()}
    wrong = [k for k, v in feats.items() if have.get(k) != tuple(v["shape"])]
    if ds.fps != cfg.fps or wrong:
        raise SystemExit(f"{cfg.repo_id} was not made by this recorder (fps {ds.fps}, different features: {wrong}); "
                         "use a new --repo_id")
    return ds


def check_target(cfg: RecordConfig, root: Path) -> None:
    """Stop before anything moves if this run would overwrite an existing dataset."""
    if cfg.resume:
        if not (root / "meta" / "info.json").exists():
            raise SystemExit(f"--resume=true, but there is no dataset in {root}")
        return
    if root.exists():
        raise SystemExit(f"{root} already exists: add --resume=true to add episodes, or use a new --repo_id")
    if cfg.push_to_hub:
        from huggingface_hub import HfApi

        if HfApi().repo_exists(cfg.repo_id, repo_type="dataset"):
            raise SystemExit(f"{cfg.repo_id} already exists on the Hub and would be overwritten: use a new --repo_id")


def record(env, teleop, dataset, keys: Keys, cfg: RecordConfig, clock=time.perf_counter) -> int:
    """Record cfg.num_episodes episodes; returns how many were saved. Only complete episodes are saved."""

    def leader_action() -> np.ndarray:
        act = teleop.get_action()
        return np.array([act[j] for j in env.joint_names], dtype=np.float32)

    obs, _ = env.reset()
    saved = 0
    while saved < cfg.num_episodes:
        # ---- reset time: the leaders keep driving the followers, nothing is recorded
        print(f"\n||| RESET: place the blocks ({cfg.reset_time_s:.0f} s)", flush=True)
        beep(500)
        t0 = clock()
        while clock() - t0 < cfg.reset_time_s:
            obs, *_ = env.step(leader_action())

        # ---- episode
        print(f">>> EPISODE {saved + 1}/{cfg.num_episodes}: GO  (right arrow = success, up arrow = failed)", flush=True)
        beep(900)
        keys.clear()
        t0, t_success, label, frames, positives, ended = clock(), 0.0, 0.0, 0, 0, False
        while not ended:
            action = leader_action()
            next_obs, *_ = env.step(action)
            if label:
                ended = clock() - t_success >= cfg.success_time_s
            else:
                ended = keys.failed or (not keys.success and clock() - t0 >= cfg.episode_time_s)
            dataset.add_frame({**obs, ACTION: action, REWARD: np.array([label], dtype=np.float32),
                               DONE: np.array([ended], dtype=bool), "task": cfg.task})
            frames, positives = frames + 1, positives + int(label)
            obs = next_obs
            # The label belongs to the image: only images taken after the key press count as success.
            if keys.success and not label:
                label, t_success = 1.0, clock()
                print(f"    SUCCESS: recording {cfg.success_time_s:.0f} s more", flush=True)

        dataset.save_episode()
        saved += 1
        print(f"    saved as {'SUCCESS' if positives else 'FAILED'}: {frames} frames, {positives} labelled success ({frames / (clock() - t0):.1f} fps)", flush=True)
    return saved


@parser.wrap()
def main(cfg: RecordConfig):
    root = HF_LEROBOT_HOME / cfg.repo_id
    check_target(cfg, root)

    keys = Keys()
    teleop = make_teleoperator_from_config(cfg.teleop)
    env = dataset = listener = None
    finished = False
    try:
        teleop.connect()
        env = BimanualRobotEnv(make_robot_from_config(cfg.robot), fps=cfg.fps)
        dataset = open_dataset(cfg, env, root)
        listener = create_key_listener(keys.press)
        if listener is None:
            raise SystemExit("no keyboard available: run this in an interactive terminal")
        record(env, teleop, dataset, keys, cfg)
        finished = True
    except KeyboardInterrupt:
        print("\nstopped with Ctrl+C")
    finally:
        # Also after a crash (e.g. a camera that stays stuck): close the files, so the saved episodes stay usable.
        try:
            if dataset is not None:
                if dataset.has_pending_frames():
                    dataset.clear_episode_buffer()
                dataset.finalize()
                print(f"\n{dataset.meta.total_episodes} episodes, {dataset.meta.total_frames} frames in {root}")
        finally:
            if listener is not None:
                listener.stop()
            if env is not None:
                env.close()
            if teleop.is_connected:
                teleop.disconnect()

    if cfg.push_to_hub and finished and dataset.meta.total_episodes:
        dataset.push_to_hub(private=cfg.private)
        print(f"pushed to {cfg.repo_id}")
    elif cfg.push_to_hub:
        print("not pushed")


if __name__ == "__main__":
    main()
