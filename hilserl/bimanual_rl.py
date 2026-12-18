"""Bimanual HIL-SERL pieces (plan steps 4-6): actor loop with delta joint actions, classifier reward and
DAgger-style leader takeover, plus the offline-demo action conversion for the learner.

Reused from lerobot 0.7.0: the learner, the actor<->learner gRPC transport, the SAC policy/algorithm, the replay buffer.
Replaced: lerobot.rl.actor.act_with_policy (it builds the single-arm env/processors from gym_manipulator).

Action convention (decided with the user): the policy outputs 12 values in [-1, 1]; one unit is `max_delta_deg`
degrees from the CURRENT joint position:  target = state + a * max_delta   (gripper joints too, units as the robot).
Executed actions stored for the learner (policy or leader) are in that same normalised delta space.
"""
import logging
import time
from dataclasses import dataclass

import numpy as np
import torch

from bimanual_best import STOP_KEY
from bimanual_env import BimanualRobotEnv  # also registers opencv cameras and bi_so_follower
from bimanual_takeover import LeaderTakeover, Phase
from lerobot.teleoperators import bi_so_leader  # noqa: F401  (registers bi_so_leader so the yaml parses on the learner too)
from lerobot.rl.train_rl import TrainRLServerPipelineConfig
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE
from lerobot.utils.transition import Transition


@dataclass
class BimanualRLConfig(TrainRLServerPipelineConfig):
    max_delta_deg: float = 5.0  # joint change per step for a policy action of 1.0 (also scales leader corrections)
    handover_s: float = 2.0  # time to drive the leaders to the follower pose when pausing
    classifier_stats_repo: str = "wolfL/bimanual_classifier"  # dataset whose meta/stats.json the classifier used
    classifier_hold_steps: int = 2  # consecutive steps above threshold before success is declared
    dump_dir: str = ""  # if set: save the 3 camera images (one PNG, p in the name) whenever the classifier is above the threshold
    dump_every: int = 2  # ... but only every Nth such step
    dump_max: int = 300  # ... and at most this many files


# ---------------------------------------------------------------------------------------------------------------
# Action conversion
# ---------------------------------------------------------------------------------------------------------------
def delta_to_target(a_norm: np.ndarray, state: np.ndarray, max_delta: float) -> np.ndarray:
    return state + np.clip(a_norm, -1.0, 1.0) * max_delta


def target_to_delta(target: np.ndarray, state: np.ndarray, max_delta: float) -> np.ndarray:
    return np.clip((target - state) / max_delta, -1.0, 1.0)


def convert_offline_actions_to_delta(buffer, max_delta: float) -> None:
    """In place: dataset actions are absolute joint targets; the learner needs normalised deltas.

    Uses the buffer's own stored states (raw, un-normalised): delta = clip((action - state) / max_delta, -1, 1).
    """
    n = buffer.size if hasattr(buffer, "size") else len(buffer)
    state = buffer.states[OBS_STATE][:n].float()
    abs_action = buffer.actions[:n].float()
    buffer.actions[:n] = torch.clamp((abs_action - state) / max_delta, -1.0, 1.0).to(buffer.actions.dtype)


# ---------------------------------------------------------------------------------------------------------------
# Observation helpers
# ---------------------------------------------------------------------------------------------------------------
def obs_to_tensors(obs: dict, keys, device="cpu") -> dict[str, torch.Tensor]:
    """Env observation (numpy) -> policy input dict with batch dim: state (1,12) float, images (1,3,H,W) in [0,1]."""
    out = {}
    for k in keys:
        v = obs[k]
        if k == OBS_STATE:
            t = torch.from_numpy(np.asarray(v, dtype=np.float32)).unsqueeze(0)
        else:
            t = torch.from_numpy(np.asarray(v)).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
        out[k] = t.to(device)
    return out


class ClassifierReward:
    """Reward classifier on the live env observation (CPU is enough). Same normalisation as training."""

    def __init__(self, model_path: str, stats_repo: str, device: str = "cpu"):
        import json

        from huggingface_hub import hf_hub_download

        from lerobot.rewards.classifier.modeling_classifier import Classifier

        self.device = device
        self.model = Classifier.from_pretrained(model_path).to(device).eval()
        self.keys = [k for k in self.model.config.input_features if k.startswith("observation.image")]
        with open(hf_hub_download(stats_repo, "meta/stats.json", repo_type="dataset")) as f:
            stats = json.load(f)
        self.mean = {k: torch.tensor(stats[k]["mean"], dtype=torch.float32).view(3, 1, 1) for k in self.keys}
        self.std = {k: torch.tensor(stats[k]["std"], dtype=torch.float32).view(3, 1, 1) for k in self.keys}

    def __call__(self, obs: dict) -> float:
        xs = []
        for k in self.keys:
            img = torch.from_numpy(np.asarray(obs[k])).permute(2, 0, 1).float() / 255.0
            xs.append(((img - self.mean[k]) / (self.std[k] + 1e-8)).unsqueeze(0).to(self.device))
        with torch.no_grad():
            return float(self.model.predict(xs).probabilities.reshape(-1)[0])


def reset_countdown(seconds: float, stop_event, shutdown_event, say=print, sleep=time.sleep) -> bool:
    """Tell the user to reset the environment and count down (the followers just hold their last pose: nothing is sent).
    Returns False if the run should stop (q/esc or shutdown) instead of starting the next episode."""
    say("\n*** EPISODE DONE: RESET THE ENVIRONMENT (put the blocks back) ***")
    for left in range(int(np.ceil(seconds)), 0, -1):
        if stop_event.is_set() or shutdown_event.is_set():
            return False
        say(f"    next episode starts in {left} s")
        sleep(1.0)
    say("*** GO: next episode ***\n")
    return not (stop_event.is_set() or shutdown_event.is_set())


class FireDumper:
    """Saves the images the classifier saw when it fired (p above the threshold): one PNG with the camera views side by side."""

    def __init__(self, dump_dir: str, every: int = 2, max_files: int = 300):
        import os

        self.dir, self.every, self.max_files, self.n_seen, self.n_saved = dump_dir, max(1, every), max_files, 0, 0
        if dump_dir:
            os.makedirs(dump_dir, exist_ok=True)

    def maybe(self, obs: dict, keys: list[str], prob: float, step: int) -> bool:
        import os

        import cv2

        if not self.dir or self.n_saved >= self.max_files:
            return False
        self.n_seen += 1
        if (self.n_seen - 1) % self.every:
            return False
        tiles = np.hstack([np.asarray(obs[k]) for k in keys])  # RGB, same order as the classifier's keys
        cv2.imwrite(os.path.join(self.dir, f"step{step:06d}_p{prob:.2f}.png"), cv2.cvtColor(tiles, cv2.COLOR_RGB2BGR))
        self.n_saved += 1
        return True


# ---------------------------------------------------------------------------------------------------------------
# One actor step (testable with fakes)
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class StepResult:
    transition: Transition | None  # None while PAUSED or on a handover step (state jumps, nothing to learn)
    reward: float
    done: bool
    truncated: bool
    is_intervention: bool
    prob: float


class ActorLoop:
    def __init__(self, env: BimanualRobotEnv, takeover: LeaderTakeover, policy_fn, reward_fn, policy_keys,
                 max_delta: float, success_threshold: float = 0.7, hold_steps: int = 2,
                 success_reward: float = 1.0, terminate_on_success: bool = True):
        self.env, self.takeover, self.policy_fn, self.reward_fn = env, takeover, policy_fn, reward_fn
        self.keys = list(policy_keys)
        self.max_delta = max_delta
        self.thr, self.hold, self.success_reward = success_threshold, hold_steps, success_reward
        self.terminate_on_success = terminate_on_success
        self.obs = None
        self._above = 0

    def reset(self) -> None:
        self.obs, _ = self.env.reset()
        self._above = 0

    def step(self) -> StepResult:
        obs, state = self.obs, self.obs[OBS_STATE]
        phase_before = self.takeover.phase
        a = self.policy_fn(obs) if phase_before == Phase.AUTONOMOUS else np.zeros_like(state)
        policy_target = delta_to_target(a, state, self.max_delta)
        final = self.takeover.act(policy_target, state)  # applies key transitions (may block during handover)
        phase_after = self.takeover.phase
        is_int = phase_after == Phase.CORRECTING

        next_obs, _, _, truncated, _ = self.env.step(final)
        prob = self.reward_fn(next_obs)
        self._above = self._above + 1 if prob > self.thr else 0
        success = self._above >= self.hold
        reward = self.success_reward if success else 0.0
        done = bool(success and self.terminate_on_success)

        transition = None
        if phase_after == phase_before and phase_after != Phase.PAUSED:
            action = torch.from_numpy(target_to_delta(final, state, self.max_delta).astype(np.float32)).unsqueeze(0)
            transition = Transition(
                state=obs_to_tensors(obs, self.keys), action=action, reward=reward,
                next_state=obs_to_tensors(next_obs, self.keys), done=done, truncated=bool(truncated),
                complementary_info={"discrete_penalty": torch.tensor([0.0]), "is_intervention": is_int},
            )
        self.obs = next_obs
        return StepResult(transition, reward, done, bool(truncated), is_int, prob)


# ---------------------------------------------------------------------------------------------------------------
# Replacement for lerobot.rl.actor.act_with_policy
# ---------------------------------------------------------------------------------------------------------------
def act_with_policy_bimanual(cfg: BimanualRLConfig, shutdown_event, parameters_queue, transitions_queue,
                             interactions_queue):
    from lerobot.cameras import opencv  # noqa: F401
    from lerobot.policies import make_policy, make_pre_post_processors
    from lerobot.processor import policy_output_to_transition, transition_to_policy_action
    from lerobot.robots import bi_so_follower  # noqa: F401
    from lerobot.robots.utils import make_robot_from_config
    from lerobot.rl.actor import (
        get_frequency_stats,
        push_transitions_to_transport_queue,
        update_policy_parameters,
    )
    from lerobot.rl.algorithms.factory import make_algorithm
    from lerobot.teleoperators import bi_so_leader, make_teleoperator_from_config  # noqa: F401
    from lerobot.transport.utils import python_object_to_bytes
    from lerobot.utils.device_utils import get_safe_torch_device
    from lerobot.utils.random_utils import set_seed
    from lerobot.utils.utils import TimerManager

    env_cfg, proc = cfg.env, cfg.env.processor
    set_seed(cfg.seed)
    device = get_safe_torch_device(cfg.policy.device, log=True)

    robot = make_robot_from_config(env_cfg.robot)
    reset = proc.reset
    env = BimanualRobotEnv(
        robot,
        reset_pose=None if reset is None or reset.fixed_reset_joint_positions is None else dict(
            zip(list(robot.action_features), reset.fixed_reset_joint_positions, strict=True)),
        reset_time_s=reset.reset_time_s if reset else 5.0,
        fps=env_cfg.fps,
        max_episode_steps=int(reset.control_time_s * env_cfg.fps) if reset else None,
    )
    teleop = make_teleoperator_from_config(env_cfg.teleop)
    teleop.connect()
    takeover = LeaderTakeover(teleop, env.joint_names, handover_s=cfg.handover_s)
    takeover.start()

    clf_cfg = proc.reward_classifier
    reward_fn = ClassifierReward(clf_cfg.pretrained_path, cfg.classifier_stats_repo, device="cpu")

    policy = make_policy(cfg=cfg.policy, env_cfg=env_cfg).to(device).eval()
    algorithm = make_algorithm(cfg=cfg.algorithm, policy=policy)
    preprocessor, postprocessor = make_pre_post_processors(policy_cfg=cfg.policy, dataset_stats=cfg.policy.dataset_stats)
    keys = list(cfg.policy.input_features)

    def policy_fn(obs: dict) -> np.ndarray:
        batch = obs_to_tensors(obs, keys, device)
        with torch.no_grad():
            normalized = preprocessor.process_observation(batch)
            action = transition_to_policy_action(policy_output_to_transition(policy.select_action(batch=normalized)))
            action = postprocessor.process_action(action)
        return action.reshape(-1).cpu().numpy()

    loop = ActorLoop(env, takeover, policy_fn, reward_fn, keys, cfg.max_delta_deg,
                     success_threshold=clf_cfg.success_threshold, hold_steps=cfg.classifier_hold_steps,
                     success_reward=clf_cfg.success_reward,
                     terminate_on_success=True if reset is None else reset.terminate_on_success)

    buffer, sum_reward, ep_steps, ep_int_steps, ep_int = [], 0.0, 0, 0, False
    dumper = FireDumper(cfg.dump_dir, cfg.dump_every, cfg.dump_max)
    timer = TimerManager("Policy inference", log=False)
    loop.reset()
    try:
        for interaction_step in range(cfg.policy.online_steps):
            if shutdown_event.is_set():
                logging.info("[ACTOR] stopping")
                return
            if takeover.stop_requested.is_set():  # q / esc: hand over the rest, tell the learner to push, then stop
                logging.info("[ACTOR] stop key pressed: sending the last data and the stop message to the learner")
                if buffer:
                    push_transitions_to_transport_queue(transitions=buffer, transitions_queue=transitions_queue)
                interactions_queue.put(python_object_to_bytes(
                    {"Interaction step": interaction_step, STOP_KEY: True}))
                time.sleep(3.0)  # the sender threads stop at shutdown_event: give them time to deliver
                shutdown_event.set()  # actor_cli joins the sender threads, which only end when this is set
                return
            with timer:
                res = loop.step()
            if res.prob > clf_cfg.success_threshold:
                dumper.maybe(loop.obs, reward_fn.keys, res.prob, interaction_step)
            if res.transition is not None:
                buffer.append(res.transition)
                sum_reward += res.reward
                ep_steps += 1
                if res.is_intervention:
                    ep_int, ep_int_steps = True, ep_int_steps + 1
            if res.done or res.truncated:
                logging.info(f"[ACTOR] step {interaction_step}: episode reward {sum_reward} (p={res.prob:.2f})")
                update_policy_parameters(algorithm=algorithm, parameters_queue=parameters_queue, device=device)
                if buffer:
                    push_transitions_to_transport_queue(transitions=buffer, transitions_queue=transitions_queue)
                interactions_queue.put(python_object_to_bytes({
                    "Episodic reward": sum_reward, "Interaction step": interaction_step,
                    "Episode intervention": int(ep_int),
                    "Intervention rate": ep_int_steps / ep_steps if ep_steps else 0.0,
                    **get_frequency_stats(timer),
                }))
                timer.reset()
                buffer, sum_reward, ep_steps, ep_int_steps, ep_int = [], 0.0, 0, 0, False
                takeover.end_episode()  # a correction that reached success ends here; leaders free, back to autonomous
                if not reset_countdown(reset.reset_time_s if reset else 8.0, takeover.stop_requested, shutdown_event):
                    continue  # q/esc or shutdown during the countdown: the top of the loop handles it
                loop.reset()
    finally:
        takeover.shutdown()
        teleop.disconnect()
        env.close()
