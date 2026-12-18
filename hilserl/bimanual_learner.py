"""Bimanual HIL-SERL LEARNER (run it on a GPU machine, e.g. asylyx). It is lerobot's learner, plus:
  - offline demos (the dataset in the config) have their absolute joint-target actions converted to normalised
    delta actions, because the policy acts in delta space (see bimanual_rl.py);
  - the BEST saved checkpoint (highest rolling mean episodic reward, see bimanual_best.py) is copied to
    <output_dir>/best_model and pushed to a NEW private Hub repo (wolfL/bimanual_hilserl_vNNN) when you press q or
    esc on the actor, or stop the learner with Ctrl+C.  Needs a Hub login on this machine and a save_freq that is
    reached (see the yaml).

  python bimanual_learner.py --config_path=SO-101.hilserl.yaml --policy.device=cuda
"""
import functools
import logging

import lerobot.rl.learner as lerobot_learner
from bimanual_best import BestTracker
from bimanual_push_model import push_folder
from bimanual_rl import BimanualRLConfig, convert_offline_actions_to_delta
from lerobot.configs import parser
from lerobot.transport.utils import bytes_to_python_object


def build_patches(learner, tracker: BestTracker, max_delta_deg: float) -> dict:
    """The replacement functions for lerobot.rl.learner. Parameter names must match what lerobot's call sites pass
    (it calls them with keyword arguments): test_bimanual_learner.py checks that against the real module."""
    original_init = learner.initialize_offline_replay_buffer
    original_msg = learner.process_interaction_message
    original_save = learner.save_training_checkpoint
    original_train = learner.add_actor_information_and_train

    def with_delta_actions(cfg, device, storage_device):
        buffer = original_init(cfg=cfg, device=device, storage_device=storage_device)
        if not cfg.resume:  # a resumed run reloads its own saved buffer, which is already in delta space
            convert_offline_actions_to_delta(buffer, max_delta_deg)
        return buffer

    def with_tracking(message, interaction_step_shift, trackio_logger=None):
        decoded = bytes_to_python_object(message)
        if tracker.handle_message(decoded):  # stop message: not an episode, nothing to log
            return {"Interaction step": decoded.get("Interaction step", 0) + interaction_step_shift}
        return original_msg(message=message, interaction_step_shift=interaction_step_shift,
                            trackio_logger=trackio_logger)

    @functools.wraps(original_save)
    def save_and_track(*args, **kwargs):
        result = original_save(*args, **kwargs)
        try:
            ckpt = learner.get_step_checkpoint_dir(
                kwargs["cfg"].output_dir, kwargs["online_steps"], kwargs["optimization_step"])
            tracker.on_checkpoint(ckpt)
        except Exception:
            logging.exception("[LEARNER] best-checkpoint tracking failed (training continues)")
        return result

    @functools.wraps(original_train)
    def capture_shutdown(*args, **kwargs):
        tracker.shutdown_event = kwargs.get("shutdown_event")
        tracker.set_output_dir(kwargs["cfg"].output_dir)
        return original_train(*args, **kwargs)

    return {
        "initialize_offline_replay_buffer": with_delta_actions,
        "process_interaction_message": with_tracking,
        "save_training_checkpoint": save_and_track,
        "add_actor_information_and_train": capture_shutdown,
    }


@parser.wrap()
def main(cfg: BimanualRLConfig):
    tracker = BestTracker(
        None,  # output_dir is only known after lerobot validates the config; set in capture_shutdown
        push_fn=lambda folder: push_folder(folder, max_delta_deg=cfg.max_delta_deg, fps=cfg.env.fps),
    )
    for name, fn in build_patches(lerobot_learner, tracker, cfg.max_delta_deg).items():
        setattr(lerobot_learner, name, fn)
    try:
        lerobot_learner.train_cli.__wrapped__(cfg)
    finally:  # runs after the actor's stop message, Ctrl+C or the last online step
        tracker.finish()


if __name__ == "__main__":
    main()
