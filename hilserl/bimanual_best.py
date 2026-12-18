"""Track the BEST learner checkpoint and push it to the Hub when the actor stops (q / esc).

Best = the saved checkpoint whose rolling mean of the last `window` episodic rewards (as reported by the actor,
i.e. classifier success) is highest; ties go to the later checkpoint.  Early on this is noisy, and a correction
raises the reward too, so treat "best" as a heuristic, not a measured success rate.
Pure python (no lerobot imports) so it is testable with fakes.
"""
import json
import logging
import os
import shutil
from collections import deque

STOP_KEY = "bimanual_stop"


class BestTracker:
    def __init__(self, output_dir, push_fn, window: int = 20):
        self.best_dir = None
        if output_dir is not None:
            self.set_output_dir(output_dir)
        self.push_fn = push_fn  # push_fn(folder) -> repo id
        self.rewards = deque(maxlen=window)
        self.best_score: float | None = None
        self.stop_requested = False
        self.shutdown_event = None  # set by the learner wrapper
        self._pushed = False

    def set_output_dir(self, output_dir) -> None:
        self.best_dir = os.path.join(str(output_dir), "best_model")

    def score(self) -> float:
        return sum(self.rewards) / len(self.rewards) if self.rewards else 0.0

    def handle_message(self, msg: dict) -> bool:
        """Feed an actor interaction message. Returns True for the stop message (not a normal episode)."""
        if msg.get(STOP_KEY):
            self.stop_requested = True
            logging.info("[LEARNER] actor asked to stop: pushing the best checkpoint and shutting down")
            if self.shutdown_event is not None:
                self.shutdown_event.set()
            return True
        if "Episodic reward" in msg:
            self.rewards.append(float(msg["Episodic reward"]))
        return False

    def on_checkpoint(self, checkpoint_dir) -> bool:
        """Call after a checkpoint is saved; keeps a copy as best_model/ when it scores best. True if kept."""
        src = os.path.join(str(checkpoint_dir), "pretrained_model")
        if not os.path.isdir(src):
            logging.warning(f"[LEARNER] no pretrained_model in {checkpoint_dir}; best-model tracking skipped")
            return False
        if self.best_dir is None:
            return False
        score = self.score()
        if self.best_score is not None and score < self.best_score:
            return False
        if os.path.isdir(self.best_dir):
            shutil.rmtree(self.best_dir)
        shutil.copytree(src, self.best_dir)
        self.best_score, self._pushed = score, False
        with open(os.path.join(self.best_dir, "best_info.json"), "w") as f:
            json.dump({"score": score, "episodes_in_window": len(self.rewards), "checkpoint": str(checkpoint_dir)}, f)
        logging.info(f"[LEARNER] new best checkpoint (mean reward {score:.3f} over {len(self.rewards)} episodes)")
        return True

    def finish(self) -> str | None:
        """Push best_model/ once. Never raises: on failure it tells where the files are."""
        if self._pushed:
            return None
        if self.best_score is None:
            logging.warning("[LEARNER] no checkpoint was saved yet (save_freq not reached): nothing to push")
            return None
        try:
            repo = self.push_fn(self.best_dir)
            self._pushed = True
            logging.info(f"[LEARNER] pushed best checkpoint to {repo}")
            return repo
        except Exception:
            logging.exception(f"[LEARNER] push failed; the best checkpoint is still in {self.best_dir}")
            return None
