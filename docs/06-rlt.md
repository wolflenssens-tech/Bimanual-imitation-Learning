# 6. RLT (experimental)

Run SmolVLA on the robot with a small RL head on top that learns after every run. Based on the paper
[RL Token](https://arxiv.org/abs/2604.23073). Tested with a fake robot, not yet on the real one.

<img src="images/rlt-loop.svg" alt="SmolVLA plans a move, a small RL head adjusts it by at most 5 degrees, the robot runs it, you press success or fail, and the head learns" width="100%">

SmolVLA stays frozen. The head changes its joint targets by at most `max_edit_deg` (5) degrees, so the robot starts out
exactly as plain SmolVLA. You decide if a run succeeded. When you correct the robot, the head learns to move towards your correction.

It is separate from [HIL-SERL](05-hil-serl.md):

| | HIL-SERL | RLT |
|---|---|---|
| Starts from | A policy that knows nothing | A trained SmolVLA |
| Reward | A classifier looks at the cameras | You press success or fail |
| Learns | While the robot runs | After each run |

## Before you start

You need a SmolVLA model [trained](03-training.md) on your task, and its dataset. Both machines need the install from the
[README](../README.md#install-on-both-machines). The server also needs:

```
pip install "lerobot[smolvla]==0.7.0"
```

Set `model`, `task` and `token.dataset` in [`rlt-server.yaml`](../configs/server/rlt-server.yaml) to yours. Put your ports and camera
numbers in [`SO-101.rlt.yaml`](../configs/robot/SO-101.rlt.yaml). Run every command from the repository root.

## Once: train the RL token (GPU server)

```
python rlt/rlt_train_token.py --config_path=configs/server/rlt-server.yaml
```

The token summarises what SmolVLA sees. At the end the script prints a check on held-out demonstrations. It needs about 5 GB of RAM
for the v5 dataset. Repeat it when you change the SmolVLA model.

## Run and learn

Open the tunnel as for normal [inference](04-inference.md). On the server, instead of `lerobot-policy-server`:

```
python rlt/rlt_server.py --config_path=configs/server/rlt-server.yaml
```

On the laptop:

```
python rlt/rlt_run.py --config_path=configs/robot/SO-101.rlt.yaml
```

| Key | Action |
|---|---|
| Enter | Success, ends the run |
| Delete | Fail, ends the run |
| Tab | Pause or resume. On pause, the leaders move to match the followers |
| Space | Start or stop a correction while paused |
| Esc or Q | Quit. The current run is not used |

Enter means something else here than in [DAgger](04-inference.md), where it pauses. Here it ends the run as a success.

The keys work in every window, so do not type elsewhere during a run. No key within 45 s counts as a fail.

After each run you get 6 seconds to reset the blocks while the server learns. If it needs longer, the arms wait. The arms hold their last
pose between runs. If a run ends in an odd pose, take over and bring the arms back before you press Delete.

| Runs | What happens |
|---|---|
| First 10 | Plain SmolVLA, only collects data |
| Until 3 successes and 1 fail | SmolVLA plus small random changes |
| After that | The head learns after every run |

Add `--mode=base` for plain SmolVLA or `--mode=eval` for the learned head. Neither learns. To see if the head helps, do the same
number of runs with both and compare the success rates.

Everything is saved in `output_dir` after each run. Start the server again with the same folder to continue, or a new folder to start over.

## Differences from the paper

- The head outputs a limited change to SmolVLA's actions. The paper's version outputs all the actions itself.
- The head trains on the whole task. The paper trains only the hardest part, which learns faster but is more work to set up.

## Settings worth tuning

| Setting (server yaml) | Effect |
|---|---|
| `overlap` | Raise it if the arms often wait for the server. Use a new `output_dir` after changing it |
| `noise_deg` | Lower it if the arms shake |
| `beta` | Raise it if the robot gets worse than plain SmolVLA |
| `frame_stride` | 5 or 10 shortens the learning pause, but each run teaches less |

## Tests

No robot needed: `python rlt/test_rlt.py`
