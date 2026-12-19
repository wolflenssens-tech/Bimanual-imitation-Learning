# 7. HIL-SERL (experimental)

HIL-SERL is reinforcement learning on the real robot. The policy starts from zero and learns by trying. A reward classifier looks at the cameras and decides if a try worked. You can take over with the leader arms when it goes wrong.

LeRobot supports this for one arm. The code in `hilserl/` makes it work for two. It passes its tests with fake hardware, but no training run on the robot has been finished yet.

Two programs run at the same time:

| Program | Runs on | Does |
|---|---|---|
| Actor | Laptop | Drives the robot, asks the reward classifier if the blocks are stacked, handles your corrections |
| Learner | GPU server | Trains the policy with SAC and sends new weights to the actor |

The policy outputs joint changes. An output of 1.0 means `max_delta_deg` degrees from the current position. Both programs read
[`SO-101.hilserl.yaml`](../configs/robot/SO-101.hilserl.yaml).

Both machines also need `pip install "lerobot[hilserl]==0.7.0"`. Run every command from the repository root.

## 1. Reward classifier

The classifier looks at the three cameras and says if the task is done. The dataset used here is not public, so record your own.

### Record

Record about 40 episodes on the laptop. Only the end of an episode decides if it is a success. Change the ports and camera numbers to yours, and `<hf-user>` to your Hugging Face name.

```powershell
$env:SVT_LOG="1"   # keeps video encoder messages out of the terminal
python hilserl/classifier/record_classifier.py `
  --robot.type=bi_so_follower --robot.id=bimanual_follower `
  --robot.left_arm_config.port=COM9 --robot.right_arm_config.port=COM7 `
  --robot.cameras="{ top: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30, fourcc: MJPG} }" `
  --robot.left_arm_config.cameras="{ wrist: {type: opencv, index_or_path: 1, width: 480, height: 640, fps: 30, rotation: 90, fourcc: MJPG} }" `
  --robot.right_arm_config.cameras="{ wrist: {type: opencv, index_or_path: 3, width: 480, height: 640, fps: 30, rotation: 90, fourcc: MJPG} }" `
  --teleop.type=bi_so_leader --teleop.id=bimanual_leader `
  --teleop.left_arm_config.port=COM6 --teleop.right_arm_config.port=COM8 `
  --repo_id=<hf-user>/bimanual_classifier_v2 --num_episodes=40 --push_to_hub=true
```

| Key | Action |
|---|---|
| Right arrow | Success. Records 2 more seconds labelled 1, saves and goes to the next episode |
| Up arrow | Failed. Saves the episode with every frame labelled 0 and goes to the next episode |

- You have 8 seconds to reset the blocks between episodes. An episode without a key press is saved as failed after 60 seconds.
- The keys also work when another window is active, so do not use the arrows elsewhere while recording.
- Include failed episodes, and finished stacks with the arms in different positions. The first classifier was trained without those stacks, so it learned to recognise arms that were back home.
- The dataset is pushed as private. The images are already 128x128, so you do not need to resize them.

To reuse an older dataset instead, relabel and resize it with the other scripts in `hilserl/classifier/`.

### Train

Put the new dataset name and an output model name in
[`reward_classifier_train_config.json`](../configs/training/reward_classifier_train_config.json). Then train on the server:

```
lerobot-train --config_path=configs/training/reward_classifier_train_config.json
```

### Test

Test it live. You move the leaders and the terminal shows the success probability:

```
python hilserl/live_classifier_test.py --config_path=configs/robot/SO-101.classifier-test.yaml --model=<hf-user>/<classifier> --stats_repo=<hf-user>/bimanual_classifier_v2
```

`stats_repo` must be the dataset that the classifier was trained on.

## 2. Train

The policy learns while the robot runs. Expect the first few runs to fail.

Set these names in [`SO-101.hilserl.yaml`](../configs/robot/SO-101.hilserl.yaml) first:

| Setting | Value |
|---|---|
| `pretrained_path` under `reward_classifier` | Your classifier |
| `classifier_stats_repo` | The dataset it was trained on |
| `dataset` | Your demonstrations. List failed episodes in `exclude_episodes`. Remove `revision`, which is a tag in the original dataset |

Open a tunnel and start the learner on the server:

```
ssh -L 50051:127.0.0.1:50051 <user>@<gpu-server>
python hilserl/bimanual_learner.py --config_path=configs/robot/SO-101.hilserl.yaml --policy.device=cuda --policy.offline_buffer_capacity=110000
```

`offline_buffer_capacity` must be larger than the number of frames in your dataset. The demos stay in memory and take about 0.6 MB per frame.

Loading the learner takes about 9 minutes with the original dataset. Then start the actor on the laptop:

```
python hilserl/bimanual_actor.py --config_path=configs/robot/SO-101.hilserl.yaml --policy.device=cpu
```

| Key | Action |
|---|---|
| Tab | Pause or resume the policy. On pause, the leaders move to match the followers |
| Space | Start or stop a correction |
| Esc or Q | Stop and push the best checkpoint to a new private Hugging Face repository |

After each episode you get 8 seconds to put the blocks back. The terminal counts down.

To practise the takeover without a policy, use `hilserl/takeover_test.py`.

## 3. Run the result

You no longer need the learner. Use this script, because `lerobot-rollout` cannot run a policy that outputs joint changes.

```
python hilserl/bimanual_run_policy.py --config_path=configs/robot/SO-101.hilserl.yaml --model=<hf-user>/<model> --policy.device=cpu
```

## Tests

No robot needed. Run each `hilserl/test_bimanual_*.py` file with `python`.

Next: [RLT](08-rlt.md)
