# 5. HIL-SERL (experimental)

HIL-SERL is online reinforcement learning with a human who can step in. LeRobot's version supports one arm. The code in `hilserl/` adapts it to two.

It passes its tests with fake hardware. We have not finished a training run on the robot yet.

| Process | Runs on | Does |
|---|---|---|
| Actor | Laptop | Drives the robot, asks the reward classifier if the blocks are stacked, handles your corrections |
| Learner | GPU server | Trains the policy with SAC and sends new weights to the actor |

The policy outputs joint changes. An output of 1.0 means `max_delta_deg` degrees from the current position. Both processes read
[`SO-101.hilserl.yaml`](../configs/robot/SO-101.hilserl.yaml).

Both machines also need `pip install "lerobot[hilserl]==0.7.0"`. Run every command from the repository root.

## 1. Reward classifier

The classifier looks at the three cameras and says if the task is done. You need your own labelled dataset, because our training set is not public.

1. Label your dataset with `next.reward`: 1.0 for the last part of every successful episode, 0.0 for the rest. The scripts in
   `hilserl/classifier/` do this for our data. The dataset names are at the top of each file.
2. Add failed episodes. Also add finished stacks with the arms in different positions. Our first classifier had none, so it learned
   to recognise arms that were back home.
3. Resize to 128x128. The classifier accepts no other size: `python hilserl/classifier/resize_dataset_128.py --src <dataset> --dst <dataset>_128`
4. Set the dataset and model names in the config. Then train on the server:

```
lerobot-train --config_path=configs/training/reward_classifier_train_config.json
```

Test it live. You move the leaders and the terminal shows the success probability:

```
python hilserl/live_classifier_test.py --config_path=configs/robot/SO-101.classifier-test.yaml
```

## 2. Train

Open a tunnel and start the learner on the server:

```
ssh -L 50051:127.0.0.1:50051 <user>@<gpu-server>
python hilserl/bimanual_learner.py --config_path=configs/robot/SO-101.hilserl.yaml --policy.device=cuda --policy.offline_buffer_capacity=110000
```

`offline_buffer_capacity` must be larger than the number of frames in your dataset. The demos stay in memory and take about 0.6 MB per frame.

Start the actor on the laptop:

```
python hilserl/bimanual_actor.py --config_path=configs/robot/SO-101.hilserl.yaml --policy.device=cpu
```

| Key | Action |
|---|---|
| Tab | Pause or resume the policy. On pause, the leaders move to match the followers |
| Space | Start or stop a correction |
| Esc or Q | Stop and push the best checkpoint to a new private Hugging Face repository |

To practise the takeover without a policy, use `hilserl/takeover_test.py`.

## 3. Run the result

You no longer need the learner. Use this script, because `lerobot-rollout` cannot run a policy that outputs joint changes.

```
python hilserl/bimanual_run_policy.py --config_path=configs/robot/SO-101.hilserl.yaml --model=<hf-user>/<model> --policy.device=cpu
```

## Tests

No robot needed. Run each `hilserl/test_bimanual_*.py` file with `python`.
