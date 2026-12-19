# 3. Recording

You do the task with the leader arms while LeRobot saves the camera images, the joint positions and your movements. One recording of the task is an episode.

## Record

Record with `record_with_timer.py`. It takes the same arguments as `lerobot-record` and adds a start banner, beeps and a timer. In PowerShell:

```powershell
python data_tools/record_with_timer.py `
  --robot.type=bi_so_follower --robot.id=bimanual_follower `
  --robot.left_arm_config.port=COM9 --robot.right_arm_config.port=COM7 `
  --robot.cameras="{ top: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30, fourcc: MJPG} }" `
  --robot.left_arm_config.cameras="{ wrist: {type: opencv, index_or_path: 1, width: 480, height: 640, fps: 30, rotation: 90, fourcc: MJPG} }" `
  --robot.right_arm_config.cameras="{ wrist: {type: opencv, index_or_path: 3, width: 480, height: 640, fps: 30, rotation: 90, fourcc: MJPG} }" `
  --teleop.type=bi_so_leader --teleop.id=bimanual_leader `
  --teleop.left_arm_config.port=COM6 --teleop.right_arm_config.port=COM8 `
  --dataset.repo_id=<hf-user>/<dataset> `
  --dataset.single_task="Place a block in front, then stack another block on top of it" `
  --dataset.num_episodes=10 --dataset.episode_time_s=45 --dataset.reset_time_s=8 --dataset.fps=30 `
  --dataset.streaming_encoding=true --dataset.encoder_threads=2 `
  --dataset.private=true --dataset.push_to_hub=true --display_data=true
```

Log in once with `hf auth login` before you push. To add episodes to an existing dataset, add `--resume=true`.

## What worked best

Plan at least 120 episodes for a task with two arms. Record more than that and filter hard afterwards.

Record in batches of 10 with the blocks on the same spot. Mark the spot with tape and move it a little for the next batch. If you spread the data too thin, the robot misses the block. The blocks should also contrast strongly with the table.

After the first test on the robot, record more of the positions and moments where the policy gets stuck.

<img src="images/follower-workspace.jpeg" alt="Follower arms above a board with a grid, with two blocks and a tape mark" width="70%">

## Filter

These two scripts list suspicious episodes. They only read the dataset. Watch the episodes yourself before you delete anything.

```
python data_tools/check_dataset.py <dataset folder>
python data_tools/analyze_cameras.py <dataset folder>
```

| Script | What it does |
|---|---|
| `check_dataset.py` | Finds odd length, idle time, long pauses, jerky motion, gripper chatter |
| `analyze_cameras.py` | Finds swapped wrist cameras and a top camera that lags behind |
| `trim_episode_tails.py` | Makes a copy with the idle time cut from the end of chosen episodes |
| `replay_episode.py` | Plays an episode back on the real arms |

Local datasets are in `~/.cache/huggingface/lerobot/<hf-user>/<dataset>`. Remove bad episodes into a new dataset:

```
lerobot-edit-dataset --repo_id=<hf-user>/<dataset> --new_repo_id=<hf-user>/<dataset>_clean --operation.type=delete_episodes --operation.episode_indices="[3, 17]"
```

Next: [Training](04-training.md)
