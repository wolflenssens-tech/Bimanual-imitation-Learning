# 6. DAgger

A policy often fails when it ends up in a situation that is not in your demonstrations. With DAgger you record those situations. The policy drives and you take over with the leader arms when it is about to fail. Your correction is saved as training data.

You need a policy that already roughly does the task. If yours does not, record more demonstrations first.

## Run it

Start the server as in [Inference](05-inference.md#1-start-the-server). On the laptop you use another config file. Set `dataset.repo_id` in it to your own account first.

```
lerobot-rollout --config_path=configs/robot/SO-101.dagger.yaml
```

| Key | Action |
|---|---|
| Tab | Pause or resume the policy. On pause, the leaders move to match the followers |
| Space | Start or stop a correction |
| U | Upload the corrections to Hugging Face |
| Esc | End the session |

For one correction, press Tab, then Space. Move the arms. Press Space and Tab again to hand back control.

## Add the corrections to your dataset

If you take over near the end, finish the task and return the arms to their start position. Keep only successful corrections.

Remove the `intervention` column before you merge the corrections into your dataset:

```
lerobot-edit-dataset --repo_id=<hf-user>/<rollout dataset> --new_repo_id=<hf-user>/<new name> --operation.type=remove_feature --operation.feature_names="['intervention']"
```

Then [train](04-training.md) again. Repeat this for a few rounds.

Next: [HIL-SERL](07-hil-serl.md)
