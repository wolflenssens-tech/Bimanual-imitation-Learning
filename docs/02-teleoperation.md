# 2. Teleoperation

Teleoperation means that you move the leader arms and the followers copy them live. You record all your training data this way.

Keep a hand near the power switch the first time. Put each leader in about the same pose as its follower, then run:

```
lerobot-teleoperate --robot.type=bi_so_follower --robot.id=bimanual_follower --robot.left_arm_config.port=COM9 --robot.right_arm_config.port=COM7 --teleop.type=bi_so_leader --teleop.id=bimanual_leader --teleop.left_arm_config.port=COM6 --teleop.right_arm_config.port=COM8 --fps=30
```

Use your own COM ports. They are in the table of the [setup guide](01-setup.md#find-the-ports-and-cameras).

## Check before you record

- The left leader moves the left follower and the right leader moves the right one.
- The followers reach the same pose as the leaders. If a joint is off, calibrate that arm again.
- Both grippers open and close fully.

Then practise the task until you can do it smoothly. The policy copies your hesitations too.

## Problems

| Symptom | Check |
|---|---|
| A port is not found | Run `lerobot-find-port` again. Ports can change when you use another USB socket |
| Teleoperation blocks with cameras on | Three cameras need a lot of USB bandwidth. Unplug them to see if they are the cause |
| A follower stops at the wrong angle | Calibrate that arm again |

Next: [Recording](03-recording.md)
