# 1. Hardware

You move two leader arms by hand. Two follower arms copy them.

![Leader arms clamped to the desk](images/leader-arms.jpeg)

## Parts

| Part | Amount |
|---|---|
| SO-101 leader arm | 2 |
| SO-101 follower arm | 2 |
| Arm power supply | 4 |
| USB cable (arm to laptop) | 4 |
| Desk clamp | 8 |
| Camera: one above the table, one on each follower wrist | 3 |
| Laptop | 1 |

A board with a grid under the workspace helps you put objects back in the same spot.

## Ports and cameras

These are our values. Yours will differ. They can also change when you use another USB socket.

| Device | Ours | Config key |
|---|---|---|
| Left follower | COM9 | `robot.left_arm_config.port` |
| Right follower | COM7 | `robot.right_arm_config.port` |
| Left leader | COM6 | `teleop.left_arm_config.port` |
| Right leader | COM8 | `teleop.right_arm_config.port` |
| Left wrist camera | 1, 480x640, rotated 90 degrees | `robot.left_arm_config.cameras.wrist` |
| Top camera | 2, 640x480 | `robot.cameras.top` |
| Right wrist camera | 3, 480x640, rotated 90 degrees | `robot.right_arm_config.cameras.wrist` |

Find yours with these commands:

```
lerobot-find-port
lerobot-find-cameras
```

Cover each lens in turn to check which camera is which. Swapped wrist cameras are easy to miss and they ruin a dataset.

Three cameras need a lot of USB bandwidth. If teleoperation blocks, unplug them to see if they are the cause.

## Calibrate

Calibrate every arm once. Do it again after you replace or remount a servo.

```
lerobot-calibrate --robot.type=bi_so_follower --robot.id=bimanual_follower --robot.left_arm_config.port=COM9 --robot.right_arm_config.port=COM7
lerobot-calibrate --teleop.type=bi_so_leader --teleop.id=bimanual_leader --teleop.left_arm_config.port=COM6 --teleop.right_arm_config.port=COM8
```

The files in [`calibration/`](../calibration/README.md) belong to our physical arms. Do not use them on yours.

## Check

Run this and move the leaders. The followers should copy them.

```
lerobot-teleoperate --robot.type=bi_so_follower --robot.id=bimanual_follower --robot.left_arm_config.port=COM9 --robot.right_arm_config.port=COM7 --teleop.type=bi_so_leader --teleop.id=bimanual_leader --teleop.left_arm_config.port=COM6 --teleop.right_arm_config.port=COM8 --fps=30
```

Next: [Recording](02-recording.md)
