# 1. Setup

You move two leader arms by hand and two follower arms copy them. This guide gets all four arms and the cameras working.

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

## Install

You need Python 3.12 or newer on the laptop and on the GPU server. Run this on both:

```
git clone https://github.com/wolflenssens-tech/Bimanual-imitation-Learning.git
cd Bimanual-imitation-Learning
pip install "lerobot[core-scripts,feetech,training,remote]==0.7.0"
```

## Find the ports and cameras

Your ports and camera numbers will differ from the ones shown here. They can also change when you use another USB socket.

| Device | Mine | Config key |
|---|---|---|
| Left follower | COM9 | `robot.left_arm_config.port` |
| Right follower | COM7 | `robot.right_arm_config.port` |
| Left leader | COM6 | `teleop.left_arm_config.port` |
| Right leader | COM8 | `teleop.right_arm_config.port` |
| Left wrist camera | 1, 480x640, rotated 90 degrees | `robot.left_arm_config.cameras.wrist` |
| Top camera | 2, 640x480 | `robot.cameras.top` |
| Right wrist camera | 3, 480x640, rotated 90 degrees | `robot.right_arm_config.cameras.wrist` |

These commands show yours:

```
lerobot-find-port
lerobot-find-cameras
```

Cover each lens in turn to check which camera is which. Swapped wrist cameras are easy to miss and they ruin a dataset.

Three cameras need a lot of USB bandwidth. If teleoperation blocks, unplug them to see if they are the cause.

## Calibrate

Calibration tells LeRobot the range of every joint. Do it once per arm. Do it again after you replace or remount a servo.

```
lerobot-calibrate --robot.type=bi_so_follower --robot.id=bimanual_follower --robot.left_arm_config.port=COM9 --robot.right_arm_config.port=COM7
lerobot-calibrate --teleop.type=bi_so_leader --teleop.id=bimanual_leader --teleop.left_arm_config.port=COM6 --teleop.right_arm_config.port=COM8
```

The files in [`calibration/`](../calibration/README.md) belong to the arms used in this tutorial. Do not use them on yours.

Next: [Teleoperation](02-teleoperation.md)
