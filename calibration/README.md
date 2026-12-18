# Calibration files

LeRobot calibration of the four arms of the bimanual setup, for `--robot.id=bimanual_follower` and `--teleop.id=bimanual_leader`.

These values belong to these physical arms. Do not use them on other arms; calibrate those yourself. Recalibrate if a servo has been replaced or remounted.

To install them on another computer, run this in PowerShell from this folder. It overwrites calibration files with the same names.

```powershell
$dest = "$env:USERPROFILE\.cache\huggingface\lerobot\calibration"
New-Item -ItemType Directory -Force $dest | Out-Null
Copy-Item -Recurse -Force .\robots, .\teleoperators $dest
```
