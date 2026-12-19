# Calibration files

These files belong to the four arms used in this tutorial. Their ids are `--robot.id=bimanual_follower` and `--teleop.id=bimanual_leader`.

They fit no other arms, so [calibrate yours yourself](../docs/01-setup.md#calibrate). Do it again after you replace or remount a servo.

To install them on another computer, run this in PowerShell from this folder. It overwrites calibration files with the same names.

```powershell
$dest = "$env:USERPROFILE\.cache\huggingface\lerobot\calibration"
New-Item -ItemType Directory -Force $dest | Out-Null
Copy-Item -Recurse -Force .\robots, .\teleoperators $dest
```
