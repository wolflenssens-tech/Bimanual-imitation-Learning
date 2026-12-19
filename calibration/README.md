# Calibration files

These are the calibration files of my four arms. They belong to `--robot.id=bimanual_follower` and `--teleop.id=bimanual_leader`.

They only fit these arms, so [calibrate yours yourself](../docs/01-setup.md#calibrate). Do it again after you replace or remount a servo.

To install them on another computer, run this in PowerShell from this folder. It overwrites calibration files with the same names.

```powershell
$dest = "$env:USERPROFILE\.cache\huggingface\lerobot\calibration"
New-Item -ItemType Directory -Force $dest | Out-Null
Copy-Item -Recurse -Force .\robots, .\teleoperators $dest
```
