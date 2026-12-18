# Calibration files

These files calibrate the four arms of our bimanual setup. They belong to `--robot.id=bimanual_follower` and `--teleop.id=bimanual_leader`.

The values only fit these physical arms. Calibrate other arms yourself. Recalibrate if a servo has been replaced or remounted.

To install them on another computer, run this in PowerShell from this folder. It overwrites calibration files with the same names.

```powershell
$dest = "$env:USERPROFILE\.cache\huggingface\lerobot\calibration"
New-Item -ItemType Directory -Force $dest | Out-Null
Copy-Item -Recurse -Force .\robots, .\teleoperators $dest
```
