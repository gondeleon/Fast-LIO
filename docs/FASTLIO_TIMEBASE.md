# Fast-LIO timebase policy

The harbour workflow contains two time axes in the exported Fast-LIO trajectory:

- `t_s`: time attached to the exported Fast-LIO `/path` messages.
- frame filename time: original LiDAR frame timestamp, e.g. `1763633750706230856.bin` -> `1763633750.706230856 s`.

For the current dataset, Radar and GPS timestamps follow the frame filename epoch, while `t_s` is shifted by a constant offset.

Observed diagnostic result:

```text
FastLIO t_s - frame timestamp ≈ 14903962.471085 s
std ≈ 8.4e-8 s
```

Therefore, all offline multi-sensor synchronization should use:

```text
t_common_s = timestamp extracted from LiDAR/Radar filename, converted to seconds
```

and not the Fast-LIO `t_s` column directly.

## Diagnostic command

```bash
source ~/FastLIO/.venv_bev/bin/activate

python ~/FastLIO_harbour_clean/scripts/diagnostics/check_fastlio_timebase.py \
  --trajectory-csv /mnt/c/Users/gdele/Gonzalo/SLGreen/Campain_Harbour/November_2025/output_final/fastlio_export/trajectory_sensor_pose.csv
```

## Interpolation module

Use:

```python
from scripts.common.fastlio_trajectory import FastLioTrajectory

traj = FastLioTrajectory.from_csv("trajectory_sensor_pose.csv", time_source="frame")
pose = traj.interpolate(1763633750.812)
T_map_body = traj.pose_matrices(1763633750.812)
```

The resulting pose is in the Fast-LIO local map frame. A later alignment stage maps this local frame into ENU/OSM.
