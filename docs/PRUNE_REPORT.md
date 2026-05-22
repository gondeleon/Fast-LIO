# Prune Report

## Kept

### ROS 2 packages

- `ros2_ws/src/spark-fast-lio/spark_fast_lio`
  - Required by the current launch command.
  - Contains `mapping_ouster_harbour.launch.yaml` and `ouster_harbour.yaml`.
  - Publishes `/odometry`, `/path`, `/cloud_registered`, and debug clouds.

- `ros2_ws/src/tf_static_publisher`
  - Not required by the three-terminal Fast-LIO-only command sequence.
  - Kept because it may be useful when adding sonar/radar/body-frame static transforms later.

### Offline scripts

- `export_fastlio_path_to_csv.py`
- `export_fastlio_cloud_registered_to_npz.py`
- `debug_fastlio_raw_vs_cloud_registered.py`
- `manual_align_fastlio_first_cloud.py`
- `plot_radar_lidar_gps_fastlio_anchor_compare.py`
- `render_fastlio_cloud_registered_bev_osm_video.py`
- `render_fastlio_lidar_bev_osm_video.py`

## Removed

- `.git/`
- `.claude/`
- `build/`, `install/`, `log/`
- `plot_tools/results/`
- old notebooks
- old command scratch files with machine-specific paths
- `apl_msgs`, because the current Fast-LIO replay does not use `apl_msgs/msg/RawData.msg`
- `otter_navigation`, because the current Fast-LIO replay does not require NMEA conversion
- `plot_tools`, because it is separate from the Fast-LIO harbour replay/export/BEV workflow
- Docker files, because the current command sequence uses local ROS 2 Humble in WSL/Linux

## Important mismatch found

The uploaded repo's old `CLAUDE.md` describes packages like `sonar_map`, `sonar3d_reconstruction`, `pcl_merger`, `marine_acoustic_msgs`, and `cfar`. These packages are not present in the extracted source tree. The clean repo therefore does not keep that old guide because it no longer describes the actual working repository state.

## Current Fast-LIO harbour config

`mapping_ouster_harbour.launch.yaml` launches `spark_fast_lio` and remaps:

```text
lidar -> /ouster/points
imu   -> /ouster/imu
```

`ouster_harbour.yaml` uses:

```text
map_frame: odom
imu_frame: os_imu
lidar_frame: os_lidar
visualization_frame: imu
time_sync_en: false
```

So `/odometry` and `/path` are in the local `odom` frame with the pose represented in the IMU visualization frame.

## Added workflow context after pruning

The clean repo should support four working terminals:

- **T1**: launch Fast-LIO with `mapping_ouster_harbour.launch.yaml`.
- **T2**: replay the original MCAP with `/clock`.
- **T3**: launch Foxglove bridge and inspect online 3D map/path.
- **T4**: export Fast-LIO `/path` from the generated Fast-LIO output bag into offline CSV files.

The offline target is not only to keep Fast-LIO running, but also to create reproducible BEV/OSM products:

1. LiDAR/Fast-LIO accumulated map in BEV over OSM using GPS-based ENU anchoring.
2. Radar accumulated map in BEV over the same OSM basemap, using the Fast-LIO trajectory as the global platform trajectory.

Radar processing code is intentionally not added yet because the radar polar-to-Cartesian conversion, cleaning, timestamp convention, and radar-to-platform extrinsic still need to be brought into this clean repository.
