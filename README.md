# Fast-LIO Harbour Workspace

Clean ROS 2 Humble workspace for replaying the Ouster LiDAR + IMU MCAP with the modified Spark/Fast-LIO package, exporting the trajectory/clouds, and rendering BEV/OSM visualizations.

This repo intentionally keeps only the pieces needed for the current harbour workflow:

- `spark_fast_lio`: modified Fast-LIO package used to process `/ouster/points` and `/ouster/imu`.
- `tf_static_publisher`: optional static transform publisher for sensor/body frames.
- `scripts/`: offline export, debugging, alignment, and BEV visualization tools.

Generated folders, bags, datasets, maps, videos, notebooks, previous sonar demos, and old build products are not part of this clean repo.


## Offline export and BEV/OSM objective

The online Foxglove workflow confirms that Fast-LIO is correctly creating the 3D accumulated map and trajectory from the Ouster LiDAR + IMU. The offline goal of this clean repo is now broader:

1. **LiDAR BEV over OSM**: export Fast-LIO outputs, project the accumulated LiDAR map to BEV, align it to a timestamped GPS CSV, convert the result to ENU, and overlay the point cloud over an OSM basemap.
2. **Radar BEV over OSM using Fast-LIO trajectory**: use the Fast-LIO trajectory as the global platform trajectory, synchronize radar timestamps to it, convert radar measurements to Cartesian BEV, apply the radar-to-platform transform, accumulate radar frames globally, and overlay the radar map over the same OSM basemap.

A detailed workflow note is available in:

```text
repo: docs/FASTLIO_BEV_RADAR_WORKFLOW.md
```

## Expected runtime

Tested workflow assumes:

- Ubuntu 22.04 / WSL2 or native Linux
- ROS 2 Humble
- MCAP storage plugin installed
- Ouster PointCloud2 topic: `/ouster/points`
- Ouster IMU topic: `/ouster/imu`

## Build

```bash
cd ~/FastLIO/ros2_ws

source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install --packages-select spark_fast_lio tf_static_publisher
source install/setup.bash
```

## Run Fast-LIO

Terminal 1:

```bash
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
hash -r

cd ~/FastLIO/ros2_ws
source /opt/ros/humble/setup.bash
source install/setup.bash

ros2 launch spark_fast_lio mapping_ouster_harbour.launch.yaml start_rviz:=false
```

Terminal 2:

```bash
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
hash -r

source /opt/ros/humble/setup.bash

MCAP="/mnt/c/Users/gdele/Gonzalo/SLGreen/Campain_Harbour/November_2025/data/data.mcap"
ros2 bag info -s mcap "$MCAP"
ros2 bag play -s mcap "$MCAP" --clock --rate 0.5
# or
ros2 bag play -s mcap "$MCAP" --clock --start-paused
```

Terminal 3:

```bash
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
hash -r

source /opt/ros/humble/setup.bash
source ~/FastLIO/ros2_ws/install/setup.bash

ros2 topic list
ros2 launch foxglove_bridge foxglove_bridge_launch.xml
```

## Main Fast-LIO topics

The `mapping_ouster_harbour.launch.yaml` remaps:

```text
lidar -> /ouster/points
imu   -> /ouster/imu
```

The package publishes, among others:

```text
/odometry
/path
/cloud_registered
/map_visualization
/usv_marker
/debug/cloud_raw
/debug/cloud_subsampled
/debug/cloud_voxel
```

The harbour config uses:

```text
map_frame: odom
imu_frame: os_imu
lidar_frame: os_lidar
visualization_frame: imu
```

So the primary pose is effectively `odom -> os_imu`, and `/cloud_registered` is published in `odom`.

## Terminal 4: export Fast-LIO path to CSV

This step takes the Fast-LIO bag output and creates offline CSV files that can be reused by the BEV/OSM visualization scripts.

```bash
source /opt/ros/humble/setup.bash

FASTLIO_BAG="/mnt/c/Users/gdele/Gonzalo/SLGreen/Campain_Harbour/November_2025/fastlio_outputs"

LIDAR_DIR="/mnt/c/Users/gdele/Gonzalo/SLGreen/Campain_Harbour/November_2025/data/data/points"

OUT_CSV="/mnt/c/Users/gdele/Gonzalo/SLGreen/Campain_Harbour/November_2025/output_final/fastlio_export"

python3 ~/FastLIO/scripts/export_fastlio_path_to_csv.py \
  --bag "$FASTLIO_BAG" \
  --storage-id mcap \
  --path-topic /path \
  --output-dir "$OUT_CSV" \
  --lidar-dir "$LIDAR_DIR" \
  --frame-suffix .bin \
  --n 1 \
  --min-range-m 2 \
  --max-range-m 150 \
  --min-z-m -2 \
  --max-z-m 3 \
  --voxel-size-m 0.4
```

Expected outputs:

```text
trajectory_sensor_pose.csv
pair_transforms.csv
fastlio_path_raw_local.csv
config_effective.json
```

## Export `/cloud_registered` to NPZ

```bash
source /opt/ros/humble/setup.bash

python3 ~/FastLIO/scripts/export_fastlio_cloud_registered_to_npz.py \
  --bag /path/to/fastlio_outputs \
  --storage-id mcap \
  --cloud-topic /cloud_registered \
  --output-dir /path/to/cloud_export \
  --min-range-m 2 \
  --max-range-m 150 \
  --min-z-m -3 \
  --max-z-m 5 \
  --max-points-per-msg 30000
```

## Notes on conventions

For the harbour dataset, keep separate the following layers of transforms:

1. Raw Ouster LiDAR frame convention.
2. Fast-LIO internal IMU/body frame convention.
3. Local Fast-LIO odom frame.
4. ENU / OSM basemap frame.
5. Radar frame, when radar is added later.

The target offline map frame is ENU:

```text
x = East
y = North
yaw positive = counter-clockwise from East
```

Do not mix point-frame correction with trajectory/global alignment. The trajectory can be correct while the accumulated raw point cloud is inverted or rotated if the raw LiDAR-to-body correction is wrong.

For the future radar overlay, remember that radar timestamps must be synchronized/interpolated against the Fast-LIO trajectory, and radar/LiDAR must be transformed into the same global ENU frame before visual comparison.

## What was pruned

The original uploaded folder contained generated ROS build/install/log folders, a `.git` history, old sonar demo artifacts, plot results, notebooks, and packages unrelated to the current Fast-LIO harbour workflow. Those were intentionally removed from this clean candidate repo.


Timestamp warning: in the harbour dataset, Ouster LiDAR/IMU `header.stamp` can be in a different epoch than radar/GPS. Keep the live Fast-LIO pipeline unchanged and handle this through an explicit offline timestamp-normalization layer. See `docs/FASTLIO_BEV_RADAR_WORKFLOW.md`.
