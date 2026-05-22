# Fast-LIO Harbour BEV + Radar Accumulation Workflow

This document records the current intended workflow for the cleaned repository.

The starting point is a working Fast-LIO setup where the Ouster LiDAR and IMU are replayed from an MCAP bag, Fast-LIO builds a 3D accumulated map, and Foxglove visualizes both the map and trajectory online.

The next objective is to reuse those Fast-LIO results offline for two BEV/OSM products:

1. **LiDAR BEV accumulated map over OSM**
   - Use Fast-LIO trajectory and/or `/cloud_registered` outputs.
   - Project the accumulated 3D point cloud to 2D BEV.
   - Place the BEV point cloud over an OSM basemap.
   - Align the first point cloud against the map using a manual/parametric SE(2) alignment.
   - Use the GPS CSV file with `timestamp`, `lat`, `lon` as the geographic reference.
   - Keep everything in a consistent ENU frame.

2. **Radar BEV accumulated map over OSM using Fast-LIO trajectory**
   - Use the Fast-LIO trajectory as the global platform/body trajectory.
   - Replace the LiDAR point clouds with radar measurements.
   - Convert radar measurements to a Cartesian/BEV representation.
   - Apply the radar-to-platform extrinsic transform.
   - Accumulate radar frames in the same global ENU frame as LiDAR/Fast-LIO.
   - Overlay the accumulated radar map over the same OSM basemap.
   - Later compare LiDAR-BEV accumulation, radar-BEV accumulation, Fast-LIO trajectory, and GPS.

## Existing online Fast-LIO/Foxglove workflow

### Terminal 1: launch Fast-LIO

```bash
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
hash -r

cd ~/FastLIO/ros2_ws

source /opt/ros/humble/setup.bash
source install/setup.bash

ros2 launch spark_fast_lio mapping_ouster_harbour.launch.yaml start_rviz:=false
```

### Terminal 2: replay the MCAP bag

```bash
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
hash -r

source /opt/ros/humble/setup.bash

MCAP="/mnt/c/Users/gdele/Gonzalo/SLGreen/Campain_Harbour/November_2025/data/data.mcap"

ros2 bag info -s mcap "$MCAP"

ros2 bag play -s mcap "$MCAP" --clock --rate 0.5

# Alternative for controlled stepping/debugging:
ros2 bag play -s mcap "$MCAP" --clock --start-paused
```

### Terminal 3: inspect topics and launch Foxglove bridge

```bash
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
hash -r

source /opt/ros/humble/setup.bash
source ~/FastLIO/ros2_ws/install/setup.bash

ros2 topic list

ros2 launch foxglove_bridge foxglove_bridge_launch.xml
```

Expected result in Foxglove:

- Fast-LIO accumulated 3D map is visible.
- Fast-LIO trajectory/path is visible.
- This online visualization is the reference that confirms Fast-LIO itself is working.

## Terminal 4: export Fast-LIO results for offline BEV/OSM processing

This step converts Fast-LIO output into CSV files compatible with the offline BEV/OSM visualization scripts.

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

Expected outputs include:

```text
trajectory_sensor_pose.csv
pair_transforms.csv
fastlio_path_raw_local.csv
config_effective.json
```

The exported Fast-LIO trajectory is the bridge between the online ROS/Foxglove result and the offline map reconstruction/visualization pipeline.


## Timestamp policy: LiDAR/IMU header time vs radar/GPS time

A known issue in the current harbour dataset is that the Ouster LiDAR/IMU message `header.stamp` can live in a different epoch than radar and GPS. For example, in Foxglove one can observe:

```text
/ouster/points bag/message time  ~ 1763633750.807 s
/ouster/points header.stamp     ~ 1651170149.954 s
/ouster/imu header.stamp        ~ 1651170150.017 s
/radar_data/b_scan_image stamp  ~ 1763633750.812 s
GPS CSV timestamps              ~ 1763633750.xxx s
```

This means:

- Fast-LIO may still work correctly because LiDAR and IMU are internally consistent with each other.
- Radar and GPS are already in the epoch used by the MCAP/bag time.
- Directly matching Fast-LIO `/path` stamps to radar/GPS stamps may fail if the exported path uses LiDAR/IMU header time.
- The raw ROS messages should not be rewritten before confirming the Fast-LIO baseline, because the online Fast-LIO/Foxglove result is already the reference working result.

Recommended policy:

1. Keep the raw MCAP and raw Fast-LIO launch unchanged.
2. Do not modify Ouster message header stamps inside the live Fast-LIO pipeline unless strictly necessary.
3. Introduce an explicit offline timestamp normalization layer during export/post-processing.
4. Store all relevant time columns when exporting:

```text
t_header_s       # original message header stamp
t_bag_s          # rosbag/MCAP receive or playback time
t_common_s       # chosen common timeline for GPS/radar/Fast-LIO fusion
time_offset_s    # constant offset if header time must be shifted to common time
```

For radar/GPS accumulation, the common timeline should normally be the radar/GPS/MCAP epoch, i.e. approximately `1763633750.xxx` for this dataset.

The practical synchronization rule is:

```text
Fast-LIO pose time used for radar/GPS alignment = t_common_s
Radar frame time                                = radar header stamp or radar filename time
GPS time                                        = GPS CSV timestamp
```

If `/path` export only contains the old LiDAR/IMU epoch, compute a constant offset once and apply it only in the offline export step. The offset can be estimated from paired observations:

```text
time_offset_s = t_radar_or_bag_epoch - t_lidar_header_epoch
```

For the screenshot example this offset is roughly:

```text
1763633750.812 - 1651170149.954 ≈ 112464600.858 s
```

This offset is dataset-specific and should be written to `config_effective.json` whenever used.

## Coordinate-frame policy

The target offline visualization frame should be **ENU**:

```text
x = East
y = North
yaw positive = counter-clockwise from East
```

The workflow must keep these transforms conceptually separate:

```text
Raw Ouster LiDAR frame
    -> LiDAR/body/IMU frame used by Fast-LIO
    -> Fast-LIO local odom frame
    -> ENU / OSM basemap frame

Raw radar frame
    -> radar Cartesian BEV frame
    -> platform/body frame
    -> Fast-LIO local odom frame
    -> ENU / OSM basemap frame
```

Do not fix a global alignment error by silently changing the raw sensor-frame correction, and do not fix a raw point-cloud orientation problem by changing the global ENU alignment. These are different layers.

## GPS and ENU anchoring

The offline OSM overlay requires an external geographic reference. The intended input is a CSV file containing at least:

```text
timestamp
latitude / lat
longitude / lon
```

Optional fields such as altitude, heading, yaw, roll, or pitch can be used later, but the minimum requirement for the OSM/ENU anchor is timestamped latitude/longitude.

The expected process is:

1. Read GPS CSV.
2. Convert lat/lon to a metric projected CRS, preferably UTM zone 33N for Copenhagen (`EPSG:32633`) or a local ENU tangent frame.
3. Select an anchor point/time, usually close to the first valid Fast-LIO pose.
4. Align Fast-LIO local odom to ENU with a 2D transform:

```text
p_enu = R(theta) * p_fastlio + t
```

5. Use the same transform for LiDAR BEV, radar BEV, trajectory, and GPS comparison.

## LiDAR BEV options

There are two valid LiDAR BEV reconstruction paths:

### Option A: use Fast-LIO `/cloud_registered`

This is the closest offline equivalent to what Foxglove shows online.

Use when the goal is to reproduce the accumulated 3D Fast-LIO map as faithfully as possible.

Relevant script:

```text
scripts/export_fastlio_cloud_registered_to_npz.py
scripts/render_fastlio_cloud_registered_bev_osm_video.py
```

### Option B: reconstruct from raw timestamped `.bin` LiDAR scans + Fast-LIO `/path`

This is useful for debugging conventions and for comparing against previous LiDAR odometry notebooks.

Relevant script:

```text
scripts/export_fastlio_path_to_csv.py
scripts/render_fastlio_lidar_bev_osm_video.py
scripts/debug_fastlio_raw_vs_cloud_registered.py
scripts/manual_align_fastlio_first_cloud.py
```

If Option A looks correct and Option B looks inverted/rotated, then Fast-LIO is fine and the issue is likely in the raw `.bin` scan convention, LiDAR-to-body correction, timestamp association, deskewing assumptions, or transform direction used in reconstruction.

## Radar accumulation using Fast-LIO trajectory

The radar stage is not complete in this clean repo yet. The future radar input should provide one of the following:

1. Radar polar images plus a conversion function to Cartesian BEV.
2. Already-converted radar Cartesian images.
3. Radar frame timestamps.
4. Radar metadata: range resolution, azimuth convention, max range, image orientation, transpose/mirror convention.
5. Radar-to-platform extrinsic transform.

The intended radar accumulation chain is:

```text
radar timestamp
  -> synchronize/interpolate Fast-LIO pose at radar timestamp
  -> convert radar polar image to local Cartesian radar BEV
  -> clean/filter radar image if needed, e.g. Wiener + z-score / CFAR-like baseline
  -> apply radar-to-platform/body transform
  -> apply Fast-LIO body pose in local odom
  -> apply odom-to-ENU/OSM alignment
  -> accumulate in global ENU
  -> overlay over OSM basemap
```

Important known convention issue:

- LiDAR/IMU timestamps and radar timestamps are not naturally identical and must be synchronized.
- The LiDAR effective forward direction can be opposite to radar forward in this setup.
- Radar and LiDAR outputs must be transformed into the same global frame before visual comparison.

## Files still needed before final radar integration

To complete the radar part, add or upload:

```text
radar polar-to-Cartesian conversion code
radar preprocessing code, e.g. Wiener + z-score / baseline filtering
radar timestamp parsing convention
radar folder naming convention
radar-to-platform extrinsic guess
GPS CSV path and schema example
```

After these are available, the clean repo can be extended with a dedicated script such as:

```text
scripts/render_fastlio_radar_bev_osm_video.py
```

and later a comparison script such as:

```text
scripts/compare_fastlio_lidar_radar_gps_osm.py
```
