# Legacy BEV / OSM / Radar-LiDAR Workflow Mapping

This document records how the legacy notebooks/scripts map into the clean Fast-LIO harbour repository.

## Reference files

The legacy files are kept under `reference/` and should be treated as calibration/prototyping references, not as production code.

| File | Role |
|---|---|
| `reference/legacy_notebooks/radar_osm_overlay_body_frame_convention_north_up.ipynb` | Manual calibration/alignment notebook for Radar, LiDAR, GPS and OSM. This is the source of the current frame conventions and map-anchor parameters. |
| `reference/legacy_notebooks/lidar_bev_compare_icp_fastlio_basemap.ipynb` | LiDAR BEV comparison notebook. It can plot ICP/GICP LiDAR odometry, Fast-LIO export, or both over an OSM basemap. |
| `reference/legacy_scripts/radar_bev_accumulated_map_with_basemap_follow_view_gps.py` | Radar BEV accumulation script using radar odometry pair transforms and the same OSM/GPS anchoring idea. |

## Current calibrated conventions

These values were extracted from the legacy calibration notebook.

```yaml
start_lat: 55.6742309
start_lon: 12.5867385
end_lat: 55.6722001
end_lon: 12.5809930

body_frame: "LiDAR / IMU frame"
body_to_enu_yaw_deg: -186.5
gps_to_body_x_m: -13.0
gps_to_body_y_m: -1.0

radar_to_lidar_yaw_deg: 199.0
lidar_to_radar_yaw_deg: 161.0

radar_transpose_after_load: false
radar_azimuth_ccw: false
radar_az_offset_deg: 199.0
radar_mirror_x: false

apply_radar_to_lidar_image_warp: false
radar_image_to_body_yaw_deg: 0.0
```

Important interpretation:

- The **body frame** is the LiDAR/IMU frame.
- `BODY_TO_ENU_YAW_DEG` is a display/georeferencing transform from body/LiDAR to ENU.
- `GPS_TO_BODY_X/Y_M` is the vector from GPS origin to body/LiDAR origin, expressed in body/LiDAR coordinates.
- The radar polar convention already makes the radar image visually compatible with the LiDAR/body frame, so the extra image-space radar-to-LiDAR warp is disabled by default.
- The LiDAR single-frame overlay uses the raw LiDAR/body frame directly, with identity yaw and zero translation.

## Legacy accumulation convention

Both the old LiDAR ICP/GICP BEV notebook and the radar BEV script reconstruct global maps from relative pair transforms.

The convention is:

```text
T_used_forward_json = T_ref_curr = current scan -> previous/reference scan
T_map_sensor_k = T_map_sensor_{k-1} @ T_used_forward_k
```

Therefore, for a static accumulated map:

```text
do not invert T_used_forward_json
```

This convention should remain documented because the old LiDAR and radar odometry outputs are still useful baselines.

## Difference between legacy odometry and the new Fast-LIO objective

The old notebooks/scripts use relative pair transforms:

```text
pair_transforms.csv
    frame_ref
    frame_curr
    T_used_forward_json
    used_dx_m
    used_dy_m
    used_yaw_deg
```

The new target workflow should use Fast-LIO as the main trajectory source:

```text
Fast-LIO /path or exported trajectory
    timestamp
    x, y, z
    qx, qy, qz, qw
```

The preferred production approach is:

1. Export Fast-LIO trajectory.
2. Convert Fast-LIO poses into the selected body/map convention.
3. Interpolate Fast-LIO pose at each Radar timestamp.
4. Project each Radar frame to body-frame BEV.
5. Accumulate Radar BEV points/images in the same ENU/map frame used by LiDAR and OSM.

For compatibility/debugging, Fast-LIO absolute poses may still be converted into a synthetic `pair_transforms.csv`, but this should not be the core representation.

## Timestamp policy

Radar and GPS timestamps are in the same epoch as MCAP/bag time, while LiDAR/IMU message `header.stamp` can be in a different epoch.

Use this policy:

```text
raw_header_stamp_s   -> keep original message header timestamp
bag_time_s           -> MCAP/rosbag receive/publish time
common_time_s        -> chosen offline synchronization time
```

For Radar/GPS/Fast-LIO post-processing, the common timeline should be the Radar/GPS/MCAP epoch.

Do not modify the working online Fast-LIO launch just to force timestamp alignment. Synchronization belongs in the offline export/post-processing scripts.

## Fast-LIO LiDAR BEV notes

The legacy Fast-LIO comparison notebook has two strategies for frame correction:

- If the Fast-LIO export has already been patched into the raw LiDAR frame, then point-frame correction must be identity.
- If the Fast-LIO export is unpatched, then raw point clouds may need a point-frame correction, often starting with a 180 degree yaw test.

Do not apply both corrections at the same time.

This was a key observed failure mode:

```text
trajectory looks correct, but accumulated Fast-LIO point cloud is inverted/rotated
```

That indicates the trajectory frame and the raw point-cloud frame are not the same. Fix only the point-frame correction or only the exported-pose convention, not both.

## Radar BEV with Fast-LIO trajectory

The new radar map should not require radar odometry pair transforms.

New intended flow:

```text
Radar PNG / ROS Image at t_radar
    -> preprocess / clean
    -> polar-to-Cartesian or sparse structural extraction
    -> Radar frame
    -> Body/LiDAR frame
    -> Fast-LIO pose interpolated at t_radar
    -> ENU / projected map frame
    -> OSM basemap overlay
```

This gives an accumulated Radar map using LiDAR+IMU Fast-LIO as the trajectory source.

## Suggested production layout

```text
configs/
  harbour_dataset.yaml

scripts/common/
  se2.py
  geo.py
  time_sync.py
  osm_basemap.py
  lidar_io.py

scripts/radar/
  radar_io.py
  radar_preprocess.py
  radar_polar_to_cartesian.py

scripts/
  export_fastlio_path_to_csv.py
  render_fastlio_lidar_bev_osm_video.py
  render_fastlio_radar_bev_osm_video.py
  compare_icp_fastlio_radar_osm.py

reference/
  legacy_notebooks/
  legacy_scripts/
```

## Immediate next implementation target

Create a first production script:

```text
scripts/render_fastlio_radar_bev_osm_video.py
```

Minimum inputs:

```text
--fastlio-trajectory-csv
--radar-dir
--gps-csv
--start-lat
--start-lon
--end-lat
--end-lon
--body-to-enu-yaw-deg
--gps-to-body-x-m
--gps-to-body-y-m
--radar-to-body-yaw-deg or equivalent radar geometry config
--out-dir
```

Expected outputs:

```text
final_accumulated_radar_fastlio_basemap.png
radar_fastlio_bev_osm.mp4
summary.json
debug_time_alignment.csv
```

## Debug order

Use this order to avoid mixing errors:

1. OSM/GPS basemap only.
2. First LiDAR point cloud on OSM using the calibrated body-to-ENU transform.
3. Fast-LIO trajectory only on OSM.
4. Fast-LIO raw LiDAR accumulation on OSM.
5. First Radar frame on OSM using the calibrated radar convention.
6. Radar accumulation using Fast-LIO trajectory interpolation.
7. LiDAR + Radar together in the same ENU/map frame.
