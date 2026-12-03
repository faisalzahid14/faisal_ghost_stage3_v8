# Official run

- **Package:** `faisal_ghost_stage3` (version 8.0.0)
- **Entry point (no arguments):**

  ```bash
  ros2 run faisal_ghost_stage3 controller
  ```

- **Time to start moving:** the first drive command is published on the first 20 ms control tick after `/scan` and `/ego_racecar/odom` arrive. The nine local practice-pack tests measured actual movement 3.5–5.1 s after starting the entry point. Confirm startup on the competition machine before submission.
- **Modes:** reads `F1TENTH_MODE` (`practice` or `race`; unset means race with no data), `F1TENTH_DATA_DIR` and `F1TENTH_TMP_DIR`. Default parameters are the race settings. The launch starts no simulator and no other tools, and sets no ROS networking.

## Build

```bash
colcon build --symlink-install
source install/setup.bash
```

Dependencies: `rclpy`, `sensor_msgs`, `nav_msgs`, `std_msgs`, `ackermann_msgs`, NumPy and SciPy, all declared in `package.xml`. Nothing is downloaded and nothing runs at build time. Without SciPy the controller still drives, using reactive driving only.

## What the controller does

Default settings prioritize finishing: exploration is capped at 4 m/s, the learned-line profile at 12 m/s, planned lateral acceleration at 10 m/s², and map clearance at 0.45 m. These settings apply unchanged to all tracks and both modes. Numerical libraries are restricted to one thread each so they share the CPU with the simulator.

1. **Practice, lap 1 (exploration):** a footprint-aware reactive driver steers through the largest gap, after extending every obstacle edge by the car's width. It checks each planned arc for body clearance before using it. Meanwhile an occupancy map of wall hits is built from this run's own LiDAR and odometry.
2. **Loop closure (about 1 s of computation, in a background thread):**
   - The centreline is found by sliding an elastic band onto the ridge of the map's distance-to-wall field.
   - A **minimum-curvature racing line** is solved as a bounded quadratic programme inside the measured free space, with a body-clearance margin.
   - A **time-optimal speed profile** is computed from the car's own dynamics. It accounts for lateral and steering limits, the drive-acceleration curve, braking, and a braking/acceleration window in corners.
3. The line is **saved immediately** to `F1TENTH_DATA_DIR` with an atomic write: temporary file, then rename. Laps 2–3 are raced on it. After each lap, sections with contact, small body clearance or large tracking error are slowed, and the file is re-saved.
4. **Official run:** the saved line is loaded read-only and validated. Nothing is ever written to `F1TENTH_DATA_DIR` in race mode. If the file is missing or invalid, the car explores and builds its line in `F1TENTH_TMP_DIR` during the run, so it still drives.

### Tracking control

- **Lateral:** a delay-aware LQR, with gains scheduled over speed and acceleration, built on the single-track model of the car. The model includes load transfer, the steering servo and input delay. Steady-state steering for the line's curvature is the feedforward.
- **Longitudinal:** inverts the simulator's speed loop and anticipates latency.
- **Corner technique:** hard braking only in a straight line, then a limited braking and acceleration window in corners. In this car, braking while turning reduces steering response and can spin it.
- **Safety:** a LiDAR supervisor slows the car if anything blocks the line ahead. The car rejoins the line reactively if it is far off it, and reverses briefly after a stall. It keeps driving after contacts and never exits on its own.

## Files written

| Mode | Location | Content |
|---|---|---|
| practice | `F1TENTH_DATA_DIR/v8_raceline.npz` | own racing line, speed profile, learned speed scale (well under 1 MB) |
| race, no usable data | `F1TENTH_TMP_DIR/v8_raceline.npz` | same, learned during the run |

The repository contains **no map, track, centreline or racing-line data**. Every line is generated during the event from the car's own sensors. The controller does not subscribe to `/map`. It publishes only `/drive`, from this single node.

Saved lines are checked for matching array shapes, finite values, positive sample spacing, a closed seam, feasible speeds and curvature, and wall clearance before activation. Missing, unreadable or invalid practice files leave reactive driving active. Saves account for both the existing file and its temporary replacement against a conservative 50,000,000-byte folder budget.

LiDAR beams with positive infinity mean no return within range. Empty obstacle sets are supported. Invalid scan geometry produces a zero-speed command without terminating the node; NaN and nonpositive ranges do not count as open space.

## Topics

- **Subscribed:** `/scan`, `/ego_racecar/odom`, `/ego_racecar/collision`, `/competition/race_status`, `/competition/lap_count`
- **Published:** `/drive`

## Local verification — 3 December 2026

All nine runs used the same default settings and entry point, a fresh simulator for each run, and a read-only controller filesystem with only the platform-designated folders writable. Race data was mounted read-only; each empty-data race received a separate empty read-only folder. Maps, simulator files, logs and test-generated data were kept outside this submission directory.

Every run completed three laps with zero collisions and no controller exit. The times below are wall time from controller start to the third completed lap, not the competition's scored lap-time sum.

| Track | Practice | Race with practice data | Race with empty data | Practice data |
|---|---:|---:|---:|---:|
| Hockenheim | 186.1 s | 118.6 s | 184.8 s | 229,426 bytes |
| Zandvoort | 194.7 s | 124.5 s | 194.1 s | 245,810 bytes |
| Monza | 217.9 s | 129.9 s | 217.8 s | 285,426 bytes |

Additional checks covered the Jazzy build, entry-point discovery, malformed and empty LiDAR scans, missing/corrupt/invalid practice files, failed line activation, collision/stall recovery, atomic writes, the data-size budget and unset-mode behavior. A newly generated line also passed the stricter persistence validation. Sensor smoke tests confirmed that the installed node kept publishing through contact and malformed scans.

These are local development results, not an official inspection pass. The final remote Git tag and fresh-clone build must be verified as part of upload. Simulator real-time factor was not instrumented in these tests; the organizer's requirement of at least 0.97 times real time remains to be verified on the competition machine.

## Before submission

Use this directory (the one containing this README and `src/`) as the repository root. Keep practice maps, recorded trajectories, simulator packages and test workspaces outside the submission repository.

1. Run the organizers' complete sandbox test procedure on Hockenheim, Zandvoort and Monza, with unchanged settings. Each track needs a fresh-simulator practice run, a fresh-simulator race using read-only practice data, and a fresh-simulator race with an empty data folder.
2. Check movement within 30 seconds, continued driving after contact, no controller exit, at most 50 MB in the practice data folder, and simulator speed of at least 0.97 times real time. Record the actual startup time and update the estimate above if necessary.
3. Commit the final source and inspect the tracked file list. Include no build, install or log directories, `COLCON_IGNORE` files, absolute/home paths, maps or trajectory files. Build the exact final commit in an empty workspace with plain `colcon build --symlink-install` and the official simulator workspace sourced.
4. Register the repository HTTPS URL, package `faisal_ghost_stage3`, entry point `ros2 run faisal_ghost_stage3 controller`, a team tag of 2–4 capital letters/digits, and a hex team colour. For a private repository, give organizer account `KayiiX` access and obtain clone confirmation.
5. Tag the tested final commit `stage3-final`, push that tag before the freeze, and verify it exists on the remote. Freeze that version. Use `stage3-final-fix` only if inspection fails and the organizers' fix window permits it.

Passing a build or a sensor smoke test does not establish the three-track driving results or the platform's real-time performance requirement.
