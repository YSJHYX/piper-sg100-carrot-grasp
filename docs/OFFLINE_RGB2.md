# Offline RGB2 replay of the twenty physical episodes

The user selected **32 SPP** after comparing 32/64/128 with a 256-SPP reference.
The current default is 32 and the production output is
`outputs/offline_rgb2_32spp_20`. All twenty episodes are rendered at this setting;
256-SPP images are not relabelled or mixed into the new export. Superseded
256-SPP output/checkpoints and comparison samples were subsequently deleted at
the user's request. Physical captures and all their numeric records remain protected.

This export reads the saved `scene.usdc`, actual rigid-body poses in `trace.npz`,
and immutable numeric HDF5 datasets. Source capture files and registry are never
modified. `pending20` is eligible only when numeric capture and success checks
are complete; incomplete/rejected captures are excluded. The old sensor exporter
remains paused. This is recorded-state replay, not another grasp or policy run.

The standalone entry point is `isaac/render_offline20.py`. It checks registry,
manifests, file presence, finite values, 38-DOF states, all 240-Hz records,
timestamps, terminal observation, and exact trace/HDF5 agreement. Each frame is
rendered at native 640x480 with original camera poses/intrinsics before cropping.
Physics APIs/joints are removed in memory; the timeline is never played.

Only `cam_high` and `cam_right_wrist` RGB render products are created. The wrist
default is the full frame. `--high-roi auto` audits every recorded frame of every
selected episode using projections of the visible right hand, carrot and basket.
It retains candidate `[142,104,462,344)` only when it covers this geometry, with
8-pixel margin, throughout; otherwise it expands one fixed ROI. The audit and
actual fixed ROIs are saved before rendering. No camera movement, FOV changes,
depth products, left-wrist/low images, AI editing, or numeric cleaning is used.
The left arm model and numerical state remain present.

```bash
cd /root/autodl-tmp/piper-sg100-carrot-grasp
source isaac/run_env.sh
export ISAAC_RTX_BYPASS_DRIVER_CHECK=1
nohup "$ENV_PYTHON" -u isaac/render_offline20.py \
  --input datasets/piper_sg100 --output outputs/offline_rgb2_32spp_20 \
  --spp 32 --high-roi auto --right-wrist-roi 0,0,640,480 \
  --start 0 --stop 20 --resume \
  > outputs/offline_rgb2_32spp_20.log 2>&1 < /dev/null &
```

The CLI also supports `--audit-only`, `--min-free-gb` (default 3 GiB) and bounded
`--retries` (default 3). Restart with the same command and `--resume`. A different
input/configuration requires a new output directory. One controller is allowed
per output directory. Each small batch uses a fresh simulator process. Source hashes
and original numeric datasets bind the job identity.

Long-running renderer instances were observed to enter approximately 60-second
frame waits with an idle GPU after several hundred observations. Rendering now
recycles the simulator every `--batch-size 192` source frames, disables the unused
default viewport, and records separate pose/update/render/readback/PNG timings.
This does not change either exported camera, physical replay, SPP, or crop.
The parent monitors `episode_*/worker_status.json` independently of the simulator.
If a frame exceeds `--max-frame-seconds 20`, it dumps the worker's Python stack,
terminates it and restarts from verified checkpoints. At most
`--max-worker-restarts 2` restarts are allowed per batch; persistent failures exit
with `error.json`. Simulator startup and shutdown also have finite deadlines.
`runtime.json` records the operational settings separately from immutable image
identity, so already validated 32-SPP frames remain reusable.
`--workers 2` overlaps two different episodes so USD pose updates and PNG
validation in one process can overlap GPU work in the other. Each episode has an
independent worker lock, progress and heartbeat. Atomic JSON uses distinct staging
names to avoid concurrent progress writers colliding. If either episode fails
persistently, the parent cancels the remaining workers and retains checkpoints.
Use `--workers 1` on a host without enough GPU memory for two simulator contexts.

Each `episode_NNNNNN/frames/FFFFFF/` contains exactly two lossless RGB PNG files,
`frame.json` and its checksum. Metadata includes original frame index, simulation
time, wall timestamp, phase, terminal flag, per-camera valid flag, native/cropped
resolution and K, actual world optical pose, SPP and RGB/file hashes. Temporary
frame directories are published by atomic rename only after decoding and checksum
validation. Resume rechecks complete pairs; damaged/incomplete pairs are rendered
again. No whole episode RGB array is kept in RAM. Disk space is checked before
launch and before every frame/video; repeated failures exit with `error.json`.

Each episode also contains a byte-identical `trace.npz`, and `numeric.hdf5` with
**all non-sensor source datasets**, including both arms/hands, all actions and
11400 physics microsteps. Copying is verified by per-dataset value hashes. Source
scenes/configs remain read-only references with SHA256 provenance in `plan.json`.
The new camera lists/calibrations/checksums refer only to the two selected views.
Original legacy sensor fields are not copied. This is raw derived RGB data, not
a LeRobot dataset or a completed pi0.5 training dataset.

`expert_NNNNNN.mp4` is a 24-fps side-by-side viewing video with all 1141 source
observations (47.542 s), including terminal. Text is added only to the viewing
video, never training PNGs. Video size depends on fixed ROIs, with padding but no
rescaling of either image. MP4 is fully decoded/count-checked before atomic
publication. Episode `manifest.json` is published only after complete frame/video
validation. The root `complete.json` appears only after all twenty videos pass.
Use root/episode `progress.json`, the log, and `error.json` to inspect progress.

For delivery to another computer, `isaac/fetch_offline_videos.py` polls published
episode manifests, downloads completed videos to `.part` files, verifies their
SHA256 values and atomically publishes them. It exits after twenty deliveries,
on a renderer error, or after five consecutive connection failures. SSH credentials
come from `CARROT_SSH_PASSWORD` or the SSH agent, never from source code. Use
`--host`, `--port`, `--remote-output`, and `--output` to configure delivery;
restarting skips already downloaded files only after verifying their checksums.
For production, set `--expected-spp 32` and use a distinct local directory such
as `offline_rgb2_delivery/videos_32spp`. Downloads stream over SSH and support
both old and new Paramiko versions without unbounded SFTP prefetching.

Historical four-view/depth instructions in COLLECTION20/EXPERT_000000 describe the
original capture. This dedicated export follows the later two-RGB-view request.

To compare sampling quality without restarting the batch, use
`isaac/preview_offline_spp.py --source-plan outputs/offline_rgb2_32spp_20/plan.json
--output outputs/spp_comparison/spp_64 --spp 64`. The default compares the same
72 original observations from three short ranges (504:528 contact, 552:576 lift,
768:792 release), at original 24 fps, with fixed native calibration and crops.
Preview output is isolated from the batch; source indices/phase labels mark each
clip segment. It never marks a partial trajectory as a complete episode.

## Superseded render cleanup

`isaac/prune_legacy_renderings.py --apply` was explicitly authorized to remove
old render payloads. The original mixed HDF5 containers were repacked atomically:
all retained datasets, values, shapes, dtypes and attributes were checked before
publication, including both arms, 240-Hz microsteps and original calibration.
Only legacy image/depth groups and sensor render hashes/timing arrays were removed.
The frozen obsolete four-camera exporters were terminated; the running two-worker
32-SPP controller was not signalled, restarted, or reconfigured.

Capture `manifest.json`, `scene.usdc`, `trace.npz`, configuration and result bytes
remain identical to the live rendering plan. Capture sensor-complete flags and
old validation reports are historical; per-episode `storage_manifest.json` and
the registry explicitly describe which old sensor payload was pruned and link to
the current external RGB export. Original HDF5 SHA256 values in the registry were
updated, with previous hashes retained for provenance. A complete renderer input
rediscovery was required to match the live plan exactly after cleanup.

`outputs/render_cleanup_32/report.json` records deletion scope, preserved physical
checks, reclaimed space and unchanged live job identity. Tiny old plan/audit JSON
files remain under its `provenance/`; superseded image/video data and redundant
physical copies in the old derived exports are gone. Source portable scenes and
all original physical records remain. No cleanup is performed inside the active
`outputs/offline_rgb2_32spp_20` tree.
