# Project maintenance

- Current user-authorized work (2026-11-21): natural Manus hand teleoperation in the
  existing scene, with independent PiperX target-pose IK. No automatic grasp demo or
  production collection batch. Default local run/teleop waits for explicit operator
  input. Reuse manus-sg100-teleop/linux worker and sender without changing their mapping.
- In natural mode all 11 hand joints follow the existing Linux retargeter: do not
  enter gripper mode, freeze J1/J4/J9, auto-tighten/release, or apply scalar closure.
  The old gripper rules below apply only to historical expert code/data.
- Keep gravity and scene contacts enabled. Do not copy the standalone Manus Isaac
  scene's zero gravity or disabled contacts. Use drives, never live qpos teleportation.
- PiperX target marker edits/IK previews never move the arm; explicit Move is required.
  Startup/stream recovery must not automatically start/resume a trajectory.
- Natural mode must keep arm targets separate from all 11 hand targets and record
  actual joint feedback separately from requested retargeter values.


- Read README.md and docs/REVIEW_20261119.md for current evidence and limitations.
- Scope: right PiperX + right SG100, simulation first. Do not operate real hardware.
- Historical expert gripper mapping lives only in isaac/gripper.py. J1=90°, J9=180°, J4=0° throughout
  the task after conversion; restore the original hand only after returning home.
- Use position targets for physics control. Do not teleport fingers or attach the carrot
  to fake a grasp. Rendering a recorded pose trace must be labelled as replay.
- Preserve finite model joint limits. A rendered grasp is not evidence of contact stability.
- Rebuild through isaac/rebuild_assets.py, not ad hoc USD patch scripts.
- Keep experimental outputs in outputs/ and exclude them from Git. Keep source entry points
  few and documented; remove obsolete alternatives once a replacement is checked.
- RGB unavailable means None/error, never a silently accepted black training image.
- Episode 000000 raw capture/export checks are documented in docs/EXPERT_000000.md and its manifests.
  pi0.5 training has not run. Preserve raw data and do not silently filter phases.

- Image-mode LeRobot creates large derived Arrow caches. Set `HF_DATASETS_CACHE` to
  `datasets/cache/huggingface_datasets` on the data volume before importing dataset libraries.

- Appearance revisions keep the same six physical episodes. Read registry.json and
  docs/APPEARANCE_GREEN_V2.md. Superseded yellow files were removed at the user's request;
  their parent hashes remain as audit records, not as an active raw directory.

- Current user workflow is RAW COLLECTION ONLY. Do not generate LeRobot duplicates
  during capture. Cleaning, split/window selection and training export belong to
  /root/autodl-tmp/piper-pi05-data-cleaning after collection is complete.

- The approved offline RGB preset is PathTracing 32 SPP for all twenty completed
  physical episodes. Export only cam_high (fixed ROI 142,104,462,344 at 640x480)
  and cam_right_wrist (full 640x480), with no depth. Keep all numeric data and task
  phases. See docs/OFFLINE_RGB2.md. Superseded 256-SPP and comparison renders were
  removed at the user's request; cleanup provenance is in outputs/render_cleanup_32.

- Original HDF5 containers now retain all physical/numeric data and calibration,
  with old four-view RGB/depth payloads pruned after exact value/attribute checks.
  Source scene, trace and capture manifest bytes remain immutable for the live
  renderer. Historical capture manifests/validation files may describe the old
  sensor export; consult storage_manifest.json and registry storage status for
  current availability. Historical twenty-episode RGB belongs to
  outputs/offline_rgb2_32spp_20.

- The historical collection batch added thirty episodes 000020-000049 (fifty total).
  Read docs/COLLECTION50_TRANSPORT.md before changing its controller or data. Use the frozen
  collection_plan_000020_000049_transport_v3.json and separate config/collection50.json:
  X=[0.155,0.355], Y=[0.150,0.350] m, object yaw within +/-45 degrees. Keep
  historical twenty physical sources and RGB untouched. Do not replace a failed
  boundary case with an easier object pose. Pending50_transport_v3 attempts need physical
  quality acceptance before publication to raw and rendering.
- isaac/collect_expanded30.py owns this batch; do not start a competing controller.
  Its first full physical/QC/render/video result benchmarks the shutdown forecast;
  the remaining work uses two independent pipelines. Use the same approved
  two-view 32-SPP preset in outputs/offline_rgb2_32spp_000020_000049_transport_v3, with an
  all-frame crop audit per episode. No depth, LeRobot copies or automatic power-off.
  Control-source snapshots and their hashes belong to each new capture's provenance.
- The user explicitly clarified transport grip stability, not near-floor release.
  Use secure_transport_v3 (initial closure .98, cap 1.0, full 240-Hz translation/
  rotation audit). Preserve original release height. Do not add closed-hand
  lowering or supported staged release. Exclude secure_place_v2 prototypes in
  outputs/low_release_pilot_archive_20261120 and never resume their old render root
  or reuse their shutdown forecast.
