# Thirty additional experts: stronger transport grip

The user clarified that the concern is grip stability **during movement**, not
near-floor release. The active strategy is `secure_transport_v3`: initial closure
0.98 instead of historical 0.80, with bounded tightening to 1.00. Finite joint
limits, 30/2 hand gains, 1.5-Nm drive maximum, friction, mass and collisions remain
unchanged. A tighter target is not a measurement of fingertip force. Raw solver
joint feedback is retained but is not a calibrated fingertip force sensor.

Monitor the actual object/flange relative position and rotation **before the first
lift**. Perform a 35 mm test lift, complete the lift and a smooth 5-second transfer.
If displacement exceeds 2 mm or rotation exceeds 3 degrees, tighten within the
remaining closure margin. Online abort is 10 mm or 15 degrees. Acceptance checks
all recorded 240-Hz steps from test-lift start through transfer: displacement
<=3 mm and rotation <=5 degrees. Common rigid wrist motion is not object slip.
Intentional release is excluded. No object attachments or teleported fingers.

Restore the original basket-centre object target at +0.10 m and open at that
height. Do not lower into the basket or wait for floor support before releasing.
J1=90 degrees, J9=180 degrees and J4=0 remain frozen until home. Retain all phases,
38 actual/commanded DOFs, forces, 14D derived state/actions, 24-Hz observations,
240-Hz physics, timestamps and terminal observation. No cleaning or LeRobot copies.

Preserve original episodes 000000-000019 and their completed two-view 32-SPP RGB.
The thirty new episodes are 000020-000049. Initial centres are
X=[0.155,0.355], Y=[0.150,0.350] m; object yaw is within +/-45 degrees. Fifteen
positions have two yaw choices each. Full initial meshes must fit the right table
with the existing 2 cm margin; excluded edge/yaw combinations are recorded. Do
not replace a failed boundary case by an easier object pose. A small wrist-yaw
adaptation for joint limits is allowed and logged without changing object pose.

Revision v3.1 reserves 2 degrees inside arm joint limits. A float32-to-float64
clipping fix prevents a tensor value rounded just past a URDF boundary from
crashing the flange FK; it changes no recorded physical values or model limits.
The first v3.0 pilot and the right upper corner both passed without reaching that
edge. The right lower +45-degree case passed v3.1 with a -15-degree wrist offset.
Source snapshots/hashes distinguish these revisions.

Active paths:

- Scene: `config/collection50.json` (historical configs stay unchanged).
- Plan: `datasets/piper_sg100/collection_plan_000020_000049_transport_v3.json`.
- Controller: `isaac/collect_expanded30.py`; grip helper: `isaac/secure_grip.py`.
- Attempts: `datasets/piper_sg100/pending50_transport_v3`.
- Accepted captures: `datasets/piper_sg100/raw/episode_NNNNNN` after quality gates.
- Grip audit: per-capture `grip_quality_240hz.json` and result/manifest.
- RGB/video/status: `outputs/offline_rgb2_32spp_000020_000049_transport_v3`.

Rendering remains native PathTracing 32 SPP, fixed high ROI [142,104,462,344)
from 640x480 and full-frame cam_right_wrist. No depth/low/left-wrist streams.
Left-arm geometry/state remain. Audit every state for crop coverage before replay;
disable physics in memory and use recorded actual poses. Source hashes, numeric
copy checks, atomic frame publication, 192-frame process recycling and bounded
watchdogs reuse `render_offline20.py`. Do not start competing coordinators.

Run from project root with Isaac Python after `source isaac/run_env.sh` and
`export ISAAC_RTX_BYPASS_DRIVER_CHECK=1`. First use
`$ENV_PYTHON isaac/collect_expanded30.py --prepare-only`, then launch the same
script under nohup, with stdout at the active output's `collection.log` and PID
in `controller.pid`. Restart resumes validated physical/RGB checkpoints. Each
case has at most two attempts; persistent failure reports an explicit error.

The first expert is benchmarked through physics, quality, full RGB/video and
validation; remaining 29 use two independent pipelines. Actual timing and an
Asia/Shanghai forecast go to `first_episode_time_estimate.json`. It includes 35%
variability and a thirty-minute margin but schedules no power-off. `complete.json`
requires all thirty accepted experts and complete videos. Local delivery uses
`fetch_offline_videos.py --start 20 --count 30 --expected-spp 32` and
`offline_rgb2_delivery/videos_32spp_added30_transport_v3`.

The superseded low-release `secure_place_v2` captures are retained but **excluded**
in `outputs/low_release_pilot_archive_20261120`, with an archival mapping and
original registry. Never resume `outputs/offline_rgb2_32spp_000020_000049` or use
its old timing forecast. That prototype misunderstood the user's concern.
