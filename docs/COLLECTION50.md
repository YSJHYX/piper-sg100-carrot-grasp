# Thirty additional expanded-workspace experts

> SUPERSEDED PROTOTYPE, EXCLUDED FROM TRAINING COLLECTION. The user corrected the
> requirement to stronger grip during transport with the original release height.
> Read [COLLECTION50_TRANSPORT.md](COLLECTION50_TRANSPORT.md) for the active v3
> batch. Do not resume the low-release workflow or use its timing forecast below.

The user authorized thirty **additional** experts: preserve physical episodes
000000–000019 and their completed 32-SPP export; collect 000020–000049, for fifty
total. Initial centres are in world X=[0.155,0.355], Y=[0.150,0.350] metres.
Initial object yaw remains within -45/+45 degrees relative to world X. Fifteen
positions each have two recorded yaw choices. Entire initial meshes must remain
in the right half tabletop, with the existing 2 cm table-edge margin. Top-edge
positions therefore exclude some extreme yaw combinations; excluded combinations
are explicitly recorded in the fixed plan. The object is never moved to an easier
position to replace a failed physical attempt.

`config/collection50.json` is a separate configuration; historical scene configs,
trace, scenes and capture manifests are untouched. The explicit seed/pose plan is
`datasets/piper_sg100/collection_plan_000020_000049.json`. Accepted raw captures are
published under `raw/episode_NNNNNN` after quality checks. Failed/incomplete
attempts stay labelled in `pending50`. Registry paths for historical episodes in
pending20 remain unchanged; their already-completed physical/RGB status is indexed
without moving their source folders.

The previous expert opened its hand with the carrot bottom about 112.8 mm above
the tray floor. `secure_place_v2` changes targets, not physics parameters: smooth
quintic arm motions; closure .90 within existing joint limits; a 35 mm test lift;
actual object/flange relative-position monitoring; bounded tightening to .98 if
needed; slower transfer; a 35 mm forward offset inside the tray; closed-hand
lowering toward 6 mm object-floor gap, conservatively limited by actual hand
collision hulls and the tray floor/rim; staged opening. J1=90 degrees, J9=180
degrees and J4=0 remain frozen until home. No attachment, teleported fingers,
friction/mass changes or fake object trajectories are used.

Pilot 000020 completed physically with maximum closed-hand relative slip about
0.022 mm and actual release floor gap about 1.9 mm. The first pilot's exact control
sources are retained in its provenance and the batch's `provenance/first_pilot_v2`.
Revision v2.1 additionally searches small wrist-yaw offsets when joint limits make
exact yaw alignment infeasible, without changing the object's planned pose. At
X=.355,Y=.150, object yaw +45 degrees, a wrist offset of -10 degrees passed the
pure-FK IK precheck where exact alignment did not. Every such choice and source
hash is recorded; actual success still requires physics and recorded quality gates.

Raw data remains 24-Hz control and 240-Hz physics, all 38 actual/commanded DOFs,
derived 14D state/action, actual right-hand joints, every phase and the terminal
observation. Episode lengths may exceed the old 1141 observations; the pilot has
1381 observations and 1380 transitions. Physical quality checks retain the full
mesh tray test, frozen-joint feedback, left/right separation and hand/table
collision support checks. New acceptance additionally requires closed-hand slip
<=12 mm and release height <=30 mm. No cleaning or LeRobot export is run here.

`isaac/collect_expanded30.py` benchmarks episode 000020 through physical capture,
quality checks and full video, then continues the remaining cases in two independent
pipelines. Each planned case has at most two attempts before explicit failure;
failures do not silently drop that case. It is launched with the Isaac Python,
`source isaac/run_env.sh`, `ISAAC_RTX_BYPASS_DRIVER_CHECK=1`, and nohup.

The incremental RGB root is `outputs/offline_rgb2_32spp_000020_000049`. Only
cam_high and full-frame cam_right_wrist RGB are exported, with PathTracing 32 SPP.
High retains fixed native ROI [142,104,462,344); every new physical trajectory is
audited across all states before rendering. A crop failure retains physics and
stops for inspection rather than clipping contact details. No depth/low/left-wrist
stream is generated. Per-episode render plans bind their immutable source hashes;
a stable parent batch identity lets already-finished episodes publish while later
physical cases are still being collected. Native rendering, per-frame checkpoints,
192-frame process recycling and bounded 20-second frame watchdog recovery reuse
the existing renderer. `--worker-plan` selects the immutable episode plan.

`first_episode_time_estimate.json` records actual numeric, quality and full-render
wall times. Remaining time is estimated for two pipelines, with a 35% variability
allowance and an additional thirty-minute shutdown margin. Times use Asia/Shanghai.
This is a forecast from one complete sample; no power-off is scheduled, and failed
boundary cases may require intervention. The batch `complete.json` appears only
after all thirty actual experts and their full videos pass.

For local delivery run `isaac/fetch_offline_videos.py` with the expanded output,
`--expected-spp 32 --start 20 --count 30`; use a distinct local folder
`offline_rgb2_delivery/videos_32spp_added30`. Existing twenty videos stay separate.
