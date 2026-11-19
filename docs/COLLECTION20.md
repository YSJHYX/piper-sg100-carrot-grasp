# Bounded pose collection to twenty demonstrations

Preserve current green episodes 000000–000005 and add exactly 000006–000019. The
carrot centre remains within X=[0.155,0.205], Y=[0.225,0.275] m. The complete mesh
must remain on the right half tabletop with a 2 cm boundary margin. Yaw is bounded
by -45/+45 degrees relative to world X. Basket, materials, cameras, object scale,
frame rate, raw fields and episode length remain unchanged.

The explicit plan uses seven positions, each with paired clockwise/counterclockwise
yaws (magnitudes 6,12,18,25,32,39,45 degrees); the prior six zero-yaw episodes remain.
This gives repeated positions with different orientations within twenty examples.
Expert control follows actual settled carrot yaw, estimates the contact-pad offset,
then returns wrist orientation during transfer with live object-offset correction.
The hand's J1/J4/J9 stay frozen. An IK residual gate rejects unreachable poses.

The first +/-45 degree runs both succeeded physically. Failed or incomplete runs
are saved and labelled and are never exported as accepted experts. They do not
replace difficult planned poses with easier ones. Collection runs all numerical
captures/quality checks first, then full four-camera raw RGB/depth rendering. No LeRobot copy is generated here.
Old six raw episodes are preserved byte-for-byte. Cleaning and training-format export
belong to the separate piper-pi05-data-cleaning project.

```bash
source isaac/run_env.sh
export ISAAC_RTX_BYPASS_DRIVER_CHECK=1
$ENV_PYTHON isaac/collect_batch.py --target-count 20 --plan-only
$ENV_PYTHON isaac/collect_batch.py --target-count 20
```

The original no-argument five-episode batch command is historical; the collector
now requires an explicit target. Source task_geometry tests verify bounded random
poses, reproducibility and principal-axis orientation. Runtime acceptance checks
actual occupied mesh containment, stable lift/hold, all-240Hz actual hand collision
support vertices against the tabletop (2mm solver tolerance), positive conservative
right-hand/left-arm separation, finite states, and frozen-joint feedback errors.
Sensors retain all 1141 states including terminal, with 1140 transitions at24Hz,
11400 microsteps at240Hz, four640x480 RGB/depth views. No raw cleaning is applied.

The collection handoff describes phase/mode fields and a suggested whole-episode
validation count, but does not apply any cleaning or training split here. Do not mix hand conversion or
restoration into a one-dimensional gripper action policy. Before inference, a fixed
lifecycle controller prepares the claw; after the task it returns while frozen then
restores the hand. The joint-target policy output requires an execution adapter;
the current Cartesian env.step interface is not interchangeable with joint targets.

Twenty demonstrations do not guarantee a successful learned policy. The final
unseen-pose evaluation plan contains new position/yaw combinations and no additional
training demonstrations. Expert success is not a policy evaluation. Training,
normalization, cleaning and policy rollout evaluation remain subsequent work.
OpenPI also notes that transfer to new robots is not guaranteed:
https://github.com/Physical-Intelligence/openpi

Workflow confirmed by the user: complete raw HDF5 -> piper-pi05-data-cleaning audit/cleaning
-> training-format export -> pi0.5. The local preset was read and its input contract
matches the collector. No cleaning, normalization or export is run during collection.
