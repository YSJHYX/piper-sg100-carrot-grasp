# Green leaf appearance revision

The dynamics scene previously bound one orange material to the entire scanned carrot,
overriding its leaf appearance. `isaac/carrot_appearance.py` now identifies the original
leaf cluster from the original UV texture and binds a green USD face subset. Mesh vertices,
triangle indices, collisions, mass, body transforms and joint control are unchanged.
`env.py` and the static preview builder share this material function. Rendering recorded
states remains a physics-disabled replay; no physical trajectory is re-collected.

`isaac/recolor_experts.py --preview` renders observation 480 from episode 000001.
Without `--preview`, it prepares and re-renders all six episodes, validates complete raw
RGB/depth and camera alignment, checks exact preservation of every non-sensor dataset,
and rebuilds the OpenPI-pinned LeRobot image dataset. Camera K and every recorded optical
pose are checked bit-for-bit against the previous version. All phases are retained.

The user requested removal of superseded yellow data. Each original yellow HDF5 is
removed only after its green raw and native replacements pass validation; parent hashes
and preservation audits remain. Temporary old scene metadata is used for the final
geometry audit before the remaining old-version artifacts are removed.
The old derived LeRobot parquet files are reclaimable duplicates of retained raw content;
their hashes and metadata are archived, and their content can be rebuilt from the original
HDF5. Original raw episodes are hash-verified before reclaiming those derived files.

The new version is `green_leaves_v2`. Raw episode indices/seeds/actions stay 000000–000005.
Staging, per-episode logs and the revision report live under
`datasets/piper_sg100/appearance_versions/green_leaves_v2`.
Only after six raw validations and six LeRobot validations pass are current raw/ and
lerobot/ replaced. The registry then carries the new appearance version and parent hashes.
The native converter's `--prune-cache` releases regenerable Arrow caches between loads
and after validation, so image dataset append caches cannot accumulate on a small disk.
No cleaning, training normalization or pi0.5 training runs as part of this revision.

The user subsequently requested removal of the old yellow version. The concurrent
`--prune-yellow` mode removes each old HDF5 only after green raw and LeRobot validation,
records parent/new hashes, and anchors directory descriptors to stay safe during renames.
Old scene metadata remains until the final geometry audit; old-version files are then
removed. Six physical episodes remain, with their numerical data unchanged.

After publication and six parent-HDF5 cleanup records, run `--audit-published` in the
LeRobot export environment. It verifies stored scene geometry/physics, all numerical
datasets and original trace files, loads all six current episodes, checks green grasp
frames against raw images, then removes the remaining superseded yellow artifacts.
It writes final resource measurements and `audited.marker`; derived Arrow caches are
removed after this check.
