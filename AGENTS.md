# Project maintenance

- Read README.md and docs/REVIEW_20261119.md for current evidence and limitations.
- Scope: right PiperX + right SG100, simulation first. Do not operate real hardware.
- Right hand mapping lives only in isaac/gripper.py. J1=90°, J9=180°, J4=0° throughout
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
