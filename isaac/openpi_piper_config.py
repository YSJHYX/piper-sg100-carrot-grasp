"""Integration fragment for OpenPI main (LeRobot rev pinned in its pyproject.toml).

Import make_config in an OpenPI checkout and append its result to _CONFIGS. No
Trossen sign/gripper conversion, no claimed training/normalization from one episode.
"""
def make_config(repo_id='local/piper_sg100_carrot'):
    from openpi.training.config import TrainConfig,LeRobotAlohaDataConfig,DataConfig
    from openpi.models.pi0_config import Pi0Config
    from openpi import transforms
    from openpi.training import weight_loaders
    cameras=('cam_high','cam_low','cam_left_wrist','cam_right_wrist')
    return TrainConfig(
        name='pi05_piper_sg100_carrot',model=Pi0Config(pi05=True,action_horizon=50),
        data=LeRobotAlohaDataConfig(repo_id=repo_id,adapt_to_pi=False,use_delta_joint_actions=True,
            base_config=DataConfig(prompt_from_task=True),
            repack_transforms=transforms.Group(inputs=[transforms.RepackTransform({
                'images':{c:'observation.images.'+c for c in cameras},
                'state':'observation.state','actions':'action','prompt':'task'})])),
        weight_loader=weight_loaders.CheckpointWeightLoader('gs://openpi-assets/checkpoints/pi05_base/params'))
