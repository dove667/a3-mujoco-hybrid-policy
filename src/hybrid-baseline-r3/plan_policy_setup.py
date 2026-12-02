"""Construct the same grasp-conditioned FiLM policy for training and evaluation."""

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors

from shared_plan_policy import SharedPlanPolicy


def prepare_plan_policy(config, device):
    policy_config = PreTrainedConfig.from_pretrained(config["processor_source"], local_files_only=True)
    policy_config.device = str(device)
    policy_config.pretrained_backbone_weights = None
    policy_config.pretrained_path = None
    policy_config.n_decoder_layers = config["decoder_layers"]
    policy_config.n_action_steps = config["n_action_steps"]
    model = SharedPlanPolicy(policy_config, config["experts"], config["top_k"]).to(device)
    pre, post = make_pre_post_processors(
        policy_config, pretrained_path=config["processor_source"],
        preprocessor_overrides={"device_processor": {"device": str(device)}},
        postprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    return model, pre, post
