
from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

def _install() -> None:
    import verl.trainer.distillation.losses as losses_mod
    from verl.utils.metric import AggregationType, Metric

    original = losses_mod.compute_forward_kl_topk

    def patched(config, distillation_config, model_output, data):
        try:
            return original(config, distillation_config, model_output, data)
        except RuntimeError as exc:
            if "numel() == 0" not in str(exc):
                raise

            distillation_losses = losses_mod.no_padding_2_padding(
                model_output["distillation_losses"], data
            )
            student_mass = losses_mod.no_padding_2_padding(
                model_output["student_mass"], data
            )
            teacher_mass = losses_mod.no_padding_2_padding(
                model_output["teacher_mass"], data
            )
            device = distillation_losses.device
            zero = torch.zeros((), device=device, dtype=torch.float32)
            metrics = {
                "distillation/student_mass": 0.0,
                "distillation/student_mass_min": Metric(AggregationType.MIN, zero),
                "distillation/student_mass_max": Metric(AggregationType.MAX, zero),
                "distillation/teacher_mass": 0.0,
                "distillation/teacher_mass_min": Metric(AggregationType.MIN, zero),
                "distillation/teacher_mass_max": Metric(AggregationType.MAX, zero),
                "distillation/overlap_ratio": 0.0,
                "distillation/overlap_token_advantage": 0.0,
            }
            logger.debug(
                "distillation metrics: empty response shard (sp shard has no "
                "response tokens); substituting neutral values"
            )
            return distillation_losses, metrics

    losses_mod.compute_forward_kl_topk = patched

    range_original = losses_mod.compute_distillation_loss_range

    def patched_range(distillation_losses: torch.Tensor, response_mask: torch.Tensor):
        mask = (
            response_mask.bool().to_padded_tensor(False)
            if response_mask.is_nested
            else response_mask.bool()
        )
        if int(mask.sum()) == 0:
            zero = torch.zeros((), device=distillation_losses.device, dtype=torch.float32)
            return {
                "distillation/loss_min": Metric(AggregationType.MIN, zero),
                "distillation/loss_max": Metric(AggregationType.MAX, zero),
            }
        return range_original(distillation_losses, response_mask)

    losses_mod.compute_distillation_loss_range = patched_range

    registry = getattr(losses_mod, "DISTILLATION_LOSS_REGISTRY", {})
    for key, fn in list(registry.items()):
        if getattr(fn, "__name__", "") == "compute_forward_kl_topk":
            registry[key] = patched

    logger.info("installed empty-response-shard guard for distillation metrics")

_install()
