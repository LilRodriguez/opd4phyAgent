
from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

def robust_fix_3d_position_ids(data) -> None:
    pass

    if "position_ids" not in data.keys():
        return
    pid = data["position_ids"]
    if not (isinstance(pid, torch.Tensor) and pid.is_nested and pid.dim() == 3):
        return

    current_ragged = getattr(pid, "_ragged_idx", 1)
    offsets = pid.offsets()
    values = pid.values()

    if current_ragged == 2:

        if len(offsets) >= 2 and offsets[-1].item() == values.shape[-1]:
            return

    try:

        pid._ragged_idx = 1
        samples = pid.unbind()
    except Exception:

        pid._ragged_idx = 2
        return

    new_values = torch.cat(samples, dim=-1)
    seq_lengths = torch.tensor(
        [s.shape[-1] for s in samples], dtype=torch.long, device=new_values.device
    )
    new_offsets = torch.zeros(
        len(samples) + 1, dtype=torch.long, device=new_values.device
    )
    torch.cumsum(seq_lengths, dim=0, out=new_offsets[1:])

    new_nt = torch.nested.nested_tensor_from_jagged(
        new_values, offsets=new_offsets, jagged_dim=2
    )

    assert new_nt.dim() == 3
    assert new_nt.offsets()[-1].item() == new_values.shape[-1]
    data["position_ids"] = new_nt

def install() -> None:
    pass
    import verl.utils.tensordict_utils as tu

    tu.maybe_fix_3d_position_ids = robust_fix_3d_position_ids

    try:
        import verl.workers.engine_workers as ew

        ew.maybe_fix_3d_position_ids = robust_fix_3d_position_ids
    except (ImportError, AttributeError):
        pass

    try:
        import verl.workers.engine.base as eb

        eb.maybe_fix_3d_position_ids = robust_fix_3d_position_ids
    except (ImportError, AttributeError):
        pass

    logger.info("installed robust_fix_3d_position_ids (verl zero-diff workaround)")

install()
