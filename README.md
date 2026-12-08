# On-policy distillation for embodied agents

Core implementation from the training source associated with the selected OPD checkpoint. This replaces the earlier episode-replay excerpt.

## Contents

- `vla_opd_core/agent_loop/libero_pro.py`: online interaction with the environment, append-only multimodal trajectories, tool calls, and assistant-token loss masks.
- `vla_opd_core/env_service/`: environment interface, simulator client/server bridge, and a lightweight stub.
- `vla_opd_core/datasets/task_spec.py`: task descriptors consumed by the agent loop.
- `vla_opd_core/patches/`: position-ID and sequence-parallel metric compatibility fixes.
- `patches/verl-memory.patch`: memory-efficient top-k log-probability autograd implementation used by the training source.
- `configs/agent_loops.yaml`: verl AgentLoop registration.
- `runtime/`: patch loading in worker processes, excluding Ray control-plane services.

## Dependencies and integration

Use Python 3.12. `bash scripts/fetch_dependencies.sh` checks out the pinned verl, RPent and LIBERO dependencies and applies the verl patch. Their upstream licenses remain applicable. `requirements.txt` records the core training-side package versions; CUDA and FlashAttention builds must match the target machine. Install the patched verl checkout with `pip install --no-deps -e deps/verl` after preparing that environment.

The simulator runs in a separate RPent environment. Follow the pinned RPent checkout's LIBERO installation instructions; configure `VLA_OPD_RPENT`, `VLA_OPD_RPENT_VENV`, the simulator assets, and the VLA/SAM3 service endpoints for your machine.

Add the repository root, `deps/verl`, and `runtime/startup` to `PYTHONPATH`. Set `VLA_OPD_FIX_POSITION_IDS=1`, point verl's `actor_rollout_ref.rollout.agent.agent_loop_config_path` to `configs/agent_loops.yaml`, and use the `libero_pro` agent name in dataset rows. Supply the dataset, models and training configuration separately.

This is a core-code release, not a complete experiment bundle. It does not include training logs, dataset manifests, memory corpora, model weights, or the original experiment configuration. No end-to-end training rerun is claimed for this release.
