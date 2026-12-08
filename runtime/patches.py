"""Install the position-ID and empty-shard compatibility patches."""
import os

if os.environ.get("VLA_OPD_FIX_POSITION_IDS", "1") == "1":
    try:
        import importlib.util

        if importlib.util.find_spec("verl") is None:
            pass  # RPent venv -- nothing to patch.
        else:
            # Each module auto-installs on import.
            import vla_opd_core.patches.fix_position_ids  # noqa: F401
            import vla_opd_core.patches.fix_empty_shard_metrics  # noqa: F401

            print(f"[FIX] verl patches active in pid {os.getpid()}", flush=True)
    except Exception as exc:
        print(f"[FIX] skip: {type(exc).__name__}: {exc}", flush=True)
