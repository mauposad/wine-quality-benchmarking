"""Resource limits shared by every module.

On a 16-core laptop, unbounded TensorFlow and scikit-learn thread pools reached 170+
threads, and ``n_jobs=-1`` in the process-based helpers starts one worker per core.
Everything here is capped by ``WINEBENCH_JOBS`` (default: 4, or fewer cores) so a
full run fits comfortably inside a few GB of RAM.
"""

from __future__ import annotations

import os

N_JOBS = max(1, int(os.environ.get("WINEBENCH_JOBS", min(4, os.cpu_count() or 1))))

_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "TF_NUM_INTRAOP_THREADS")


def limit_threads() -> None:
    """Cap native thread pools. Call before numpy / sklearn / tensorflow are imported."""
    for var in _THREAD_VARS:
        os.environ.setdefault(var, str(N_JOBS))
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def configure_tensorflow(tf) -> None:
    """Apply the same cap to TensorFlow's own pools (only possible before first use)."""
    try:
        tf.config.threading.set_intra_op_parallelism_threads(N_JOBS)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:  # TF already initialised in this process: keep its settings
        pass
