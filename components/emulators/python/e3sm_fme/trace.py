"""Record what each fme network step reads and writes, identically inside E3SM and in fme's own coupled inference.

Both hosts end up calling ``fme.ace.stepper.single_module.Stepper.step``; ``install`` wraps that method, so the two
recordings are of the same thing and can be compared field by field (``tools/compare_traces.py``). Each step writes
``<dir>/<atm|ocn>.<index>.npz`` with ``in.<name>`` (the network's input), ``next.<name>`` (next-step data given to the
corrector) and ``out.<name>``, all float32 on the grid.

Inside E3SM set ``E3SM_FME_TRACE_DIR`` (and optionally ``E3SM_FME_TRACE_STEPS``, a limit per model) in the run's
environment; the adapters call ``install_from_environment``. For native fme use ``tools/trace_native.py``.
"""

from __future__ import annotations

import os

import numpy as np

_installed = False


def install(directory: str, max_steps: int = 0) -> None:
    global _installed
    if _installed:
        return
    _installed = True
    from fme.ace.stepper.single_module import Stepper

    os.makedirs(directory, exist_ok=True)
    original = Stepper.step
    counts = {"atm": 0, "ocn": 0}

    def host(a):
        a = a.detach().cpu().numpy()
        return a.reshape(a.shape[-2:]).copy()

    def step(self, args, *rest, **kw):
        role = "ocn" if "sst" in self._step_obj.output_names else "atm"
        k = counts[role]
        counts[role] += 1
        record = None
        if not max_steps or k < max_steps:
            record = {f"in.{n}": host(v) for n, v in args.input.items()}
            record |= {f"next.{n}": host(v) for n, v in args.next_step_input_data.items()}
        result = original(self, args, *rest, **kw)
        if record is not None:
            record |= {f"out.{n}": host(v) for n, v in result.output.items()}
            np.savez(os.path.join(directory, f"{role}.{k:05d}.npz"), **record)
        return result

    Stepper.step = step


def install_from_environment() -> None:
    directory = os.environ.get("E3SM_FME_TRACE_DIR")
    if directory:
        install(directory, int(os.environ.get("E3SM_FME_TRACE_STEPS", "0")))
