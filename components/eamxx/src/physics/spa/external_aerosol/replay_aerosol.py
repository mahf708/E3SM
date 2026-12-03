"""Record the five aerosol fields of one run and replay them in another.

This checks the external_aerosol interface by itself. mode "record" (with
observe_feedback: true, placed after SPA) saves what SPA gave P3 and RRTMGP. mode
"replay" (in place of SPA) returns exactly that, so every host field must match the
SPA run bit for bit. mode "constant" returns spatially uniform values.
"""

import numpy as np
from mpi4py import MPI

FIELDS = ("nccn", "aero_tau_sw", "aero_ssa_sw", "aero_g_sw", "aero_tau_lw")


class Replay:
    def __init__(self, context, options):
        self.mode = options.get("mode", "replay")
        self.prefix = options.get("prefix", "spa_record")
        self.values = {f: float(options.get(f, 0.0)) for f in FIELDS}
        self.rank = MPI.Comm.f2py(context["communicator"]).rank
        self.n = 0

    def step(self, timestamp, dt, fields):
        path = f"{self.prefix}.{self.n:05d}.r{self.rank}.npz"
        self.n += 1
        if self.mode == "record":
            np.savez(path, **{f: np.array(fields[f]) for f in FIELDS})
        elif self.mode == "replay":
            with np.load(path) as d:
                for f in FIELDS:
                    fields[f][...] = d[f]
        elif self.mode == "constant":
            for f in FIELDS:
                fields[f][...] = self.values[f]
        else:
            raise ValueError(f"Unknown mode {self.mode}")


def create_provider(context, options):
    return Replay(context, dict(options))
