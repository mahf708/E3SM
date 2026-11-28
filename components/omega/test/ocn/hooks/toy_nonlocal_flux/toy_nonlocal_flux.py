"""Test package for omega.vmix.nonlocal_flux@1 (HookNonLocalFluxTest.cpp).

Every input enters a closed-form flux, so the test can recompute it and check
the host's gather, layout and scatter.  It claims every wet interface, also
the surface and the sea floor, where the host limiter must zero the flux.
ri_crit < 0 returns NaN, to test the error path.
"""
import numpy as np


class Toy:
    def infer(self, inputs, outputs):
        nlevp1 = int(inputs["nlevp1"][0])
        n = inputs["Ri"].size
        assert n == int(inputs["ncell"][0]) * nlevp1
        k = np.arange(n) % nlevp1               # interface index, 0 at the top
        outputs["J_T"][:] = 1.0e-4 * inputs["dTdz"] + 1.0e-9 * (k + 1)
        outputs["J_S"][:] = (1.0e-3 * inputs["dSdz"] + 1.0e-4 * inputs["drhodz"]
                             + 1.0e-8 * np.minimum(inputs["Ri"], 1000.0)  # Ri has no upper bound
                             + 1.0e-2 * inputs["surface_buoyancy_flux"])
        outputs["active"][:] = inputs["wet"]
        if inputs["ri_crit"][0] < 0:
            outputs["J_T"][:] = np.nan


def create_emulator(config):
    return Toy()
