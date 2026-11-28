"""Toy package for the illustrative rrtmgp.gas_optics_lw@1 contract: physically meaningless,
only exercises the shapes (arrays arrive shaped by their dims)."""
import numpy as np

NGPT_WEIGHTS = None


class Toy:
    def infer(self, inputs, outputs):
        p, t, tl, ts, q = (inputs[k] for k in ("p_lay", "t_lay", "t_lev", "t_sfc", "vmr_h2o"))
        ngpt = outputs["tau"].shape[2]
        g = np.linspace(0.1, 1.0, ngpt)
        sigma = 5.670374419e-8
        outputs["tau"][...] = (q * p / 1.0e5)[:, :, None] * g
        outputs["lay_src"][...] = (sigma * t ** 4 / np.pi)[:, :, None] * g / g.sum()
        outputs["lev_src"][...] = (sigma * tl ** 4 / np.pi)[:, :, None] * g / g.sum()
        outputs["sfc_src"][...] = (sigma * ts ** 4 / np.pi)[:, None] * g / g.sum()
        outputs["ok"][...] = (ts > 200.0).astype(np.float64)


def create_emulator(config):
    return Toy()
