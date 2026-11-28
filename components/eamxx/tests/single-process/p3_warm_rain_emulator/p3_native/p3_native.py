"""P3's own warm-rain formulas (EAM micro_p3.F90, iparam = 3) as a p3.warm_rain@1 package.

Run in SHADOW, its raw rates must equal the rates native P3 computes. That checks
what the contract cannot: that the host hands the hook exactly the state native
uses (contract `call.stage`). Assumes cloud and rain fractions of 1 and
inv_qc_relvar = 1 (as in the EAM standalone driver).

P3's tunables are NOT in the contract, so they come from the package option
`host`, which is a contract gap (RFC Q14). EAM and EAMxx differ even at their
defaults: EAM multiplies by a subgrid-variance factor (a gamma ratio) and uses
(30500, 3.19, -1.40); EAMxx uses no factor, (1350, 2.47, nc^-1.79), and separate qc and
qr exponents in accretion.
"""
import math
import numpy as np

QSMALL, RHO_H2O = 1.0e-14, 1000.0
CONS3 = 1.0 / (4.0 * (math.pi / 3.0) * RHO_H2O)
RELVAR = 1.0  # 1 / inv_qc_relvar
HOSTS = {  # defaults of each host (EAM namelist, EAMxx P3Runtime)
    "eam":   dict(subgrid=True,  au=(30500.0, 3.19, -1.40), ac=(117.25, 1.15, 1.15), embryo=25.0e-6, rsc=5.78),
    "eamxx": dict(subgrid=False, au=(1350.0, 2.47, -1.79),  ac=(67.0, 1.15, 1.15),   embryo=25.0e-6, rsc=5.78),
}


def subgrid(expon, on):
    return math.gamma(RELVAR + expon) / (math.gamma(RELVAR) * RELVAR ** expon) if on else 1.0


class P3Native:
    def __init__(self, host, incloud=False):
        h = HOSTS[host]
        self.incloud = incloud  # p3.warm_rain@2: inputs carry cloud/rain fractions
        self.sg = h["subgrid"]
        (self.au_c, self.au_q, self.au_n), (self.ac_c, self.ac_q, self.ac_r) = h["au"], h["ac"]
        self.embryo, self.rsc = h["embryo"], h["rsc"]

    def infer(self, inputs, outputs):
        with np.errstate(divide="ignore", invalid="ignore"):   # np.where evaluates both branches
            self._infer(inputs, outputs)

    def _infer(self, inputs, outputs):
        AU_COEFF, AU_QEXP, AU_NEXP = self.au_c, self.au_q, self.au_n
        EMBRYO = self.embryo
        qc, nc, qr, nr, rho = (inputs[k] for k in ("qc", "nc", "qr", "nr", "rho"))
        one = np.ones_like(qc)
        cl, cr = (inputs["cld_frac_l"], inputs["cld_frac_r"]) if self.incloud else (one, one)
        # in-cloud values, as P3's calculate_incloud_mixingratios (cell averages / fraction)
        qc = np.where(qc >= QSMALL, qc / cl, 0.0); nc = np.where(qc > 0, np.maximum(nc / cl, 0.0), 0.0)
        qr = np.where(qr >= QSMALL, qr / cr, 0.0); nr = np.where(qr > 0, np.maximum(nr / cr, 0.0), 0.0)
        lr = np.minimum(cl, cr)
        z = np.zeros_like(qc)
        cloud = qc >= 1.0e-8
        au = np.where(cloud, subgrid(AU_QEXP, self.sg) * AU_COEFF * np.abs(qc) ** AU_QEXP *
                      np.abs(nc * 1.0e-6 * rho) ** AU_NEXP, 0.0)
        au = np.where(cloud & (nc > 0), au, 0.0)
        nau = np.where(cloud & (qc > 0), au * nc / np.where(qc > 0, qc, 1.0), 0.0)
        au = np.where(nau == 0.0, 0.0, au)
        both = (qr >= QSMALL) & (qc >= QSMALL)
        ac = np.where(both, subgrid(self.ac_q, self.sg) * self.ac_c *
                      np.abs(qc) ** self.ac_q * np.abs(qr) ** self.ac_r, 0.0)
        nac = np.where(both, ac * nc / np.where(qc > 0, qc, 1.0), 0.0)
        ac = np.where(nac == 0.0, 0.0, ac)
        rain = qr >= QSMALL
        d2 = np.cbrt(np.where(rain, qr / (math.pi * RHO_H2O * np.where(nr > 0, nr, 1.0)), 0.0))
        dum = np.where(d2 < 280.0e-6, 1.0, 2.0 - np.exp(2300.0 * (d2 - 280.0e-6)))
        nrsc = np.where(rain, dum * self.rsc * nr * qr * rho, 0.0)
        # back to cell averages, as P3's back_to_cell_average
        outputs["qc2qr_autoconv_tend"][:] = au * cl
        outputs["qc2qr_accret_tend"][:] = ac * lr
        outputs["ncautr"][:] = au * CONS3 / EMBRYO ** 3 * lr
        outputs["nc2nr_autoconv_tend"][:] = nau * cl
        outputs["nc_accret_tend"][:] = nac * lr
        outputs["nc_selfcollect_tend"][:] = z          # iparam = 3: no droplet self-collection
        outputs["nr_selfcollect_tend"][:] = np.maximum(nrsc, 0.0) * cr
        outputs["use_cloud"][:] = 1.0
        outputs["use_rain"][:] = 1.0


def create_emulator(config):
    return P3Native(config.get("host", "eam"), config.get("incloud", "0") == "1")
