#ifndef EAMXX_AEROCOMCLD_DIAG_UTIL
#define EAMXX_AEROCOMCLD_DIAG_UTIL

#include <ekat_units.hpp>

#include <string>
#include <vector>

namespace scream {

// A quantity computed by the AeroComCld diag. Each quantity is one output of
// the diag, named AeroComCld<Top|Bot>_<name> (see aerocom_cld_output_name).
// Except for the cloud fractions, outputs are sums over layers weighted by
// cloud fraction, not in-cloud values: dividing an output by the output of
// its 'weight' quantity gives the in-cloud value.
struct AeroComCldQuantity {
  std::string        name;
  ekat::units::Units units;
  std::string        description;
  std::string        weight; // Empty for the cloud fractions
};

// The quantities computed by AeroComCld, in the order of its outputs
inline std::vector<AeroComCldQuantity> aerocom_cld_quantities () {
  using namespace ekat::units;
  using namespace ekat::prefixes;
  return {
    {"T_mid",         K,         "temperature",                        "cldfrac_tot"},
    {"p_mid",         Pa,        "pressure",                           "cldfrac_tot"},
    {"cldfrac_ice",   none,      "ice cloud fraction",                 ""           },
    {"cldfrac_liq",   none,      "liquid cloud fraction",              ""           },
    {"cdnc",          1/(m*m*m), "cloud droplet number concentration", "cldfrac_liq"},
    {"eff_radius_qc", micro*m,   "cloud droplet effective radius",     "cldfrac_liq"},
    {"eff_radius_qi", micro*m,   "ice effective radius",               "cldfrac_ice"},
    {"cldfrac_tot",   none,      "cloud fraction",                     ""           },
    {"nc",            1/kg,      "cloud droplet number mixing ratio",  "cldfrac_liq"},
    {"ni",            1/kg,      "ice number mixing ratio",            "cldfrac_ice"},
  };
}

// The name of the output of AeroComCld of kind topbot (Top or Bot) for quantity q
inline std::string aerocom_cld_output_name (const std::string& topbot,
                                            const std::string& q) {
  return "AeroComCld" + topbot + "_" + q;
}

constexpr double q_thresh_set() {
  // The total q is checked at the outset of the aerocom_cld routine
  // to determine whether or not there is any cloud. This function sets
  // the arbitrary q threshold to be used.
  return 0.0;
}

constexpr double cldfrac_tot_thresh_set() {
  // The total cldfrac is checked at the outset of the aerocom_cld routine
  // to determine whether or not there is any cloud. This function sets
  // the arbitrary cldfrac threshold to be used, which is slightly more than
  // 0.0 to guard against potential issues near zero.
  return 0.001;
}

}  // namespace scream

#endif  // EAMXX_AEROCOMCLD_DIAG_UTIL
