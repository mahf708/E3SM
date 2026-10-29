#ifndef EAMXX_AEROCOMCLD_DIAG
#define EAMXX_AEROCOMCLD_DIAG

#include "share/diagnostics/abstract_diagnostic.hpp"

namespace scream {

/*
 * This diagnostic will compute the AeroCom diagnostics, at cloud top or at
 * cloud bottom. It has one output per quantity in aerocom_cld_quantities(),
 * named AeroComCld<Top|Bot>_<quantity>.
 */

class AeroComCld : public AbstractDiagnostic {
 public:
  // Constructors
  AeroComCld(const ekat::Comm &comm,
             const ekat::ParameterList &params,
             const std::shared_ptr<const AbstractGrid>& grid);

  // The name of the diagnostic CLASS (not the computed field)
  std::string name() const override { return "AeroComCld"; }

 protected:
#ifdef KOKKOS_ENABLE_CUDA
 public:
#endif
  void compute_impl() override;

  // Bot or Top
  std::string m_topbot;

  // The outputs, by quantity name
  std::map<std::string, Field> m_out;
};

}  // namespace scream

#endif  // EAMXX_AEROCOMCLD_DIAG
