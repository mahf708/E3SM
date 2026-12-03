#pragma once

#include "share/atm_process/atmosphere_process.hpp"

namespace scream
{

class ExternalAerosolProcess final : public AtmosphereProcess
{
public:
  ExternalAerosolProcess(const ekat::Comm &comm, const ekat::ParameterList &params)
   : AtmosphereProcess(comm, params)
  {
  }
  AtmosphereProcessType
  type() const override
  {
    return AtmosphereProcessType::Physics;
  }
  std::string
  name() const override
  {
    return "external_aerosol";
  }
  void create_requests() override;
  void initialize_impl(RunType) override;
  void run_impl(double dt) override;
  void
  finalize_impl() override
  {
    exchange.reset();
  }

private:
  std::any exchange;
};

} // namespace scream
