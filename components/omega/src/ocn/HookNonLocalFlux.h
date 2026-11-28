#ifndef OMEGA_HOOK_NONLOCAL_FLUX_H
#define OMEGA_HOOK_NONLOCAL_FLUX_H
//===-- ocn/HookNonLocalFlux.h - nonlocal tracer flux hook ------*- C++ -*-===//
//
/// \file
/// \brief Host adapter for the named hook omega.vmix.nonlocal_flux@1
///
/// A named hook (RFC 0001, components/emulators/hooks) lets a user-supplied
/// package provide a nonlocal vertical flux J of temperature and salinity on
/// layer interfaces, w'T' = -kappa dT/dz + J_T, as in NORi (Lee et al. 2026).
/// The contract is ocn/hooks/nonlocal_flux.yaml. This class gathers the
/// contract's inputs from device arrays into the hook's host buffers, runs
/// the package once per time step, outside any kernel, and scatters J back
/// to device arrays. HookNonLocalTracerFluxOnCell (TendencyTerms.h) adds
/// the flux divergence to the tracer tendencies.
///
/// Mode off (the default): nothing is loaded or allocated and the model is
/// unchanged. Mode shadow: J is computed and available as the fields
/// HookNonLocalFluxTemp/Salt, but is not added. Mode replace: it is added.
//
//===----------------------------------------------------------------------===//

#include "Config.h"
#include "DataTypes.h"
#include "HorzMesh.h"
#include "VertCoord.h"

#include <memory>
#include <string>

namespace e3sm::hooks {
class NamedHook;
}

namespace OMEGA {

class OceanState;

class HookNonLocalFlux {
 public:
   enum class HookMode { Off, Shadow, Replace };

   /// Nonlocal fluxes on interfaces (tracer units * m s-1, positive upward)
   /// after the host limiter: zero on the surface and sea-floor interfaces
   /// and wherever the package's mask is 0. Not allocated when the mode is
   /// off.
   Array2DReal FluxTemp;
   Array2DReal FluxSalt;

   /// Smoothed gradient Richardson number of the state update() was given,
   /// computed here with VertMix's kernels (not VertMix's own array, which
   /// dates from the last implicit-mixing call). Not allocated when off.
   Array2DReal GradRichNumSmoothed;

   /// The site and version this adapter was written for
   static constexpr const char *SiteKey = "omega.vmix.nonlocal_flux@1";

   /// Throws std::runtime_error unless ContractKey is SiteKey
   static void requireSite(const std::string &ContractKey);

   I8 NCalls     = 0; ///< number of calls of the package
   I8 NNoSfcFlux = 0; ///< calls of update() without a surface buoyancy flux
   I8 NFallbacks = 0; ///< calls rejected by the runtime's checks (J = 0)
   I8 NLimited   = 0; ///< package fluxes zeroed by the host limiter

   HookNonLocalFlux();
   ~HookNonLocalFlux();

   /// Reads the group Hooks:NonLocalFlux of the Omega config (Mode, Package,
   /// OnError, Contract, PythonPath). A missing group means mode off.
   void init(Config *OmegaConfig, const HorzMesh *Mesh,
             const VertCoord *VCoord);

   /// Sets the hook up directly. An empty Contract means the in-tree one.
   void init(const std::string &Mode, const std::string &Package,
             const std::string &OnError, const std::string &Contract,
             const std::string &PythonPath, const HorzMesh *Mesh,
             const VertCoord *VCoord);

   bool active() const { return Mode != HookMode::Off; }
   bool replace() const { return Mode == HookMode::Replace; }

   /// Site, version, mode, package and its checksum, for logs and metadata
   std::string provenance() const;

   /// Computes FluxTemp and FluxSalt from the state at VelTimeLevel and its
   /// tracers. N2 is Eos's (the caller has just run AuxState->computeAll on
   /// this state). The Richardson number is computed here from this state.
   /// The surface buoyancy flux is KPPMix's if KPPFieldsCurrent says KPP
   /// computed it for this state; otherwise 0 is sent and NNoSfcFlux counts
   /// the call. Does nothing when the mode is off.
   void update(const OceanState *State, const Array3DReal &TracerArray,
               int VelTimeLevel, bool KPPFieldsCurrent);

   /// Gather, run the package, limit and scatter. Interface arrays have
   /// NVertLayersP1 levels. SfcBuoyFluxDown is positive into the ocean, as
   /// in KPPMix; an unallocated array means no surface flux.
   void compute(const Array2DReal &Temp, const Array2DReal &Salt,
                const Array2DReal &BruntVaisalaFreqSq,
                const Array2DReal &GradRichNum,
                const Array1DReal &SfcBuoyFluxDown, Real RiCrit);

 private:
   HookMode Mode           = HookMode::Off;
   const HorzMesh *Mesh    = nullptr;
   const VertCoord *VCoord = nullptr;
   std::unique_ptr<e3sm::hooks::NamedHook> Hook;
   Array2DReal GradRichNumWork; ///< unsmoothed Ri (work array)
   Array2DReal TangVelWork;     ///< tangential velocity (work array)

   void defineFields();
};

} // namespace OMEGA
#endif
