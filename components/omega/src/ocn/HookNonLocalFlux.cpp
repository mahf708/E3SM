//===-- ocn/HookNonLocalFlux.cpp - nonlocal tracer flux hook ----*- C++ -*-===//
//
// Host adapter for the named hook omega.vmix.nonlocal_flux@1: config, gather
// from device to the hook's host buffers, limiter, scatter back to device.
//
//===----------------------------------------------------------------------===//

#include "HookNonLocalFlux.h"
#include "Eos.h"
#include "Error.h"
#include "Field.h"
#include "GlobalConstants.h"
#include "KPPMix.h"
#include "Logging.h"
#include "OceanState.h"
#include "OmegaKokkos.h"
#include "Pacer.h"
#include "Tracers.h"
#include "VertMix.h"

#include <stdexcept>

#ifdef OMEGA_ENABLE_HOOKS
#include "named_hook.hpp"
#else
// Complete the type for std::unique_ptr; the pointer stays null
namespace e3sm::hooks {
class NamedHook {};
} // namespace e3sm::hooks
#endif

namespace OMEGA {

HookNonLocalFlux::HookNonLocalFlux()  = default;
HookNonLocalFlux::~HookNonLocalFlux() = default;

//------------------------------------------------------------------------------
// Map the Omega config onto the keys every host adapter shares
void HookNonLocalFlux::init(Config *OmegaConfig, const HorzMesh *InMesh,
                            const VertCoord *InVCoord) {
   std::string ModeStr = "off";
   std::string Package, Contract, PythonPath;
   std::string OnError = "auto"; // abort in replace, native in shadow

   Config HooksConfig("Hooks");
   Config SiteConfig("NonLocalFlux");
   if (OmegaConfig->existsGroup("Hooks") &&
       OmegaConfig->get(HooksConfig).isSuccess() &&
       HooksConfig.existsGroup("NonLocalFlux") &&
       HooksConfig.get(SiteConfig).isSuccess()) {
      // every key is optional
      Error Err;
      if (SiteConfig.existsVar("Mode"))
         Err += SiteConfig.get("Mode", ModeStr);
      if (SiteConfig.existsVar("Package"))
         Err += SiteConfig.get("Package", Package);
      if (SiteConfig.existsVar("OnError"))
         Err += SiteConfig.get("OnError", OnError);
      if (SiteConfig.existsVar("Contract"))
         Err += SiteConfig.get("Contract", Contract);
      if (SiteConfig.existsVar("PythonPath"))
         Err += SiteConfig.get("PythonPath", PythonPath);
      CHECK_ERROR_ABORT(Err,
                        "HookNonLocalFlux: cannot read Hooks:NonLocalFlux");
   }
   // an unquoted off is a boolean to YAML 1.1 tools that rewrite the config
   if (ModeStr == "false")
      ModeStr = "off";

   init(ModeStr, Package, OnError, Contract, PythonPath, InMesh, InVCoord);
}

//------------------------------------------------------------------------------
void HookNonLocalFlux::init(const std::string &ModeStr,
                            const std::string &Package,
                            const std::string &OnError,
                            const std::string &Contract,
                            const std::string &PythonPath,
                            const HorzMesh *InMesh, const VertCoord *InVCoord) {
   Mesh   = InMesh;
   VCoord = InVCoord;
   Hook.reset();
   FluxTemp            = Array2DReal();
   FluxSalt            = Array2DReal();
   GradRichNumSmoothed = Array2DReal();
   GradRichNumWork     = Array2DReal();
   TangVelWork         = Array2DReal();
   NCalls = NNoSfcFlux = NFallbacks = NLimited = 0;

   if (ModeStr == "off") {
      Mode = HookMode::Off;
      return;
   }
   if (ModeStr != "shadow" && ModeStr != "replace")
      ABORT_ERROR("HookNonLocalFlux: Mode '{}' is not off, shadow or replace",
                  ModeStr);

#ifdef OMEGA_ENABLE_HOOKS
   const std::string ContractPath =
       Contract.empty()
           ? std::string(OMEGA_HOOKS_CONTRACT_DIR) + "/nonlocal_flux.yaml"
           : Contract;
   try {
      // The gather and the commit below are written for one site and one
      // version; a contract file for anything else must not get this far.
      e3sm::hooks::HookOptions Opts{ModeStr, Package, OnError, PythonPath};
      Opts.expect = "omega.vmix.nonlocal_flux@1";
      Hook = std::make_unique<e3sm::hooks::NamedHook>(ContractPath, Opts);
      requireSite(Hook->contract().key()); // (redundant with expect; keeps the adapter's message)
   } catch (const std::exception &Ex) {
      ABORT_ERROR("HookNonLocalFlux: {}", Ex.what());
   }
   Mode = ModeStr == "shadow" ? HookMode::Shadow : HookMode::Replace;

   FluxTemp = Array2DReal("HookNonLocalFluxTemp", Mesh->NCellsSize,
                          VCoord->NVertLayersP1);
   FluxSalt = Array2DReal("HookNonLocalFluxSalt", Mesh->NCellsSize,
                          VCoord->NVertLayersP1);
   GradRichNumSmoothed = Array2DReal("HookGradRichNumSmoothed",
                                     Mesh->NCellsSize, VCoord->NVertLayersP1);
   GradRichNumWork     = Array2DReal("HookGradRichNumWork", Mesh->NCellsSize,
                                     VCoord->NVertLayersP1);
   TangVelWork =
       Array2DReal("HookTangVelWork", Mesh->NEdgesSize, VCoord->NVertLayers);
   defineFields();
   LOG_INFO("HookNonLocalFlux: {}", provenance());
#else
   ABORT_ERROR("HookNonLocalFlux: Mode is '{}' but Omega was built without "
               "OMEGA_ENABLE_HOOKS",
               ModeStr);
#endif
}

//------------------------------------------------------------------------------
void HookNonLocalFlux::requireSite(const std::string &ContractKey) {
   if (ContractKey != SiteKey)
      throw std::runtime_error("contract is for " + ContractKey +
                               " but this adapter implements " + SiteKey);
}

//------------------------------------------------------------------------------
std::string HookNonLocalFlux::provenance() const {
#ifdef OMEGA_ENABLE_HOOKS
   if (Hook)
      return Hook->provenance();
#endif
   return "omega.vmix.nonlocal_flux@1 mode=off";
}

//------------------------------------------------------------------------------
// Make the fluxes available to IOStreams (the shadow-mode diagnostics)
void HookNonLocalFlux::defineFields() {
   const std::vector<std::string> DimNames = {"NCells", "NVertLayersP1"};
   const std::string Names[2]              = {"HookNonLocalFluxTemp",
                                              "HookNonLocalFluxSalt"};
   const std::string LongNames[2]          = {
       "Nonlocal temperature flux from hook omega.vmix.nonlocal_flux",
       "Nonlocal salinity flux from hook omega.vmix.nonlocal_flux"};
   const std::string Units[2]      = {"degC m s-1", "g kg-1 m s-1"};
   const Array2DReal *FluxArray[2] = {&FluxTemp, &FluxSalt};

   for (int I = 0; I < 2; ++I) {
      if (Field::exists(Names[I]))
         Field::destroy(Names[I]);
      auto FluxField = Field::create(Names[I], LongNames[I], Units[I], "",
                                     -9.99E+10, 9.99E+10, 2, DimNames);
      FluxField->attachData<Array2DReal>(*FluxArray[I], false);
      FluxField->addMetadata("_FillValue", FillValueReal);
      FluxField->addMetadata("hook", provenance());
   }
}

//------------------------------------------------------------------------------
void HookNonLocalFlux::update(const OceanState *State,
                              const Array3DReal &TracerArray, int VelTimeLevel,
                              bool KPPFieldsCurrent) {
   if (!active())
      return;

   const Eos *EqState  = Eos::getInstance();
   const VertMix *VMix = VertMix::getInstance();
   OMEGA_REQUIRE(State && EqState && VMix,
                 "HookNonLocalFlux needs OceanState, Eos and VertMix");

   // Richardson number of this state. VertMix's own GradRichNumSmoothed is
   // not used: it is computed inside the implicit-mixing call, so here it
   // would be that of the pre-mixing state of the previous step (and not
   // computed at all on the first step, or with implicit mixing off).
   Pacer::start("Hook:NonLocalFlux:richardson", 2);
   VMix->computeGradRichNumSmoothed(State->getNormalVelocity(VelTimeLevel),
                                    EqState->BruntVaisalaFreqSq, TangVelWork,
                                    GradRichNumWork, GradRichNumSmoothed);
   Pacer::stop("Hook:NonLocalFlux:richardson", 2);

   // KPP owns the only surface buoyancy flux Omega computes, and computes
   // it only when it is enabled and a vertical-mixing tendency is on. If it
   // did not compute it for this state, the array is stale or was never
   // filled: send 0 (the contract says so) and count the call.
   Array1DReal SfcBuoyFluxDown;
   const KPPMix *KPP = KPPMix::getInstance();
   if (KPPFieldsCurrent && KPP && KPP->Enabled) {
      SfcBuoyFluxDown = KPP->SurfaceBuoyancyFlux;
   } else {
      if (NNoSfcFlux == 0)
         LOG_WARN("HookNonLocalFlux: KPP did not compute a surface buoyancy "
                  "flux for this step; the package gets 0");
      ++NNoSfcFlux;
   }

   const Array2DReal Temp = Kokkos::subview(TracerArray, Tracers::IndxTemp,
                                            Kokkos::ALL, Kokkos::ALL);
   const Array2DReal Salt = Kokkos::subview(TracerArray, Tracers::IndxSalt,
                                            Kokkos::ALL, Kokkos::ALL);

   compute(Temp, Salt, EqState->BruntVaisalaFreqSq, GradRichNumSmoothed,
           SfcBuoyFluxDown, VMix->ComputeVertMixShear.ShearRiCrit);
}

//------------------------------------------------------------------------------
void HookNonLocalFlux::compute(const Array2DReal &Temp, const Array2DReal &Salt,
                               const Array2DReal &BruntVaisalaFreqSq,
                               const Array2DReal &GradRichNum,
                               const Array1DReal &SfcBuoyFluxDown,
                               Real RiCrit) {
   if (!active())
      return;

#ifdef OMEGA_ENABLE_HOOKS
   const I4 NCells = Mesh->NCellsAll;
   const I4 NLevP1 = VCoord->NVertLayersP1;
   const I8 NPts   = static_cast<I8>(NCells) * NLevP1;

   // Gather: device -> host mirrors -> the hook's flat buffers, laid out as
   // the contract says: point = ICell * NLevP1 + K, K = 0 at the top
   Pacer::start("Hook:NonLocalFlux:gather", 2);
   const auto TempH       = createHostMirrorCopy(Temp);
   const auto SaltH       = createHostMirrorCopy(Salt);
   const auto N2H         = createHostMirrorCopy(BruntVaisalaFreqSq);
   const auto RiH         = createHostMirrorCopy(GradRichNum);
   const auto ZMidH       = createHostMirrorCopy(VCoord->GeomZMid);
   const bool HaveSfcFlux = SfcBuoyFluxDown.data() != nullptr;
   HostArray1DReal SfcH;
   if (HaveSfcFlux)
      SfcH = createHostMirrorCopy(SfcBuoyFluxDown);
   const auto &KMinH = VCoord->MinLayerCellH;
   const auto &KMaxH = VCoord->MaxLayerCellH;

   auto DTDz   = Hook->input("dTdz", NPts);
   auto DSDz   = Hook->input("dSdz", NPts);
   auto DRhoDz = Hook->input("drhodz", NPts);
   auto Ri     = Hook->input("Ri", NPts);
   auto SfcB   = Hook->input("surface_buoyancy_flux", NPts);
   auto Wet    = Hook->input("wet", NPts);

   for (I4 ICell = 0; ICell < NCells; ++ICell) {
      const I4 KMin = KMinH(ICell);
      const I4 KMax = KMaxH(ICell);
      // the contract's flux is positive upward; KPP's is positive downward
      const double SfcUp =
          HaveSfcFlux ? -static_cast<double>(SfcH(ICell)) : 0.0;
      for (I4 K = 0; K < NLevP1; ++K) {
         const I8 P       = static_cast<I8>(ICell) * NLevP1 + K;
         const bool IsWet = KMax >= KMin && K >= KMin && K <= KMax + 1;
         DTDz[P] = DSDz[P] = DRhoDz[P] = Ri[P] = 0.0;
         SfcB[P]                               = SfcUp;
         Wet[P]                                = IsWet ? 1.0 : 0.0;
         if (!IsWet)
            continue;
         Ri[P] = RiH(ICell, K);
         if (K > KMin && K <= KMax) { // interface between layers K-1 and K
            const double Dz = ZMidH(ICell, K - 1) - ZMidH(ICell, K);
            DTDz[P]         = (TempH(ICell, K - 1) - TempH(ICell, K)) / Dz;
            DSDz[P]         = (SaltH(ICell, K - 1) - SaltH(ICell, K)) / Dz;
            DRhoDz[P]       = -RhoSw / Gravity * N2H(ICell, K);
         }
      }
   }
   Hook->set_param("ncell", NCells);
   Hook->set_param("nlevp1", NLevP1);
   Hook->set_param("ri_crit", RiCrit);
   Pacer::stop("Hook:NonLocalFlux:gather", 2);

   // Run the package. A failed check either aborts here or, with
   // OnError = native, returns false: then there is no nonlocal flux.
   Pacer::start("Hook:NonLocalFlux:run", 2);
   bool Usable = false;
   try {
      Usable = Hook->run(NPts);
   } catch (const std::exception &Ex) {
      ABORT_ERROR("HookNonLocalFlux: {}", Ex.what());
   }
   Pacer::stop("Hook:NonLocalFlux:run", 2);
   ++NCalls;
   if (!Usable)
      ++NFallbacks;

   // Limit and scatter. The limiter is the host's and does not trust the
   // package: no flux through the surface or the sea floor, none outside the
   // column, none where the mask is 0. The flux divergence then conserves
   // the column integral whatever the package returned.
   Pacer::start("Hook:NonLocalFlux:scatter", 2);
   HostArray2DReal FluxTempH("HookNonLocalFluxTempH", Mesh->NCellsSize, NLevP1);
   HostArray2DReal FluxSaltH("HookNonLocalFluxSaltH", Mesh->NCellsSize, NLevP1);
   if (Usable && NPts > 0) {
      const auto JT     = Hook->output("J_T");
      const auto JS     = Hook->output("J_S");
      const auto Active = Hook->output("active");
      for (I4 ICell = 0; ICell < NCells; ++ICell) {
         const I4 KMin = KMinH(ICell);
         const I4 KMax = KMaxH(ICell);
         for (I4 K = 0; K < NLevP1; ++K) {
            const I8 P = static_cast<I8>(ICell) * NLevP1 + K;
            if (Active[P] == 0.0)
               continue;
            if (K > KMin && K <= KMax) {
               FluxTempH(ICell, K) = static_cast<Real>(JT[P]);
               FluxSaltH(ICell, K) = static_cast<Real>(JS[P]);
            } else if (JT[P] != 0.0 || JS[P] != 0.0) {
               ++NLimited;
            }
         }
      }
   }
   deepCopy(FluxTemp, FluxTempH);
   deepCopy(FluxSalt, FluxSaltH);
   Pacer::stop("Hook:NonLocalFlux:scatter", 2);
#endif
}

} // namespace OMEGA
