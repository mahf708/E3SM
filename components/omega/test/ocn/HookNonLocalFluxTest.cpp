//===-- Test driver for the nonlocal tracer flux hook -----------*- C++ -*-===/
//
/// \file
/// \brief Tests the named hook omega.vmix.nonlocal_flux in each mode
///
/// off:     nothing is allocated and the tracer tendencies are unchanged. A
///          hash of the tendencies is printed, to compare with a build
///          without OMEGA_ENABLE_HOOKS, where only this part runs.
/// shadow:  the tendencies are bit-for-bit those of off; the fluxes are
///          those of the test package, limited by the host.
/// replace: the tendencies of T and S change by exactly the flux divergence,
///          whose column sum is zero to round-off.
/// A package that returns NaN, with OnError = native: no flux, tendencies
/// bit-for-bit those of off.
//
//===-----------------------------------------------------------------------===/

#include "HookNonLocalFlux.h"
#include "AuxiliaryState.h"
#include "Config.h"
#include "DataTypes.h"
#include "Decomp.h"
#include "Dimension.h"
#include "Eos.h"
#include "Field.h"
#include "Forcing.h"
#include "Frazil.h"
#include "GlobalConstants.h"
#include "Halo.h"
#include "HorzMesh.h"
#include "IO.h"
#include "IOStream.h"
#include "KPPMix.h"
#include "Logging.h"
#include "MachEnv.h"
#include "OceanState.h"
#include "OceanTestCommon.h"
#include "OmegaKokkos.h"
#include "PGrad.h"
#include "Pacer.h"
#include "Tendencies.h"
#include "TimeStepper.h"
#include "Tracers.h"
#include "VertAdv.h"
#include "VertCoord.h"
#include "VertMix.h"
#include "mpi.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

using namespace OMEGA;

constexpr Geometry Geom   = Geometry::Spherical;
constexpr Real TestRiCrit = 0.25;

// Layer K of the test columns sits at this height (m)
static Real testZMid(I4 K) { return -10._Real * (K + 0.5_Real); }

static bool sameBits(Real A, Real B) {
   return std::memcmp(&A, &B, sizeof(Real)) == 0;
}

// Host copies that stay as they are. createHostMirrorCopy returns the array
// itself when the device is the host, which then changes with the model.
static HostArray2DReal snapshot(const Array2DReal &A) {
   HostArray2DReal Copy("Snapshot2D", A.extent(0), A.extent(1));
   deepCopy(Copy, A);
   return Copy;
}
static HostArray3DReal snapshot(const Array3DReal &A) {
   HostArray3DReal Copy("Snapshot3D", A.extent(0), A.extent(1), A.extent(2));
   deepCopy(Copy, A);
   return Copy;
}

//------------------------------------------------------------------------------
// Inputs of the hook that the test controls
struct TestFields {
   Array2DReal N2;          ///< Brunt-Vaisala frequency squared on interfaces
   Array2DReal Ri;          ///< Richardson number on interfaces
   Array1DReal SfcBuoyDown; ///< surface buoyancy flux, positive downward
   HostArray2DReal N2H;
   HostArray2DReal RiH;
   HostArray1DReal SfcBuoyDownH;
};

//------------------------------------------------------------------------------
int initHookTest(const std::string &MeshFile) {
   int Err = 0;

   MachEnv::init(MPI_COMM_WORLD);
   MachEnv *DefEnv  = MachEnv::getDefault();
   MPI_Comm DefComm = DefEnv->getComm();

   initLogging(DefEnv);

   Config("Omega");
   Config::readAll("omega.yml");

   Config *OmegaConfig = Config::getOmegaConfig();
   Config TimeIntConfig("TimeIntegration");
   OmegaConfig->get(TimeIntConfig);
   TimeIntConfig.set("TimeStepper", std::string("RungeKutta4"));

   TimeStepper::init1();
   TimeStepper *DefStepper = TimeStepper::getDefault();
   Clock *ModelClock       = DefStepper->getClock();

   IO::init(DefComm);
   Decomp::init(MeshFile);
   Field::init(ModelClock);
   IOStream::init(ModelClock);

   if (Halo::init() != 0) {
      Err++;
      LOG_ERROR("HookNonLocalFluxTest: error initializing default halo");
   }

   HorzMesh::init(ModelClock);
   VertCoord::init();
   VertCoord::getDefault()->initSurfacePressure(Halo::getDefault());

   Tracers::init();
   Frazil::init();
   VertAdv::init();
   PressureGrad::init();
   Eos::init();
   Forcing::init();
   VertMix::init();

   if (OceanState::init() != 0) {
      Err++;
      LOG_ERROR("HookNonLocalFluxTest: error initializing default state");
   }

   AuxiliaryState::init();
   Tendencies::init();

   return Err;
}

void finalizeHookTest() {
   Tendencies::clear();
   Forcing::clear();
   Tracers::clear();
   Frazil::clear();
   PressureGrad::clear();
   KPPMix::destroyInstance();
   VertMix::destroyInstance();
   Eos::destroyInstance();
   AuxiliaryState::clear();
   OceanState::clear();
   VertAdv::clear();
   VertCoord::clear();
   HorzMesh::clear();
   Field::clear();
   Dimension::clear();
   TimeStepper::clear();
   Halo::clear();
   Decomp::clear();
   MachEnv::removeAll();
}

//------------------------------------------------------------------------------
// A smooth horizontal state (as in TendenciesTest) with stratified T and S
int initState(TestFields &Flds) {
   int Err = 0;

   auto *Mesh   = HorzMesh::getDefault();
   auto *VCoord = VertCoord::getDefault();
   auto *State  = OceanState::getDefault();

   Array2DReal PseudoThickCell = State->getPseudoThickness(0);
   Array2DReal NormalVelEdge   = State->getNormalVelocity(0);
   Array3DReal TracerArray     = Tracers::getAll(0);

   const Real Radius = REarth;
   Err += setScalar(
       KOKKOS_LAMBDA(Real Lon, Real Lat) {
          return 2 + std::cos(Lon) * std::pow(std::cos(Lat), 4);
       },
       PseudoThickCell, Geom, Mesh, OnCell, VCoord->MinLayerCell,
       VCoord->MaxLayerCell, ExchangeHalos::Yes, SetBoundary::Yes);

   deepCopy(VCoord->SurfacePressure, 0.0_Real);
   VCoord->computePressure(PseudoThickCell, VCoord->SurfacePressure);

   Err += setScalar(
       KOKKOS_LAMBDA(Real Lon, Real Lat) {
          return 2 - std::cos(Lon) * std::pow(std::cos(Lat), 4);
       },
       TracerArray, Geom, Mesh, OnCell, VCoord->MinLayerCell,
       VCoord->MaxLayerCell, ExchangeHalos::Yes, SetBoundary::Yes);

   Err += setVectorEdge(
       KOKKOS_LAMBDA(Real(&VecField)[2], Real Lon, Real Lat) {
          VecField[0] =
              -Radius * std::pow(std::sin(Lon), 2) * std::pow(std::cos(Lat), 3);
          VecField[1] = -4 * Radius * std::sin(Lon) * std::cos(Lon) *
                        std::pow(std::cos(Lat), 3) * std::sin(Lat);
       },
       NormalVelEdge, EdgeComponent::Normal, Geom, Mesh,
       VCoord->MinLayerEdgeTop, VCoord->MaxLayerEdgeBot, ExchangeHalos::Yes,
       CartProjection::No, SetBoundary::Yes);

   // Stratify T and S and build N2, Ri and the surface buoyancy flux. The
   // Richardson number crosses the critical value 12 interfaces below the
   // surface, which is where a NORi-like package puts its window.
   const I4 NCellsSize = Mesh->NCellsSize;
   const I4 NLevP1     = VCoord->NVertLayersP1;
   auto TracerH        = createHostMirrorCopy(TracerArray);
   Flds.N2H            = HostArray2DReal("TestN2H", NCellsSize, NLevP1);
   Flds.RiH            = HostArray2DReal("TestRiH", NCellsSize, NLevP1);
   Flds.SfcBuoyDownH   = HostArray1DReal("TestSfcBuoyDownH", NCellsSize);
   for (I4 ICell = 0; ICell < Mesh->NCellsAll; ++ICell) {
      const I4 KMin = VCoord->MinLayerCellH(ICell);
      const I4 KMax = VCoord->MaxLayerCellH(ICell);
      for (I4 K = KMin; K <= KMax; ++K) {
         const Real Depth = K - KMin;
         TracerH(Tracers::IndxTemp, ICell, K) +=
             16._Real - 0.04_Real * Depth * (1._Real + 0.1_Real * std::sin(K));
         TracerH(Tracers::IndxSalt, ICell, K) += 33._Real + 0.002_Real * Depth;
      }
      for (I4 K = 0; K < NLevP1; ++K) {
         Flds.N2H(ICell, K) = 1.e-5_Real * (1._Real + 0.1_Real * K);
         Flds.RiH(ICell, K) = (K - KMin < 12) ? 0.1_Real : 10._Real + K;
      }
      Flds.SfcBuoyDownH(ICell) =
          -1.e-7_Real * (1._Real + 0.01_Real * (ICell % 7));
   }
   deepCopy(TracerArray, TracerH);
   Flds.N2          = Array2DReal("TestN2", NCellsSize, NLevP1);
   Flds.Ri          = Array2DReal("TestRi", NCellsSize, NLevP1);
   Flds.SfcBuoyDown = Array1DReal("TestSfcBuoyDown", NCellsSize);
   deepCopy(Flds.N2, Flds.N2H);
   deepCopy(Flds.Ri, Flds.RiH);
   deepCopy(Flds.SfcBuoyDown, Flds.SfcBuoyDownH);

   return Err;
}

// The geometric height is diagnosed by the model; pin it for the test
void setZMid() {
   auto *Mesh   = HorzMesh::getDefault();
   auto *VCoord = VertCoord::getDefault();
   HostArray2DReal ZMidH("TestZMidH", Mesh->NCellsSize, VCoord->NVertLayers);
   for (I4 ICell = 0; ICell < Mesh->NCellsSize; ++ICell)
      for (I4 K = 0; K < VCoord->NVertLayers; ++K)
         ZMidH(ICell, K) = testZMid(K);
   deepCopy(VCoord->GeomZMid, ZMidH);
}

//------------------------------------------------------------------------------
// Tracer tendencies on the host
HostArray3DReal computeTracerTend() {
   auto *Tend              = Tendencies::getDefault();
   const auto *State       = OceanState::getDefault();
   const auto *AuxState    = AuxiliaryState::getDefault();
   Array3DReal TracerArray = Tracers::getAll(0);
   TimeInstant Time;
   TimeInterval Interval(1., TimeUnits::Seconds);

   deepCopy(Tend->TracerTend, 0._Real);
   Tend->computeAllTendencies(State, AuxState, TracerArray, 0, 0, 0, Time,
                              Interval);
   return snapshot(Tend->TracerTend);
}

// Number of active entries of A and B that differ in any bit
I8 countBitDiffs(const HostArray3DReal &A, const HostArray3DReal &B) {
   auto *Mesh   = HorzMesh::getDefault();
   auto *VCoord = VertCoord::getDefault();
   I8 NDiff     = 0;
   for (I4 L = 0; L < static_cast<I4>(A.extent(0)); ++L)
      for (I4 ICell = 0; ICell < Mesh->NCellsAll; ++ICell)
         for (I4 K = VCoord->MinLayerCellH(ICell);
              K <= VCoord->MaxLayerCellH(ICell); ++K)
            if (!sameBits(A(L, ICell, K), B(L, ICell, K)))
               ++NDiff;
   return NDiff;
}

// FNV-1a hash of the owned, active entries, combined over tasks. The mesh
// partition does not depend on the build, so two builds can be compared.
std::uint64_t hashTracerTend(const HostArray3DReal &A, Real &AbsSum) {
   auto *Mesh         = HorzMesh::getDefault();
   auto *VCoord       = VertCoord::getDefault();
   std::uint64_t Hash = 1469598103934665603ULL;
   double LocAbsSum   = 0;
   for (I4 L = 0; L < static_cast<I4>(A.extent(0)); ++L)
      for (I4 ICell = 0; ICell < Mesh->NCellsOwned; ++ICell)
         for (I4 K = VCoord->MinLayerCellH(ICell);
              K <= VCoord->MaxLayerCellH(ICell); ++K) {
            const Real Val = A(L, ICell, K);
            unsigned char Bytes[sizeof(Real)];
            std::memcpy(Bytes, &Val, sizeof(Real));
            for (unsigned char Byte : Bytes) {
               Hash ^= Byte;
               Hash *= 1099511628211ULL;
            }
            LocAbsSum += std::abs(Val);
         }
   const MPI_Comm Comm    = MachEnv::getDefault()->getComm();
   std::uint64_t GlobHash = 0;
   double GlobAbsSum      = 0;
   MPI_Allreduce(&Hash, &GlobHash, 1, MPI_UINT64_T, MPI_BXOR, Comm);
   MPI_Allreduce(&LocAbsSum, &GlobAbsSum, 1, MPI_DOUBLE, MPI_SUM, Comm);
   AbsSum = GlobAbsSum;
   return GlobHash;
}

static int check(bool Ok, const std::string &What) {
   // all tasks must agree before a line is logged
   int LocFail = Ok ? 0 : 1;
   int Fail    = 0;
   MPI_Allreduce(&LocFail, &Fail, 1, MPI_INT, MPI_SUM,
                 MachEnv::getDefault()->getComm());
   if (Fail == 0) {
      LOG_INFO("HookNonLocalFluxTest: {} PASS", What);
   } else {
      LOG_ERROR("HookNonLocalFluxTest: {} FAIL", What);
   }
   if (MachEnv::getDefault()->isMasterTask())
      std::printf("%s  %s\n", Fail == 0 ? "PASS" : "FAIL", What.c_str());
   return Fail == 0 ? 0 : 1;
}

//------------------------------------------------------------------------------
#ifdef HOOK_TEST_HAVE_PYTHON
// The fluxes of the toy package (test/ocn/hooks/toy_nonlocal_flux), limited
// as the host must limit them. Returns the largest relative error.
Real toyFluxError(const TestFields &Flds, const HostArray2DReal &FluxTempH,
                  const HostArray2DReal &FluxSaltH, I8 &NNonZeroOutside) {
   auto *Mesh      = HorzMesh::getDefault();
   auto *VCoord    = VertCoord::getDefault();
   auto TracerH    = createHostMirrorCopy(Tracers::getAll(0));
   Real MaxErr     = 0;
   NNonZeroOutside = 0;
   const I4 IT     = Tracers::IndxTemp;
   const I4 IS     = Tracers::IndxSalt;
   for (I4 ICell = 0; ICell < Mesh->NCellsAll; ++ICell) {
      const I4 KMin = VCoord->MinLayerCellH(ICell);
      const I4 KMax = VCoord->MaxLayerCellH(ICell);
      for (I4 K = 0; K < VCoord->NVertLayersP1; ++K) {
         if (K > KMin && K <= KMax) {
            const Real Dz = testZMid(K - 1) - testZMid(K);
            const Real DTDz =
                (TracerH(IT, ICell, K - 1) - TracerH(IT, ICell, K)) / Dz;
            const Real DSDz =
                (TracerH(IS, ICell, K - 1) - TracerH(IS, ICell, K)) / Dz;
            const Real DRhoDz = -RhoSw / Gravity * Flds.N2H(ICell, K);
            const Real JT     = 1.0e-4 * DTDz + 1.0e-9 * (K + 1);
            const Real JS     = 1.0e-3 * DSDz + 1.0e-4 * DRhoDz +
                            1.0e-8 * Flds.RiH(ICell, K) -
                            1.0e-2 * Flds.SfcBuoyDownH(ICell);
            MaxErr = std::max(MaxErr, std::abs(FluxTempH(ICell, K) - JT) /
                                          std::abs(JT));
            MaxErr = std::max(MaxErr, std::abs(FluxSaltH(ICell, K) - JS) /
                                          std::abs(JS));
         } else if (FluxTempH(ICell, K) != 0 || FluxSaltH(ICell, K) != 0) {
            ++NNonZeroOutside;
         }
      }
   }
   return MaxErr;
}

// Checks Rep = Base + (J(K+1) - J(K)) for T and S, bit for bit, and that the
// flux divergence sums to zero in every column
int checkReplace(const HostArray3DReal &Base, const HostArray3DReal &Rep,
                 const HostArray2DReal &FluxTempH,
                 const HostArray2DReal &FluxSaltH, const std::string &Label) {
   auto *Mesh   = HorzMesh::getDefault();
   auto *VCoord = VertCoord::getDefault();
   I8 NWrong = 0, NOther = 0, NChanged = 0;
   Real MaxColSum = 0, MaxColAbs = 0, MaxRel = 0;
   for (I4 L = 0; L < static_cast<I4>(Base.extent(0)); ++L) {
      const bool IsTemp = L == Tracers::IndxTemp;
      const bool IsSalt = L == Tracers::IndxSalt;
      for (I4 ICell = 0; ICell < Mesh->NCellsAll; ++ICell) {
         Real ColSum = 0, ColAbs = 0;
         for (I4 K = VCoord->MinLayerCellH(ICell);
              K <= VCoord->MaxLayerCellH(ICell); ++K) {
            if (!IsTemp && !IsSalt) {
               if (!sameBits(Rep(L, ICell, K), Base(L, ICell, K)))
                  ++NOther;
               continue;
            }
            const auto &Flux = IsTemp ? FluxTempH : FluxSaltH;
            const Real Div   = Flux(ICell, K + 1) - Flux(ICell, K);
            if (!sameBits(Rep(L, ICell, K), Base(L, ICell, K) + Div))
               ++NWrong;
            if (!sameBits(Rep(L, ICell, K), Base(L, ICell, K)))
               ++NChanged;
            ColSum += Div;
            ColAbs += std::abs(Div);
         }
         MaxColSum = std::max(MaxColSum, std::abs(ColSum));
         MaxColAbs = std::max(MaxColAbs, ColAbs);
         if (ColAbs > 0)
            MaxRel = std::max(MaxRel, std::abs(ColSum) / ColAbs);
      }
   }
   int Err = 0;
   Err +=
       check(NChanged > 0, Label + ": replace changes the T and S tendencies");
   Err += check(NWrong == 0,
                Label + ": replace adds exactly J(K+1) - J(K), bit for bit");
   Err +=
       check(NOther == 0, Label + ": replace leaves other tracers bit for bit");
   Err +=
       check(MaxRel <= 64 * std::numeric_limits<Real>::epsilon(),
             Label + ": column sum of the added tendency is zero to round-off");
   LOG_INFO("HookNonLocalFluxTest: {}: max |column sum| = {:.3e}, max column "
            "sum of |terms| = {:.3e}, max ratio = {:.3e}",
            Label, MaxColSum, MaxColAbs, MaxRel);
   if (MachEnv::getDefault()->isMasterTask())
      std::printf(
          "      %s: task 0: max |column sum| = %.3e of max sum |terms| "
          "= %.3e (ratio <= %.3e)\n",
          Label.c_str(), static_cast<double>(MaxColSum),
          static_cast<double>(MaxColAbs), static_cast<double>(MaxRel));
   return Err;
}

Real maxAbs(const HostArray2DReal &A) {
   Real Max = 0;
   for (size_t I = 0; I < A.extent(0); ++I)
      for (size_t K = 0; K < A.extent(1); ++K)
         Max = std::max(Max, std::abs(A(I, K)));
   return Max;
}
#endif

//------------------------------------------------------------------------------
int testHook() {
   int Err = 0;

   auto *Mesh   = HorzMesh::getDefault();
   auto *VCoord = VertCoord::getDefault();
   auto *Tend   = Tendencies::getDefault();
   auto &Hook   = Tend->HookNonLocal;

   TestFields Flds;
   Err += initState(Flds);
   setZMid();
   const Array3DReal TracerArray = Tracers::getAll(0);
   const Array2DReal Temp = Kokkos::subview(TracerArray, Tracers::IndxTemp,
                                            Kokkos::ALL, Kokkos::ALL);
   const Array2DReal Salt = Kokkos::subview(TracerArray, Tracers::IndxSalt,
                                            Kokkos::ALL, Kokkos::ALL);

   // ---- off: the default config ---------------------------------------
   Err += check(!Hook.active() && !Hook.replace(), "default mode is off");
   Err += check(Hook.FluxTemp.data() == nullptr &&
                    Hook.FluxSalt.data() == nullptr &&
                    !Field::exists("HookNonLocalFluxTemp") &&
                    !Field::exists("HookNonLocalFluxSalt"),
                "off allocates no array and defines no field");

   const HostArray3DReal Base = computeTracerTend();
   Real AbsSum                = 0;
   const std::uint64_t Hash   = hashTracerTend(Base, AbsSum);
   Err += check(std::isfinite(AbsSum) && AbsSum > 0,
                "baseline tracer tendencies are finite and non-zero");
   if (MachEnv::getDefault()->isMasterTask())
      std::printf(
          "      off: hash of tracer tendencies = %016llx, sum |tend| = "
          "%.17g (hooks %s)\n",
          static_cast<unsigned long long>(Hash), static_cast<double>(AbsSum),
#ifdef OMEGA_ENABLE_HOOKS
          "compiled in"
#else
          "not compiled"
#endif
      );

   // the calls the model makes every step do nothing when the hook is off
   Hook.update(TracerArray);
   Hook.compute(Temp, Salt, Flds.N2, Flds.Ri, Flds.SfcBuoyDown, TestRiCrit);
   Err += check(Hook.NCalls == 0 && Hook.FluxTemp.data() == nullptr,
                "off: update() runs nothing");
   Err += check(countBitDiffs(Base, computeTracerTend()) == 0,
                "off: tracer tendencies are reproducible bit for bit");

#ifdef HOOK_TEST_HAVE_PYTHON
   const std::string Toy =
       std::string(HOOK_TEST_PACKAGE_DIR) + "/toy_nonlocal_flux";
   const std::string SitePkgs = HOOK_TEST_SITE_PACKAGES;

   // ---- shadow --------------------------------------------------------
   Hook.init("shadow", Toy, "abort", "", SitePkgs, Mesh, VCoord);
   Err += check(Hook.active() && !Hook.replace() &&
                    Field::exists("HookNonLocalFluxTemp") &&
                    Field::exists("HookNonLocalFluxSalt"),
                "shadow: hook is active and its fluxes are fields");
   LOG_INFO("HookNonLocalFluxTest: {}", Hook.provenance());

   setZMid();
   Hook.compute(Temp, Salt, Flds.N2, Flds.Ri, Flds.SfcBuoyDown, TestRiCrit);
   auto FluxTempH    = snapshot(Hook.FluxTemp);
   auto FluxSaltH    = snapshot(Hook.FluxSalt);
   I8 NOutside       = 0;
   const Real ToyErr = toyFluxError(Flds, FluxTempH, FluxSaltH, NOutside);
   Err += check(Hook.NCalls == 1 && ToyErr < 1.e-12,
                "shadow: fluxes are those of the package (gather, layout, "
                "scatter)");
   Err += check(NOutside == 0 && Hook.NLimited > 0,
                "shadow: host limiter zeroes the surface and sea-floor fluxes "
                "the package returned");
   Err += check(countBitDiffs(Base, computeTracerTend()) == 0,
                "shadow: tracer tendencies are bit for bit those of off");
   if (MachEnv::getDefault()->isMasterTask())
      std::printf("      shadow: max rel. error of fluxes %.2e, max |J_T| = "
                  "%.3e, max |J_S| = %.3e, limited %lld\n",
                  static_cast<double>(ToyErr),
                  static_cast<double>(maxAbs(FluxTempH)),
                  static_cast<double>(maxAbs(FluxSaltH)),
                  static_cast<long long>(Hook.NLimited));

   // ---- replace -------------------------------------------------------
   Hook.init("replace", Toy, "abort", "", SitePkgs, Mesh, VCoord);
   setZMid();
   Hook.compute(Temp, Salt, Flds.N2, Flds.Ri, Flds.SfcBuoyDown, TestRiCrit);
   FluxTempH = snapshot(Hook.FluxTemp);
   FluxSaltH = snapshot(Hook.FluxSalt);
   Err += checkReplace(Base, computeTracerTend(), FluxTempH, FluxSaltH, "toy");

   // the path the time stepper takes: inputs from Eos, VertMix and KPPMix
   // (no KPP instance here, so no surface buoyancy flux)
   deepCopy(Eos::getInstance()->BruntVaisalaFreqSq, Flds.N2);
   deepCopy(VertMix::getInstance()->GradRichNumSmoothed, Flds.Ri);
   setZMid();
   Hook.update(TracerArray);
   I8 NDiffUpdate = 0;
   {
      const auto FluxTempU = snapshot(Hook.FluxTemp);
      for (size_t I = 0; I < FluxTempU.extent(0); ++I)
         for (size_t K = 0; K < FluxTempU.extent(1); ++K)
            if (!sameBits(FluxTempU(I, K), FluxTempH(I, K)))
               ++NDiffUpdate;
   }
   Err += check(Hook.NCalls == 2 && NDiffUpdate == 0,
                "replace: update() runs the package on the model's own "
                "fields (same J_T)");

   // ---- a failing package, OnError = native ---------------------------
   Hook.init("replace", Toy, "native", "", SitePkgs, Mesh, VCoord);
   setZMid();
   Hook.compute(Temp, Salt, Flds.N2, Flds.Ri, Flds.SfcBuoyDown, -1._Real);
   Err += check(Hook.NFallbacks == 1 && maxAbs(snapshot(Hook.FluxTemp)) == 0 &&
                    maxAbs(snapshot(Hook.FluxSalt)) == 0,
                "native: a NaN from the package is counted and gives no flux");
   Err += check(countBitDiffs(Base, computeTracerTend()) == 0,
                "native: tracer tendencies are bit for bit those of off");

   // ---- optional: a second package (e.g. the NORi stand-in) -----------
   const std::string Extra = HOOK_TEST_EXTRA_PACKAGE;
   if (!Extra.empty()) {
      Hook.init("shadow", Extra, "abort", "", SitePkgs, Mesh, VCoord);
      LOG_INFO("HookNonLocalFluxTest: {}", Hook.provenance());
      setZMid();
      Hook.compute(Temp, Salt, Flds.N2, Flds.Ri, Flds.SfcBuoyDown, TestRiCrit);
      FluxTempH = snapshot(Hook.FluxTemp);
      FluxSaltH = snapshot(Hook.FluxSalt);

      // the package's window: 10 interfaces above to 5 below the first
      // interior interface with Ri >= RiCrit, which is KMin + 12 here
      I8 NWindowWrong = 0, NActive = 0;
      for (I4 ICell = 0; ICell < Mesh->NCellsAll; ++ICell) {
         const I4 KMin  = VCoord->MinLayerCellH(ICell);
         const I4 KMax  = VCoord->MaxLayerCellH(ICell);
         const I4 KBase = KMax >= KMin + 12 ? KMin + 12 : KMax + 1;
         for (I4 K = 0; K < VCoord->NVertLayersP1; ++K) {
            const bool InWindow =
                K > KMin && K <= KMax && K >= KBase - 10 && K <= KBase + 5;
            const bool NonZero = FluxTempH(ICell, K) != 0;
            if (NonZero)
               ++NActive;
            if (NonZero != InWindow)
               ++NWindowWrong;
         }
      }
      const Real MaxJT = maxAbs(FluxTempH), MaxJS = maxAbs(FluxSaltH);
      Err += check(NActive > 0 && NWindowWrong == 0,
                   "extra package, shadow: flux only in the window around "
                   "the boundary-layer base");
      Err += check(MaxJT > 0 && MaxJT <= 1.e-6 && MaxJS > 0 && MaxJS <= 1.e-7,
                   "extra package, shadow: flux magnitudes are plausible");
      Err += check(countBitDiffs(Base, computeTracerTend()) == 0,
                   "extra package, shadow: tracer tendencies are bit for bit "
                   "those of off");
      if (MachEnv::getDefault()->isMasterTask())
         std::printf("      extra package: max |J_T| = %.3e degC m/s, max "
                     "|J_S| = %.3e g/kg m/s, limited %lld\n",
                     static_cast<double>(MaxJT), static_cast<double>(MaxJS),
                     static_cast<long long>(Hook.NLimited));

      Hook.init("replace", Extra, "abort", "", SitePkgs, Mesh, VCoord);
      setZMid();
      Hook.compute(Temp, Salt, Flds.N2, Flds.Ri, Flds.SfcBuoyDown, TestRiCrit);
      FluxTempH = snapshot(Hook.FluxTemp);
      FluxSaltH = snapshot(Hook.FluxSalt);
      Err += checkReplace(Base, computeTracerTend(), FluxTempH, FluxSaltH,
                          "extra package");
   }

   // ---- back to off ---------------------------------------------------
   Hook.init("off", "", "abort", "", "", Mesh, VCoord);
   Err += check(!Hook.active() && Hook.FluxTemp.data() == nullptr,
                "back to off: arrays are released");
   Err += check(countBitDiffs(Base, computeTracerTend()) == 0,
                "back to off: tracer tendencies are bit for bit the baseline");
#endif

   return Err;
}

int main(int argc, char *argv[]) {

   int RetVal = 0;

   MPI_Init(&argc, &argv);
   Kokkos::initialize(argc, argv);
   Pacer::initialize(MPI_COMM_WORLD);
   Pacer::setPrefix("Omega:");
   {
      RetVal += initHookTest("OmegaMesh.nc");
      RetVal += testHook();
      if (RetVal == 0)
         LOG_INFO("HookNonLocalFluxTest: Successful completion");
      finalizeHookTest();
   }
   Pacer::finalize();
   Kokkos::finalize();
   MPI_Barrier(MPI_COMM_WORLD);
   MPI_Finalize();

   if (RetVal >= 256)
      RetVal = 255;

   return RetVal;
}
