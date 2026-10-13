#include <catch2/catch.hpp>

#include "share/data_managers/field_manager.hpp"
#include "share/data_managers/mesh_free_grids_manager.hpp"
#include "share/diagnostics/register_diagnostics.hpp"
#include "share/field/field.hpp"
#include "share/field/field_reader.hpp"
#include "share/io/eamxx_output_manager.hpp"
#include "share/scorpio_interface/eamxx_scorpio_interface.hpp"
#include "share/util/eamxx_time_stamp.hpp"
#include "share/util/eamxx_universal_constants.hpp"

#include <ekat_comm.hpp>
#include <ekat_parameter_list.hpp>
#include <ekat_units.hpp>

#include <fstream>
#include <string>
#include <vector>

/*
 * Averaged conditional sampling, against hand-computed values:
 *  - the average is over the valid steps, not all steps
 *  - each masked field gets its own valid-sample count
 *  - X.where(A).where(B) is the intersection of the two conditions
 */

namespace scream {

namespace {

constexpr int ncols = 4;
constexpr int nlevs = 3;
constexpr int nsteps = 4;

constexpr Real FILL = constants::fill_value<Real>;

// X is the step number. The two conditions differ, so a1 and a5 have different masks:
//   C1>0 on step n iff (n+k) is even
//   C2>0 on step n iff n>=2, except at level 0, where it never holds
void calc_fields (Field& X, Field& C1, Field& C2, const int n)
{
  auto X_h  = X .get_view<Real**,Host>();
  auto C1_h = C1.get_view<Real**,Host>();
  auto C2_h = C2.get_view<Real**,Host>();
  const int nl = X.get_header().get_identifier().get_layout().dim(0);
  for (int i=0; i<nl; ++i) {
    for (int k=0; k<nlevs; ++k) {
      X_h (i,k) = n;
      C1_h(i,k) = ((n+k)%2==0) ? 1.0 : -1.0;
      C2_h(i,k) = (k>0 and n>=2) ? 1.0 : -1.0;
    }
  }
  X.sync_to_dev();
  C1.sync_to_dev();
  C2.sync_to_dev();
}

// The same predicates, for the expected values
bool c1_holds (int n, int k) { return (n+k)%2==0; }
bool c2_holds (int n, int k) { return k>0 and n>=2; }

std::shared_ptr<FieldManager>
create_test_fm (const std::shared_ptr<const GridsManager>& gm,
                const std::shared_ptr<const AbstractGrid>& grid,
                const util::TimeStamp& t0)
{
  using namespace ekat::units;
  using namespace ShortFieldTagsNames;

  const auto layout3d = grid->get_3d_scalar_layout(LEV);
  auto fm = std::make_shared<FieldManager>(gm);

  Field X(FieldIdentifier("X" ,layout3d,K,grid->name()));
  Field C1(FieldIdentifier("C1",layout3d,K,grid->name()));
  Field C2(FieldIdentifier("C2",layout3d,K,grid->name()));
  for (auto* f : {&X,&C1,&C2}) {
    f->allocate_view();
    f->get_header().get_tracking().update_time_stamp(t0);
    fm->add_field(*f);
  }
  calc_fields(X,C1,C2,0);
  return fm;
}

} // anonymous namespace

TEST_CASE ("averaged_conditional_sampling")
{
  using namespace ShortFieldTagsNames;
  using namespace ekat::units;

  register_diagnostics();

  ekat::Comm comm(MPI_COMM_WORLD);
  scorpio::init_subsystem(comm);

  auto gm = create_mesh_free_grids_manager(comm,0,0,nlevs,ncols);
  gm->build_grids();
  auto grid = gm->get_grid("point_grid");
  const auto gname = grid->name();

  util::TimeStamp t0({2023,1,1},{0,0,0});
  auto fm = create_test_fm(gm,grid,t0);

  const std::string prefix = "io_dexpr_masks";
  const int dt = 1;

  ekat::ParameterList params;
  params.set<std::string>("filename_prefix",prefix);
  params.set<std::string>("averaging_type","AVERAGE");
  params.set<std::string>("floating_point_precision","real");
  auto& f_pl = params.sublist("fields").sublist(gname);
  f_pl.set<std::vector<std::string>>("field_names",{
      "a1 := X.where(C1>0)",
      "a5 := X.where(C1>0).where(C2>0)",
  });
  auto& ctrl_pl = params.sublist("output_control");
  ctrl_pl.set<std::string>("frequency_units","nsteps");
  ctrl_pl.set<int>("frequency",nsteps);
  ctrl_pl.set<bool>("save_grid_data",false);

  auto t = t0;
  {
    OutputManager om;
    om.initialize(comm,params,t0,false);
    om.setup(fm,gm->get_grid_names());

    for (int n=1; n<=nsteps; ++n) {
      om.init_timestep(t,dt);
      t += dt;
      auto X  = fm->get_field("X");
      auto C1 = fm->get_field("C1");
      auto C2 = fm->get_field("C2");
      calc_fields(X,C1,C2,n);
      for (auto f : {X,C1,C2}) {
        f.get_header().get_tracking().update_time_stamp(t);
      }
      om.run(t);
    }
    om.finalize();
  }

  const auto filename = prefix + ".AVERAGE.nsteps_x" + std::to_string(nsteps) +
                        ".np" + std::to_string(comm.size()) + "." +
                        t0.to_string() + ".nc";
  std::ifstream file_check(filename);
  REQUIRE (file_check.good());
  file_check.close();

  // Each masked field gets its own count, and no count is shared by layout
  scorpio::register_file(filename,scorpio::Read);
  REQUIRE (scorpio::has_var(filename,"a1"));
  REQUIRE (scorpio::has_var(filename,"a5"));
  REQUIRE (scorpio::has_var(filename,"avg_count_a1_ncol_lev"));
  REQUIRE (scorpio::has_var(filename,"avg_count_a5_ncol_lev"));
  REQUIRE_FALSE (scorpio::has_var(filename,"avg_count_ncol_lev"));
  scorpio::release_file(filename);

  {
    const auto layout3d = grid->get_3d_scalar_layout(LEV);
    Field a1(FieldIdentifier("a1",layout3d,K,gname));
    Field a5(FieldIdentifier("a5",layout3d,K,gname));
    for (auto* f : {&a1,&a5}) {
      f->allocate_view();
      f->get_header().get_tracking().update_time_stamp(t0);
    }

    FieldReader reader;
    reader.set_file_specs(filename);
    reader.set_dim_decomp(grid->get_partitioned_dim_gids(),comm);
    reader.set_fields({a1,a5});
    reader.read(0);
    a1.sync_to_host();
    a5.sync_to_host();
    auto a1_h = a1.get_view<const Real**,Host>();
    auto a5_h = a5.get_view<const Real**,Host>();

    const int nlocal = grid->get_num_local_dofs();
    for (int i=0; i<nlocal; ++i) {
      for (int k=0; k<nlevs; ++k) {
        // a1: mean of the step numbers where C1 held
        Real sum1 = 0; int cnt1 = 0;
        // a5: where both C1 and C2 held
        Real sum5 = 0; int cnt5 = 0;
        for (int n=1; n<=nsteps; ++n) {
          if (c1_holds(n,k))                 { sum1 += n; ++cnt1; }
          if (c1_holds(n,k) and c2_holds(n,k)){ sum5 += n; ++cnt5; }
        }

        if (cnt1==0) {
          REQUIRE (a1_h(i,k)==FILL);
        } else {
          REQUIRE (a1_h(i,k)==Approx(sum1/cnt1));
        }
        // Level 0 is never valid for C2: a5 must be fill_value there
        if (cnt5==0) {
          REQUIRE (a5_h(i,k)==FILL);
        } else {
          REQUIRE (a5_h(i,k)==Approx(sum5/cnt5));
        }
        // With a shared count, a5 would be sum5/cnt1
        if (cnt5>0 and cnt1>0 and cnt1!=cnt5) {
          REQUIRE (a5_h(i,k)!=Approx(sum5/cnt1));
        }
      }
    }
  }

  scorpio::finalize_subsystem();
}

} // namespace scream
