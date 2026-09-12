module ocn_comp_mct

   !-------------------------------------------------------------------------
   ! MCT cap for the C++ ocean emulator.
   !
   ! The component itself is `emulator::EmulatorOcn` in ocn.{hpp,cpp}; this
   ! file is only the seam between it and the MCT driver.  It does five
   ! things, and deliberately nothing else:
   !
   !   1. reads the SCRIP mesh, so the driver has a grid and a domain;
   !   2. resolves the x2o / o2x field indices by name;
   !   3. hands the C++ component one coupler step of merged fluxes per call;
   !   4. sets the model time, then runs it;
   !   5. copies the surface state back into o2x.
   !
   ! The science -- the sign conventions, the interval means, the emulator
   ! cadence, the interpolation, the masks, the surface export -- is all on
   ! the C++ side and none of it is duplicated here.  Two exceptions are
   ! marked as such below (the open-water un-weighting and the shortwave
   ! split), because the coupler's fields cannot be carried across the seam
   ! without them and OceanConfig has nowhere to put them yet.
   !
   ! It is the C++ port of components/emulator_comps/eocn/src/ocn_comp_mct.F90,
   ! which is the validated reference and stays on this branch for exactly
   ! that reason.  Behaviour is meant to match it; structure is not.
   !
   ! ## Traps recorded here so the next person does not pay for them again
   !
   ! * **An ocean's domain `frac` must be a binary mask.**  Not the
   !   continuous sea-surface fraction the checkpoint also carries.  When the
   !   atmosphere and ocean grids differ, seq_domain_mct derives the ocean
   !   fraction on the atmosphere grid by mapping this domain's *mask* and
   !   then requires it to equal one minus the land model's fraction; a
   !   continuous frac beside a binary mask fails that check on every coastal
   !   cell.  See ocn_domain_mct.
   !
   ! * **The create symbol is `emulator_create_ocn`, not `emulator_create`.**
   !   See the header of ocn_f2c.F90 for why.
   !
   ! * **`coupler_types::create_config` cannot be used from a cap.**  It
   !   builds its three C strings in function-local `allocatable, target`
   !   arrays and returns `c_loc` of them; the arrays are deallocated when it
   !   returns, so the struct the caller gets holds three dangling pointers.
   !   The cfg struct is therefore filled in directly below, from buffers
   !   that live as long as the call that reads them.  (emulatoratm's
   !   template calls create_config.  It has not been run.)
   !
   ! * **The field lists do not fit in 256 characters.**  `seq_flds_x2o_fields`
   !   is `character(CXX)` and on a full compset runs to several hundred
   !   characters.  emulatoratm's template copies it into a
   !   `character(len=256)` before handing it to C, which truncates it in the
   !   middle of a field name -- so the C++ side sees a short, plausible
   !   field list and gets `num_imports` wrong with no error anywhere.  The
   !   buffers here are allocated from `len_trim` of the actual string.
   !
   ! * **`set_model_time` before every `run`.**  The C++ idempotence guard
   !   compares the model time against the time of the last advance.  Left at
   !   its initial value it matches forever and suppresses every advance
   !   after the first: the ocean simply stops evolving, with no error.
   !
   ! * **This component is serial, like its predecessor.**  EmulatorOcn holds
   !   whole global fields (`npts = nx*ny`), runs inference on
   !   `[1, C, ny, nx]`, and exports `npts` points, so there is no
   !   decomposition it can honour.  NTASKS_OCN > 1 is refused here with a
   !   message rather than silently producing an ocean that is 1/N of a
   !   world.
   !-------------------------------------------------------------------------

   use esmf
   use netcdf
   use mct_mod
   use perf_mod
   use seq_cdata_mod    , only: seq_cdata, seq_cdata_setptrs
   use seq_infodata_mod , only: seq_infodata_type, seq_infodata_getdata, &
                                seq_infodata_putdata
   use seq_timemgr_mod  , only: seq_timemgr_EClockGetData, &
                                seq_timemgr_RestartAlarmIsOn
   use seq_comm_mct     , only: seq_comm_inst, seq_comm_name, seq_comm_suffix
   use seq_flds_mod     , only: seq_flds_x2o_fields, seq_flds_o2x_fields, &
                                seq_flds_dom_coord, seq_flds_dom_other
   use shr_kind_mod     , only: IN=>SHR_KIND_IN, R8=>SHR_KIND_R8, &
                                CL=>SHR_KIND_CL, CXX=>SHR_KIND_CXX
   use shr_file_mod     , only: shr_file_getunit, shr_file_freeunit, &
                                shr_file_setio, &
                                shr_file_getlogunit, shr_file_setlogunit, &
                                shr_file_getloglevel, shr_file_setloglevel
   use shr_sys_mod      , only: shr_sys_abort, shr_sys_flush
   ! Explicit interfaces for the two MPI queries, rather than calling
   ! MPI_Comm_rank/MPI_Comm_size through an implicit interface as
   ! emulatoratm's template does.  An implicit call to an MPI routine
   ! compiles whatever the argument list is.
   use shr_mpi_mod      , only: shr_mpi_commrank, shr_mpi_commsize

   use iso_c_binding
   use coupler_types    , only: emulator_create_cfg, emulator_grid_desc, &
                                coupling_desc
   use emulator_f2c_api , only: emulator_set_grid_data, &
                                emulator_init_coupling_indices, &
                                emulator_setup_coupling, &
                                emulator_init, emulator_run, &
                                emulator_finalize, &
                                emulator_get_nx, emulator_get_ny, &
                                emulator_get_num_local_cols
   use ocn_f2c
   use ocn_cpl_indices

   implicit none
   private

   public :: ocn_init_mct
   public :: ocn_run_mct
   public :: ocn_final_mct

   !--- identity and logging -------------------------------------------------
   integer                :: OCN_ID
   integer                :: mpicom_ocn
   integer(IN)            :: my_task
   integer(IN)            :: npes
   integer(IN), parameter :: master_task = 0
   logical                :: masterproc = .false.
   integer                :: logunit_ocn = 6
   integer                :: inst_index
   character(len=16)      :: inst_name
   character(len=16)      :: inst_suffix = ""

   !--- the C++ component ----------------------------------------------------
   type(c_ptr) :: ocn_handle = c_null_ptr

   !--- grid, read from the SCRIP mesh --------------------------------------
   ! Global because the component is serial: gsize == lsize == nx*ny.  These
   ! are module scope and TARGET because their addresses are handed to C++ in
   ! the grid descriptor, and because the domain is built from them after the
   ! descriptor has been passed.
   integer :: nx    = 0    ! longitude points, fastest varying
   integer :: ny    = 0    ! latitude points
   integer :: lsize = 0    ! nx*ny
   real(R8),    allocatable, target :: latc(:)    ! degrees north
   real(R8),    allocatable, target :: lonc(:)    ! degrees east
   real(R8),    allocatable, target :: areac(:)   ! steradians
   ! c_int because its address goes into the grid descriptor.  It is also
   ! handed to mct_gsMap_init, whose dummy is a default integer: the two
   ! agree on every toolchain E3SM builds with, and where they did not this
   ! would be a compile error rather than a silent reinterpretation.
   integer(c_int), allocatable, target :: gindex(:)

   !--- import / export staging ---------------------------------------------
   ! The ten forcing slots, in the order EmulatorOcn's forcing block expects.
   ! They must stay in step with `enum ForcingChannel` in ocean_forcing.hpp
   ! (which is 0-based); the C++ side takes them as ten separate pointers, so
   ! a reordering here is a silent channel swap.  Kept as one array so the
   ! import loop touches every slot in one place and none can be forgotten --
   ! the failure mode FluxAccumulator::end_sample() exists to catch.
   integer, parameter :: IX_TAUX  = 1
   integer, parameter :: IX_TAUY  = 2
   integer, parameter :: IX_PREC  = 3
   integer, parameter :: IX_SNOW  = 4
   integer, parameter :: IX_FLUS  = 5
   integer, parameter :: IX_FSUS  = 6
   integer, parameter :: IX_FLDS  = 7
   integer, parameter :: IX_FSDS  = 8
   integer, parameter :: IX_LHFLX = 9
   integer, parameter :: IX_SHFLX = 10
   integer, parameter :: N_FORCING = 10
   real(R8), allocatable :: fx(:,:)     ! (lsize, N_FORCING), coupler convention

   integer, parameter :: IX_SST   = 1
   integer, parameter :: IX_SSS   = 2
   integer, parameter :: IX_U     = 3
   integer, parameter :: IX_V     = 4
   integer, parameter :: IX_SSH   = 5
   integer, parameter :: IX_DHDX  = 6
   integer, parameter :: IX_DHDY  = 7
   integer, parameter :: IX_IFRAC = 8
   integer, parameter :: N_SURFACE = 8
   real(R8), allocatable :: sfc(:,:)    ! (lsize, N_SURFACE)

   !-------------------------------------------------------------------------
   ! Two conversions that live here because they cannot live anywhere else.
   !
   ! `CouplerForcingSource` applies the six sign flips and the precipitation
   ! clip and nothing more, on purpose: those are pure conventions.  The two
   ! below are not conventions, they are reconstructions of information the
   ! coupler destroyed, and they have to happen before the fluxes cross the
   ! seam because the C++ interface takes FSDS and FSUS separately and has no
   ! ice fraction to weight with.
   !
   ! They are parameters rather than namelist settings because OceanConfig
   ! has no field for either and adding one means changing the C++ config,
   ! its buildnml and its user_nl together.  The values are the validated
   ! Fortran component's defaults (eocn_flux_ifrac_unweight = .true.,
   ! eocn_unweight_stress = .false., ocn_albedo = 0.06), so a run through
   ! this cap forces the ocean the same way the reference does.  They are
   ! written to the log at initialisation so a run records the choice.
   !-------------------------------------------------------------------------

   ! Divide the coupler's open-water weighting back out of the turbulent,
   ! longwave, precipitation and shortwave channels.
   !
   ! With a sea ice component present the coupler hands the ocean only the
   ! open-water share.  The generic merge in prep_ocn_mod would combine an
   ! atmosphere term and an ice term, but it skips every i2x field whose name
   ! begins Faii, so for these channels no ice term is ever found and what
   ! the ocean receives is afrac*<atm/ocn flux> and nothing else.  On a grid
   ! the ice and ocean share, that normalised afrac is exactly 1 - Si_ifrac.
   !
   ! Samudra was not trained on the open-water share: in SamudrACE the ocean
   ! receives whole-cell surface fluxes and accounts for the insulating
   ! effect of its own ice internally, since the sea ice fraction is one of
   ! its prognostic *outputs*.  Letting the coupler scale the forcing down by
   ! (1 - ice fraction) applies that insulation a second time, in exactly the
   ! cells where it is largest.
   !
   ! What this does not recover is the flux over the ice-covered part of the
   ! cell, which is a different surface; the floor below caps the
   ! extrapolation at 100x.  Both the substitution and the floor are absent
   ! on the reference forcing path (forcing_source: atm_raw), which is why
   ! that path is the default.
   logical,  parameter :: flux_ifrac_unweight = .true.
   real(R8), parameter :: ifrac_open_floor    = 0.01_R8

   ! TAUX/TAUY are the exception.  prep_ocn builds them as
   !   ifrac*i2x%Fioi_taux + afrac*xao%Faox_taux
   ! -- a genuine weighted mean, because an emulated ice reports the
   ! under-ice stress equal to the atm/ice stress precisely so the merge
   ! reconstructs the whole-cell stress.  Applying the un-weighting to a
   ! field that is already whole-cell multiplies it by 1/(1-ifrac) in exactly
   ! the cells where the ice is thickest.
   logical,  parameter :: unweight_stress = .false.

   ! Ocean albedo used to split the coupler's net surface shortwave back into
   ! the downward and upward channels the emulator was trained on.  The
   ! coupler sends only the net (Foxx_swnet); the emulator wants FSDS and
   ! FSUS separately.  Splitting with a constant keeps their *difference* --
   ! the term that drives the ocean heat budget -- exactly right, and
   ! misstates only how the pair is apportioned.  0.06 is E3SM's diffuse
   ! ocean albedo.
   !
   ! Note this path is only correct while the ice component reports no
   ! penetrating shortwave: the merge does give swnet an ice term,
   !   Foxx_swnet = afracr*(open-water absorbed) + ifrac*i2x%Fioi_swpen,
   ! and un-weighting that amplifies the penetrating part.  A real ice
   ! component would need Fioi_swpen carried into x2o so it could be
   ! subtracted first.
   real(R8), parameter :: ocn_albedo = 0.06_R8

CONTAINS

   !==========================================================================
   subroutine ocn_init_mct( EClock, cdata, x2o, o2x, NLFilename )

      implicit none

      type(ESMF_Clock)            , intent(inout) :: EClock
      type(seq_cdata)             , intent(inout) :: cdata
      type(mct_aVect)             , intent(inout) :: x2o, o2x
      character(len=*), optional  , intent(in)    :: NLFilename

      type(seq_infodata_type), pointer :: infodata
      type(mct_gsMap)        , pointer :: gsMap
      type(mct_gGrid)        , pointer :: ggrid

      logical, save :: first_time = .true.
      logical       :: read_restart, exists
      integer(IN)   :: shrlogunit, shrloglev
      integer       :: cur_ymd, cur_tod, case_ymd, case_tod
      integer(c_int):: run_type_c
      character(CL) :: run_type
      character(CL) :: calendar_f
      character(CL) :: log_file_f
      character(CL) :: mesh_file
      character(CL) :: input_file_f

      type(emulator_create_cfg) :: cfg
      type(emulator_grid_desc)  :: grid
      type(coupling_desc)       :: cpl

      ! Null-terminated copies for C.  Locals, not module scope: the C++ side
      ! copies each of them into a std::string or a std::vector before the
      ! call returns, so they need only outlive the call -- but they must be
      ! TARGET, and they must not be built by a helper that returns c_loc of
      ! its own locals.  See the header.
      character(kind=c_char), allocatable, target :: kind_c(:)
      character(kind=c_char), allocatable, target :: input_file_c(:)
      character(kind=c_char), allocatable, target :: log_file_c(:)
      character(kind=c_char), allocatable, target :: calendar_c(:)
      character(kind=c_char), allocatable, target :: x2o_fields_c(:)
      character(kind=c_char), allocatable, target :: o2x_fields_c(:)

      character(*), parameter :: subname = "(ocn_init_mct) "

      call seq_cdata_setptrs(cdata, &
           id=OCN_ID, mpicom=mpicom_ocn, gsMap=gsMap, dom=ggrid, &
           infodata=infodata)

      call seq_infodata_GetData(infodata, read_restart=read_restart, &
           start_type=run_type)

      if (.not. first_time) then
         ! The MCT driver calls comp_init exactly once (component_init_cc),
         ! so this is defensive only.  The Fortran predecessor used a second
         ! call to run one initial ocean step; there is nothing to gain from
         ! reproducing that here, and an emulator advance outside run_mct
         ! would have to invent a dt.
         if (masterproc) write(logunit_ocn,'(a)') subname// &
              'called a second time; ignored'
         return
      end if
      first_time = .false.

      call shr_mpi_commrank(mpicom_ocn, my_task, '(ocn_init_mct) rank')
      call shr_mpi_commsize(mpicom_ocn, npes,    '(ocn_init_mct) size')
      masterproc = (my_task == master_task)

      inst_name   = seq_comm_name(OCN_ID)
      inst_index  = seq_comm_inst(OCN_ID)
      inst_suffix = seq_comm_suffix(OCN_ID)

      !--- logging ---------------------------------------------------------
      call shr_file_getLogUnit(shrlogunit)
      call shr_file_getLogLevel(shrloglev)
      if (masterproc) then
         inquire(file='ocn_modelio.nml'//trim(inst_suffix), exist=exists)
         if (exists) then
            logunit_ocn = shr_file_getUnit()
            call shr_file_setIO('ocn_modelio.nml'//trim(inst_suffix), &
                 logunit_ocn)
         else
            logunit_ocn = shrlogunit
         end if
      else
         logunit_ocn = shrlogunit
      end if
      call shr_file_setLogUnit(logunit_ocn)

      if (masterproc) then
         write(logunit_ocn,'(a)') '(emulatorocn) ============================'
         write(logunit_ocn,'(a)') '(emulatorocn) ocn_init_mct starting'
         write(logunit_ocn,'(a)') '(emulatorocn) ============================'
      end if

      ! EmulatorOcn holds whole global fields and infers on [1,C,ny,nx].
      ! There is no decomposition to give it, so say so here rather than
      ! producing an ocean that is 1/npes of a world.
      if (npes > 1) then
         call shr_sys_abort(subname//'ERROR: emulatorocn is a serial '// &
              'component (it holds the whole global field) but NTASKS_OCN '// &
              '> 1.  Set NTASKS_OCN=1 and ROOTPE_OCN as required.')
      end if

      call t_startf('emulatorocn_init')

      !--- coupler field indices -------------------------------------------
      call ocn_cpl_indices_set()

      !--- the SCRIP mesh --------------------------------------------------
      ! Read before the component is created: the grid descriptor is an
      ! argument to it, and the component refuses to initialise without one.
      input_file_f = 'ocn_in'//trim(inst_suffix)
      call ocn_read_config(trim(input_file_f), mesh_file)
      call ocn_read_scrip_mesh(trim(mesh_file))

      !--- create the C++ component ----------------------------------------
      if (trim(run_type) == 'startup') then
         run_type_c = 0
      else if (trim(run_type) == 'continue') then
         run_type_c = 1
      else if (trim(run_type) == 'branch') then
         run_type_c = 2
      else
         run_type_c = 0
      end if

      call seq_timemgr_EClockGetData(EClock, &
           calendar  = calendar_f, &
           curr_ymd  = cur_ymd,  curr_tod  = cur_tod, &
           start_ymd = case_ymd, start_tod = case_tod)

      ! The C++ side only uses this for a log line, and an INQUIRE by name on
      ! a unit that is not connected to a named file (which is what
      ! logunit_ocn is when there is no ocn_modelio.nml) is not defined to
      ! return anything in particular -- so ask whether it is open first.
      log_file_f = ' '
      if (masterproc) then
         inquire(unit=logunit_ocn, opened=exists)
         if (exists) inquire(unit=logunit_ocn, name=log_file_f)
      end if

      call to_c_chars('ocn',                 kind_c)
      call to_c_chars(trim(input_file_f),    input_file_c)
      call to_c_chars(trim(log_file_f),      log_file_c)
      call to_c_chars(trim(calendar_f),      calendar_c)

      cfg%f_comm         = int(mpicom_ocn, c_int)
      cfg%comp_id        = int(OCN_ID,     c_int)
      cfg%run_type       = run_type_c
      cfg%start_ymd      = int(cur_ymd,  c_int)
      cfg%start_tod      = int(cur_tod,  c_int)
      cfg%case_start_ymd = int(case_ymd, c_int)
      cfg%case_start_tod = int(case_tod, c_int)
      cfg%input_file     = c_loc(input_file_c(1))
      cfg%log_file       = c_loc(log_file_c(1))
      cfg%calendar       = c_loc(calendar_c(1))

      ocn_handle = emulator_create_ocn(kind_c, cfg)
      if (.not. c_associated(ocn_handle)) then
         call shr_sys_abort(subname//'ERROR: emulator_create_ocn returned a '// &
              'null handle')
      end if

      !--- hand over the grid ----------------------------------------------
      ! grid_type 0 is the structured lat-lon case, which is the only thing
      ! an ocean emulator's [1,C,ny,nx] tensor can be.  EmulatorOcn does not
      ! read the field today; it is set rather than left undefined so that a
      ! component that starts reading it sees the truth.
      grid%grid_type       = 0_c_int
      grid%nx              = int(nx,    c_int)
      grid%ny              = int(ny,    c_int)
      grid%num_local_cols  = int(lsize, c_int)
      grid%num_global_cols = int(lsize, c_int)
      grid%col_gids        = c_loc(gindex(1))
      grid%lat             = c_loc(latc(1))
      grid%lon             = c_loc(lonc(1))
      grid%area            = c_loc(areac(1))
      call emulator_set_grid_data(ocn_handle, grid)

      ! Prove the round trip rather than assuming it.  A silent disagreement
      ! here would show up much later as a transposed field: 180x360 and
      ! 360x180 agree on npts.
      if (emulator_get_nx(ocn_handle) /= nx .or. &
          emulator_get_ny(ocn_handle) /= ny .or. &
          emulator_get_num_local_cols(ocn_handle) /= lsize) then
         call shr_sys_abort(subname//'ERROR: the component does not report '// &
              'back the grid it was given')
      end if

      !--- MCT gsMap and domain --------------------------------------------
      call mct_gsMap_init(gsMap, gindex, mpicom_ocn, OCN_ID, lsize, lsize)

      call mct_gGrid_init(GGrid=ggrid, &
           CoordChars=trim(seq_flds_dom_coord), &
           OtherChars=trim(seq_flds_dom_other), lsize=lsize)
      call ocn_domain_geometry(gsMap, ggrid)

      !--- attribute vectors ------------------------------------------------
      call mct_aVect_init(x2o, rList=seq_flds_x2o_fields, lsize=lsize)
      call mct_aVect_zero(x2o)
      call mct_aVect_init(o2x, rList=seq_flds_o2x_fields, lsize=lsize)
      call mct_aVect_zero(o2x)

      ! Sized from the actual strings, not from a fixed buffer: see the
      ! header on why a 256 character copy is a silent truncation.
      call to_c_chars(trim(seq_flds_x2o_fields), x2o_fields_c)
      call to_c_chars(trim(seq_flds_o2x_fields), o2x_fields_c)
      call emulator_init_coupling_indices(ocn_handle, &
           c_loc(x2o_fields_c(1)), c_loc(o2x_fields_c(1)))

      ! rAttr is (nflds, lsize), so the first element is the base of the
      ! whole buffer.  EmulatorOcn stores these pointers but does its
      ! import and export through this cap, so they are handed over for the
      ! framework's sake rather than because the ocean reads them.
      cpl%import_data = c_loc(x2o%rAttr(1,1))
      cpl%export_data = c_loc(o2x%rAttr(1,1))
      cpl%num_imports = int(mct_aVect_nRAttr(x2o), c_int)
      cpl%num_exports = int(mct_aVect_nRAttr(o2x), c_int)
      cpl%field_size  = int(lsize, c_int)
      call emulator_setup_coupling(ocn_handle, cpl)

      !--- initialise -------------------------------------------------------
      ! Reads the initial condition, builds the channel table, the masks and
      ! the inference backend, and seeds the surface export.  Everything
      ! above has to be in place first.
      call emulator_init(ocn_handle)

      allocate(fx(lsize, N_FORCING))
      allocate(sfc(lsize, N_SURFACE))
      fx(:,:)  = 0.0_R8
      sfc(:,:) = 0.0_R8

      ! The domain mask and fraction are the emulator's ocean mask, which
      ! only exists once the initial condition has been read -- hence after
      ! emulator_init and not with the rest of the geometry.
      call ocn_domain_mct(ggrid)

      call seq_infodata_PutData(infodata, &
           ocn_present=.true., ocn_prognostic=.true., ocnrof_prognostic=.false.)
      call seq_infodata_PutData(infodata, ocn_nx=nx, ocn_ny=ny)

      !--- seed the coupler with the initial surface ------------------------
      ! The driver reads o2x before the first run() call.
      call ocn_export_mct(o2x)

      if (masterproc) then
         write(logunit_ocn,'(a,i0,a,i0,a,i0,a)') '(emulatorocn) grid: ', nx, &
              ' x ', ny, ' = ', lsize, ' cells'
         write(logunit_ocn,'(a,a)')    '(emulatorocn)   mesh           = ', &
              trim(mesh_file)
         write(logunit_ocn,'(a,a)')    '(emulatorocn)   config         = ', &
              trim(input_file_f)
         write(logunit_ocn,'(a,a,a,i0)') '(emulatorocn)   run type       = ', &
              trim(run_type), ', run_type_c = ', run_type_c
         write(logunit_ocn,'(a,l1)')   '(emulatorocn)   ifrac unweight = ', &
              flux_ifrac_unweight
         write(logunit_ocn,'(a,l1)')   '(emulatorocn)   stress unweight= ', &
              unweight_stress
         write(logunit_ocn,'(a,f6.3)') '(emulatorocn)   ocean albedo   = ', &
              ocn_albedo
         write(logunit_ocn,'(a)') '(emulatorocn) ocn_init_mct complete'
      end if

      !---------------------------------------------------------------------
      ! Restart: not wired, and this is where it would go.
      !
      ! EmulatorOcn::load_restart(RestartStore&) exists and its round trip is
      ! unit tested, but the only RestartStore implementation is
      ! MemoryRestartStore -- there is no reader or writer for a file, so
      ! there is nothing to hand it.  Rather than invent a file format here,
      ! the hook is left explicit:
      !
      !   * a `RestartStore` over SCORPIO belongs in common/src/coupling/,
      !     beside restart_state.cpp;
      !   * `emulatorocn_load_restart(handle, path)` and its `save` twin
      !     belong in ocn_f2c.cpp, next to the other ocean-specific entry
      !     points;
      !   * they are called from here (after emulator_init, before the
      !     surface is exported, so the blended state the coupler is seeded
      !     with is the restarted one) and from ocn_run_mct on the restart
      !     alarm.
      !
      ! Until then a CONTINUE or BRANCH run silently cold-starts the ocean
      ! from its initial condition: the prognostic state, both interpolation
      ! brackets, both flux accumulators and the emulator clock all reset.
      ! That is not an exact restart and it is not a small error, so it is
      ! said loudly here rather than recorded only in a document.
      !---------------------------------------------------------------------
      if (read_restart .and. masterproc) then
         write(logunit_ocn,'(a)') '(emulatorocn) *******************************'
         write(logunit_ocn,'(a)') '(emulatorocn) WARNING: this is a restart run'
         write(logunit_ocn,'(a)') '(emulatorocn) but emulatorocn has no restart'
         write(logunit_ocn,'(a)') '(emulatorocn) file reader.  The ocean state,'
         write(logunit_ocn,'(a)') '(emulatorocn) the interpolation brackets, the'
         write(logunit_ocn,'(a)') '(emulatorocn) flux accumulators and the'
         write(logunit_ocn,'(a)') '(emulatorocn) emulator clock are all being'
         write(logunit_ocn,'(a)') '(emulatorocn) cold-started from the initial'
         write(logunit_ocn,'(a)') '(emulatorocn) condition.  This run does NOT'
         write(logunit_ocn,'(a)') '(emulatorocn) continue the previous one.'
         write(logunit_ocn,'(a)') '(emulatorocn) *******************************'
      end if

      call shr_sys_flush(logunit_ocn)
      call t_stopf('emulatorocn_init')

      call shr_file_setLogUnit(shrlogunit)
      call shr_file_setLogLevel(shrloglev)

   end subroutine ocn_init_mct

   !==========================================================================
   subroutine ocn_run_mct( EClock, cdata, x2o, o2x )

      implicit none

      type(ESMF_Clock), intent(inout) :: EClock
      type(seq_cdata),  intent(inout) :: cdata
      type(mct_aVect),  intent(inout) :: x2o
      type(mct_aVect),  intent(inout) :: o2x

      integer(IN) :: shrlogunit, shrloglev
      integer     :: cur_ymd, cur_tod, dt
      logical, save :: warned_no_restart = .false.

      character(*), parameter :: subname = "(ocn_run_mct) "

      call shr_file_getLogUnit(shrlogunit)
      call shr_file_getLogLevel(shrloglev)
      call shr_file_setLogUnit(logunit_ocn)

      call seq_timemgr_EClockGetData(EClock, &
           curr_ymd=cur_ymd, curr_tod=cur_tod, dtime=dt)

      call t_startf('emulatorocn_import')
      call ocn_import_mct(x2o)
      call t_stopf('emulatorocn_import')

      ! Before run(), always.  The guard in EmulatorOcn::run_impl reads this
      ! and it is what keeps one model time from producing two emulator
      ! advances.
      call emulatorocn_set_model_time(ocn_handle, int(cur_ymd, c_int), &
           int(cur_tod, c_int))

      call t_startf('emulatorocn_run')
      call emulator_run(ocn_handle, int(dt, c_int))
      call t_stopf('emulatorocn_run')

      call t_startf('emulatorocn_export')
      call ocn_export_mct(o2x)
      call t_stopf('emulatorocn_export')

      ! The live half of the restart hook described in ocn_init_mct: say, at
      ! the moment the driver expects a restart file, that none was written.
      ! Once per run -- the alarm rings many times in a long case and a
      ! repeated paragraph in the log is how a warning gets ignored.
      if (seq_timemgr_RestartAlarmIsOn(EClock) .and. .not. warned_no_restart) then
         if (masterproc) then
            write(logunit_ocn,'(a)') subname//'WARNING: the restart alarm is '// &
                 'ringing but emulatorocn has no restart file writer, so no '// &
                 'ocean restart is being written.  A CONTINUE run from this '// &
                 'point will cold-start the ocean.  See the restart hook in '// &
                 'ocn_init_mct.'
            call shr_sys_flush(logunit_ocn)
         end if
         warned_no_restart = .true.
      end if

      call shr_file_setLogUnit(shrlogunit)
      call shr_file_setLogLevel(shrloglev)

   end subroutine ocn_run_mct

   !==========================================================================
   subroutine ocn_final_mct( EClock, cdata, x2o, o2x )

      implicit none

      type(ESMF_Clock), intent(inout) :: EClock
      type(seq_cdata),  intent(inout) :: cdata
      type(mct_aVect),  intent(inout) :: x2o
      type(mct_aVect),  intent(inout) :: o2x

      if (.not. c_associated(ocn_handle)) return

      if (masterproc) then
         write(logunit_ocn,'(a,i0,a)') '(emulatorocn) ocn_final_mct: ', &
              emulatorocn_inference_count(ocn_handle), ' emulator advances'
         call shr_sys_flush(logunit_ocn)
      end if

      call emulator_finalize(ocn_handle)

      ! Not emulator_destroy: finalize() releases the inference backend,
      ! which is everything that holds a GPU context or a loaded checkpoint,
      ! and the driver may still read this component's domain afterwards.

      if (allocated(fx))     deallocate(fx)
      if (allocated(sfc))    deallocate(sfc)
      if (allocated(latc))   deallocate(latc)
      if (allocated(lonc))   deallocate(lonc)
      if (allocated(areac))  deallocate(areac)
      if (allocated(gindex)) deallocate(gindex)

   end subroutine ocn_final_mct

   !==========================================================================
   subroutine ocn_import_mct( x2o_o )

      ! Pull the ten forcing channels out of x2o and hand one coupler step of
      ! them to the component.
      !
      ! Accumulating every coupler step, rather than sampling once at the
      ! emulator boundary, is the whole point: the emulator's flux channels
      ! are interval means over its own long step (five days for
      ! SamudrACE-E3SMv3), and the coupler recomputes its fluxes every half
      ! hour.  Reading them once at the boundary compares a five-day mean
      ! channel against a single half-hour sample.
      !
      ! What is handed over is the COUPLER's convention -- fluxes positive
      ! into the surface, stress on the ocean, precipitation in kg/m2/s.  The
      ! sign flips and the precipitation clip are applied in
      ! CouplerForcingSource::interval_mean.  Do not apply them here as well.
      !
      ! The raw-forcing path needs nothing from this cap: EmulatorOcn polls
      ! the in-process side channel itself (poll_side_channels), which is
      ! also what makes one publication count exactly once however many
      ! times run() is called.

      implicit none
      type(mct_aVect), intent(inout) :: x2o_o

      integer  :: i, j, n, ierr
      real(R8) :: w, ws, swnet, fsds, cpl_ifrac

      n = 0
      do j = 1, ny
         do i = 1, nx
            n = n + 1

            ! Un-weight with the fraction the coupler actually weighted
            ! with -- Si_ifrac, which arrives in x2o -- and not with the
            ! emulator's own prediction.  Two things follow.  With a stub
            ! ice component Si_ifrac is zero, so w is one and nothing is
            ! un-weighted at all.  And where an ice component is present the
            ! two agree only to about 4e-3, so this also removes a
            ! coupling-step lag between what the merge did and what is
            ! divided back out.
            if (flux_ifrac_unweight .and. index_x2o_Si_ifrac > 0) then
               cpl_ifrac = min(max(x2o_o%rAttr(index_x2o_Si_ifrac,n), 0.0_R8), &
                               1.0_R8)
               w = 1.0_R8 / max(1.0_R8 - cpl_ifrac, ifrac_open_floor)
            else
               w = 1.0_R8
            end if
            if (unweight_stress) then
               ws = w
            else
               ws = 1.0_R8
            end if

            fx(n,IX_TAUX)  = 0.0_R8
            fx(n,IX_TAUY)  = 0.0_R8
            fx(n,IX_PREC)  = 0.0_R8
            fx(n,IX_SNOW)  = 0.0_R8
            fx(n,IX_FLUS)  = 0.0_R8
            fx(n,IX_FSUS)  = 0.0_R8
            fx(n,IX_FLDS)  = 0.0_R8
            fx(n,IX_FSDS)  = 0.0_R8
            fx(n,IX_LHFLX) = 0.0_R8
            fx(n,IX_SHFLX) = 0.0_R8

            if (index_x2o_Foxx_taux > 0) &
                 fx(n,IX_TAUX) = ws*x2o_o%rAttr(index_x2o_Foxx_taux,n)
            if (index_x2o_Foxx_tauy > 0) &
                 fx(n,IX_TAUY) = ws*x2o_o%rAttr(index_x2o_Foxx_tauy,n)
            if (index_x2o_Foxx_lat > 0) &
                 fx(n,IX_LHFLX) = w*x2o_o%rAttr(index_x2o_Foxx_lat,n)
            if (index_x2o_Foxx_sen > 0) &
                 fx(n,IX_SHFLX) = w*x2o_o%rAttr(index_x2o_Foxx_sen,n)
            if (index_x2o_Foxx_lwup > 0) &
                 fx(n,IX_FLUS) = w*x2o_o%rAttr(index_x2o_Foxx_lwup,n)
            if (index_x2o_Faxa_lwdn > 0) &
                 fx(n,IX_FLDS) = w*x2o_o%rAttr(index_x2o_Faxa_lwdn,n)

            ! The emulator's precipitation channel is total, and its snow
            ! channel is the frozen part of that total -- so rain and snow
            ! both go into PREC and snow goes into SNOW as well.
            if (index_x2o_Faxa_rain > 0) &
                 fx(n,IX_PREC) = fx(n,IX_PREC) + &
                                 w*x2o_o%rAttr(index_x2o_Faxa_rain,n)
            if (index_x2o_Faxa_snow > 0) then
               fx(n,IX_PREC) = fx(n,IX_PREC) + &
                               w*x2o_o%rAttr(index_x2o_Faxa_snow,n)
               fx(n,IX_SNOW) = w*x2o_o%rAttr(index_x2o_Faxa_snow,n)
            end if

            ! Split the net back into a down/up pair.  FSUS comes out
            ! positive upward already, which is the emulator's convention,
            ! so CouplerForcingSource leaves its sign alone.
            if (index_x2o_Foxx_swnet > 0) then
               swnet = w*x2o_o%rAttr(index_x2o_Foxx_swnet,n)
               fsds  = swnet / (1.0_R8 - ocn_albedo)
               fx(n,IX_FSDS) = fsds
               fx(n,IX_FSUS) = fsds - swnet
            end if
         end do
      end do

      ierr = emulatorocn_accumulate_coupler_forcing(ocn_handle, &
           int(lsize, c_int), &
           fx(1,IX_TAUX), fx(1,IX_TAUY), fx(1,IX_PREC),  fx(1,IX_SNOW), &
           fx(1,IX_FLUS), fx(1,IX_FSUS), fx(1,IX_FLDS),  fx(1,IX_FSDS), &
           fx(1,IX_LHFLX), fx(1,IX_SHFLX))
      if (ierr /= 0) call shr_sys_abort('(ocn_import_mct) ERROR: '// &
           'accumulate_coupler_forcing failed; see stderr for the C++ message')

   end subroutine ocn_import_mct

   !==========================================================================
   subroutine ocn_export_mct( o2x_o )

      implicit none
      type(mct_aVect), intent(inout) :: o2x_o

      integer :: i, j, n, ierr

      ierr = emulatorocn_get_surface(ocn_handle, int(lsize, c_int), &
           sfc(1,IX_SST),  sfc(1,IX_SSS),  sfc(1,IX_U),    sfc(1,IX_V), &
           sfc(1,IX_SSH),  sfc(1,IX_DHDX), sfc(1,IX_DHDY), sfc(1,IX_IFRAC))
      if (ierr /= 0) call shr_sys_abort('(ocn_export_mct) ERROR: '// &
           'get_surface failed; see stderr for the C++ message')

      n = 0
      do j = 1, ny
         do i = 1, nx
            n = n + 1
            if (index_o2x_So_t    > 0) o2x_o%rAttr(index_o2x_So_t,   n) = sfc(n,IX_SST)
            if (index_o2x_So_s    > 0) o2x_o%rAttr(index_o2x_So_s,   n) = sfc(n,IX_SSS)
            if (index_o2x_So_u    > 0) o2x_o%rAttr(index_o2x_So_u,   n) = sfc(n,IX_U)
            if (index_o2x_So_v    > 0) o2x_o%rAttr(index_o2x_So_v,   n) = sfc(n,IX_V)
            if (index_o2x_So_ssh  > 0) o2x_o%rAttr(index_o2x_So_ssh, n) = sfc(n,IX_SSH)
            if (index_o2x_So_dhdx > 0) o2x_o%rAttr(index_o2x_So_dhdx,n) = sfc(n,IX_DHDX)
            if (index_o2x_So_dhdy > 0) o2x_o%rAttr(index_o2x_So_dhdy,n) = sfc(n,IX_DHDY)
            ! The emulator carries its own sea ice internally and reports no
            ! freeze/melt potential, so nothing is offered to a sea ice
            ! model.  Its predicted ice fraction (sfc(:,IX_IFRAC)) has no
            ! o2x field to travel in; an emulated atmosphere gets it through
            ! the component's own side channel instead
            ! (EmulatorOcn::publish_side_channels).
            if (index_o2x_Fioo_q  > 0) o2x_o%rAttr(index_o2x_Fioo_q, n) = 0.0_R8
         end do
      end do

      call ocn_scan_avect(o2x_o, 'o2x')

   end subroutine ocn_export_mct

   !==========================================================================
   subroutine ocn_scan_avect( av, label )

      ! Report any coupler field leaving the emulator that is not a finite,
      ! plausibly physical number.  A NaN or a 1e30 here is invisible until
      ! it surfaces a dozen routines later as a negative absolute temperature
      ! in the microphysics, which is a bad place to start looking.

      implicit none
      type(mct_aVect) , intent(in) :: av
      character(len=*), intent(in) :: label

      integer  :: k, n, nbad
      real(R8) :: v
      character(len=64) :: fname

      do k = 1, mct_aVect_nRAttr(av)
         nbad = 0
         do n = 1, mct_aVect_lsize(av)
            v = av%rAttr(k,n)
            ! v == v is the NaN test, and the point of it: a compiler that
            ! warns about comparing reals for equality is right in general
            ! and wrong here.  (ieee_is_nan would need ieee_arithmetic,
            ! which not every toolchain E3SM builds on provides.)
            if (.not. (v == v) .or. abs(v) > 1.0e20_R8) nbad = nbad + 1
         end do
         if (nbad > 0) then
            fname = mct_aVect_getRList2c(k, av)
            write(logunit_ocn,'(a,i8,a)') '(ocn_scan_avect) '//trim(label)// &
                 ' '//trim(fname)//': ', nbad, &
                 ' non-finite or out of range values'
            call shr_sys_flush(logunit_ocn)
         end if
      end do

   end subroutine ocn_scan_avect

   !==========================================================================
   subroutine ocn_domain_geometry( gsMap, dom_ocn )

      ! Coordinates and areas.  mask and frac are filled later, by
      ! ocn_domain_mct, because they come from the emulator's ocean mask and
      ! that does not exist until the initial condition has been read.

      implicit none
      type(mct_gsMap), intent(in)    :: gsMap
      type(mct_gGrid), intent(inout) :: dom_ocn

      integer , pointer :: idata(:)
      ! POINTER, not allocatable: mct_gGrid_importRAttr's dummy is a pointer,
      ! so an allocatable actual argument does not match the generic and the
      ! error gfortran gives ("no specific subroutine for the generic") says
      ! nothing about which of the four arguments is wrong.
      real(R8), pointer     :: data(:)

      allocate(data(lsize))

      call mct_gsMap_orderedPoints(gsMap, my_task, idata)
      call mct_gGrid_importIAttr(dom_ocn, 'GlobGridNum', idata, lsize)

      ! -9999 first, so a field this routine forgets is obviously wrong
      ! rather than plausibly zero.  aream is filled by the driver from the
      ! mapping files and must not be left at a real-looking value.
      data(:) = -9999.0_R8
      call mct_gGrid_importRAttr(dom_ocn, "lat"  , data, lsize)
      call mct_gGrid_importRAttr(dom_ocn, "lon"  , data, lsize)
      call mct_gGrid_importRAttr(dom_ocn, "area" , data, lsize)
      call mct_gGrid_importRAttr(dom_ocn, "aream", data, lsize)
      data(:) = 0.0_R8
      call mct_gGrid_importRAttr(dom_ocn, "mask" , data, lsize)
      call mct_gGrid_importRAttr(dom_ocn, "frac" , data, lsize)

      data(:) = lonc(:)
      call mct_gGrid_importRAttr(dom_ocn, "lon" , data, lsize)
      data(:) = latc(:)
      call mct_gGrid_importRAttr(dom_ocn, "lat" , data, lsize)
      data(:) = areac(:)
      call mct_gGrid_importRAttr(dom_ocn, "area", data, lsize)

      deallocate(data)
      if (associated(idata)) deallocate(idata)

   end subroutine ocn_domain_geometry

   !==========================================================================
   subroutine ocn_domain_mct( dom_ocn )

      ! The ocean fraction and mask.
      !
      ! Unlike an emulated atmosphere the fraction here is not 1 everywhere:
      ! this grid covers the whole globe and only part of it is ocean.
      !
      ! The fraction is the emulator's ocean mask, and it is BINARY rather
      ! than the continuous sea-surface fraction the checkpoint also carries.
      ! That is the coupler's convention, not a simplification: when the
      ! atmosphere and ocean grids differ, seq_domain_mct derives the ocean
      ! fraction on the atmosphere grid by mapping this domain's *mask*, and
      ! then requires it to equal one minus the land model's fraction.  A
      ! continuous frac beside a binary mask fails that check on every
      ! coastal cell.
      !
      ! It is also the emulator's mask and not the SCRIP file's grid_imask.
      ! The two describe different things: grid_imask describes the mesh,
      ! the emulator's mask describes where the network's state means
      ! anything at all.  Taking it from the component is what keeps the
      ! coupler's idea of the ocean and the checkpoint's from drifting apart.

      implicit none
      type(mct_gGrid), intent(inout) :: dom_ocn

      integer  :: n, ierr, nocn
      real(R8), pointer :: data(:)   ! pointer: see ocn_domain_geometry

      allocate(data(lsize))

      ierr = emulatorocn_get_ocean_mask(ocn_handle, int(lsize, c_int), data)
      if (ierr /= 0) call shr_sys_abort('(ocn_domain_mct) ERROR: the '// &
           'component has no ocean mask; see stderr for the C++ message')

      nocn = 0
      do n = 1, lsize
         if (data(n) > 0.5_R8) then
            data(n) = 1.0_R8
            nocn = nocn + 1
         else
            data(n) = 0.0_R8
         end if
      end do

      call mct_gGrid_importRAttr(dom_ocn, "frac", data, lsize)
      call mct_gGrid_importRAttr(dom_ocn, "mask", data, lsize)

      ! The footprint in a log line.  This is how a mask discrepancy between
      ! the coupler and the checkpoint gets noticed at all -- a global mean
      ! hides it completely.
      if (masterproc) then
         write(logunit_ocn,'(a,i0,a,i0,a)') '(emulatorocn) ocean mask: ', &
              nocn, ' of ', lsize, ' cells are ocean'
      end if

      deallocate(data)

      ! Deliberately NOT publishing this mesh to the Fortran sea-ice
      ! emulator the way eocn does (shr_emul_ice_put_grid).  The C++ ocean
      ! publishes its ice fraction through the component framework's own
      ! side-channel registry, and reaching into the Fortran tree's global
      ! module state from here would give a C++/Fortran pair two different
      ! ways to exchange one field.

   end subroutine ocn_domain_mct

   !==========================================================================
   subroutine ocn_read_config( filename, mesh_file )

      ! Pull the mesh path out of ocn_in.
      !
      ! ocn_in is not a Fortran namelist: OceanConfig::from_file and
      ! InferenceConfig::from_file both read the same line-oriented
      ! `key: value` file, and both ignore any key they do not recognise.
      ! So the Fortran cap reads its one setting out of the same file rather
      ! than opening a second one, and the C++ side ignores the line.
      !
      ! HONEST LIMITATION: emulatorocn's buildnml does not write `mesh_file`
      ! yet, and it *refuses* an unrecognised key in user_nl_emulatorocn, so
      ! today this line can only be added by hand to the generated
      ! RUNDIR/ocn_in.  Making it settable is one entry in `_COMPONENT_KEYS`
      ! in emulatorocn/cime_config/buildnml plus an EMULATOROCN_MESH_FILE xml
      ! variable; both are out of scope for this file.  The abort below says
      ! so rather than leaving the reader to guess.

      implicit none
      character(len=*), intent(in)  :: filename
      character(len=*), intent(out) :: mesh_file

      integer :: nu, ios, cut, i, j
      character(len=CL) :: line, key, value
      character(*), parameter :: subname = '(ocn_read_config) '

      mesh_file = ' '

      nu = shr_file_getUnit()
      open(nu, file=trim(filename), status='old', action='read', iostat=ios)
      if (ios /= 0) then
         call shr_file_freeUnit(nu)
         call shr_sys_abort(subname//'ERROR: cannot open '//trim(filename))
      end if

      do
         read(nu, '(a)', iostat=ios) line
         if (ios /= 0) exit

         ! '#' and '!' start a comment, matching the C++ parser.
         cut = scan(line, '#!')
         if (cut > 0) line = line(1:cut-1)

         cut = index(line, ':')
         if (cut <= 1) cycle
         key   = adjustl(line(1:cut-1))
         value = adjustl(line(cut+1:))

         ! Strip a matched quote pair, again matching the C++ parser.
         i = len_trim(key)
         j = len_trim(value)
         if (j >= 2) then
            if ((value(1:1) == '''' .and. value(j:j) == '''') .or. &
                (value(1:1) == '"'  .and. value(j:j) == '"')) then
               value = value(2:j-1)
            end if
         end if

         if (key(1:i) == 'mesh_file') mesh_file = trim(adjustl(value))
      end do

      close(nu)
      call shr_file_freeUnit(nu)

      if (len_trim(mesh_file) == 0) then
         call shr_sys_abort(subname//'ERROR: '//trim(filename)//' has no '// &
              '"mesh_file:" line.  emulatorocn needs a SCRIP mesh to build '// &
              'its MCT grid and domain; buildnml does not write the key yet, '// &
              'so add e.g. "mesh_file: <DIN_LOC_ROOT>/share/meshes/'// &
              'gaussian_180x360_latlon.scrip.20260127.nc" to RUNDIR/ocn_in.')
      end if

   end subroutine ocn_read_config

   !==========================================================================
   subroutine ocn_read_scrip_mesh( filename )

      ! Read the SCRIP mesh: grid_dims, the cell centres and the cell areas.
      !
      ! Serial netCDF on purpose.  The component is serial (see the header),
      ! the file is a few megabytes, and PIO here would mean either porting
      ! eocnIO.F90's 77 KB of generic helpers or writing a second set -- for
      ! one read of one small file.
      !
      ! Conventions, from the file itself: grid_center_lat/lon are degrees,
      ! grid_area is steradians, and grid_dims is (nx, ny) in Fortran
      ! storage order -- so cells run longitude-fastest.  MCT's domain wants
      ! degrees and steradians, and EmulatorOcn indexes j*nx + i, so all
      ! three agree and nothing is converted.  If a future mesh carries
      ! radians this is where it would have to be caught; the range check
      ! below is what would catch it.

      implicit none
      character(len=*), intent(in) :: filename

      integer :: ncid, varid, dimid, gsize, n
      integer :: grid_dims(2)
      character(*), parameter :: subname = '(ocn_read_scrip_mesh) '

      if (masterproc) then
         write(logunit_ocn,'(a)') subname//'reading '//trim(filename)
         call shr_sys_flush(logunit_ocn)
      end if

      call nc_check(nf90_open(trim(filename), nf90_nowrite, ncid), &
           subname//'open '//trim(filename))

      call nc_check(nf90_inq_dimid(ncid, 'grid_size', dimid), &
           subname//'inq dim grid_size')
      call nc_check(nf90_inquire_dimension(ncid, dimid, len=gsize), &
           subname//'inquire dim grid_size')

      call nc_check(nf90_inq_varid(ncid, 'grid_dims', varid), &
           subname//'inq var grid_dims')
      call nc_check(nf90_get_var(ncid, varid, grid_dims), &
           subname//'get grid_dims')

      nx    = grid_dims(1)
      ny    = grid_dims(2)
      lsize = gsize

      if (nx <= 0 .or. ny <= 0 .or. nx*ny /= gsize) then
         call shr_sys_abort(subname//'ERROR: grid_dims and grid_size in '// &
              trim(filename)//' disagree; emulatorocn needs a structured '// &
              'lat-lon mesh whose grid_dims multiply to grid_size')
      end if

      allocate(lonc(lsize), latc(lsize), areac(lsize), gindex(lsize))

      call nc_check(nf90_inq_varid(ncid, 'grid_center_lon', varid), &
           subname//'inq var grid_center_lon')
      call nc_check(nf90_get_var(ncid, varid, lonc), &
           subname//'get grid_center_lon')

      call nc_check(nf90_inq_varid(ncid, 'grid_center_lat', varid), &
           subname//'inq var grid_center_lat')
      call nc_check(nf90_get_var(ncid, varid, latc), &
           subname//'get grid_center_lat')

      call nc_check(nf90_inq_varid(ncid, 'grid_area', varid), &
           subname//'inq var grid_area')
      call nc_check(nf90_get_var(ncid, varid, areac), &
           subname//'get grid_area')

      call nc_check(nf90_close(ncid), subname//'close '//trim(filename))

      ! Degrees, not radians.  A radian mesh would read as a 6-degree-wide
      ! world, every cell would map to the same handful of atmosphere cells,
      ! and nothing would be NaN.
      if (maxval(abs(latc)) <= 1.6_R8) then
         call shr_sys_abort(subname//'ERROR: grid_center_lat in '// &
              trim(filename)//' spans less than 1.6 -- it looks like '// &
              'radians.  emulatorocn requires a SCRIP mesh in degrees.')
      end if

      ! 1-based global ids, in the mesh's own order.  Serial, so the local
      ! set is the global set.
      do n = 1, lsize
         gindex(n) = int(n, c_int)
      end do

   end subroutine ocn_read_scrip_mesh

   !==========================================================================
   subroutine nc_check( status, what )

      implicit none
      integer,          intent(in) :: status
      character(len=*), intent(in) :: what

      if (status /= nf90_noerr) then
         call shr_sys_abort('(emulatorocn) netCDF error on '//trim(what)// &
              ': '//trim(nf90_strerror(status)))
      end if

   end subroutine nc_check

   !==========================================================================
   subroutine to_c_chars( str, cstr )

      ! A null-terminated C char array sized from the string, allocated in
      ! the CALLER's scope so the pointer handed to C outlives the call.
      !
      ! This is deliberately not coupler_types::to_c_string used through
      ! create_config: see the header on why that returns dangling pointers.
      ! It is also an array rather than a `character(kind=c_char,len=n)`
      ! scalar, because C_LOC on a character scalar of length > 1 is not
      ! standard-conforming -- it happens to work on gfortran, and is one of
      ! the things that makes a cap compile on one toolchain and not another.

      implicit none
      character(len=*), intent(in) :: str
      character(kind=c_char), allocatable, target, intent(out) :: cstr(:)

      integer :: i, n

      n = len_trim(str)
      allocate(cstr(n+1))
      do i = 1, n
         cstr(i) = str(i:i)
      end do
      cstr(n+1) = c_null_char

   end subroutine to_c_chars

end module ocn_comp_mct
