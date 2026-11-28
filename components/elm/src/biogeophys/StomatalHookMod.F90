module StomatalHookMod

  !------------------------------------------------------------------------------
  ! Site adapter for the named hook elm.photosynthesis.stomatal_conductance@1
  ! (RFC 0001; contract in biogeophys/hooks/stomatal_conductance.yaml).
  !
  ! Called from Photosynthesis after the native ci/gs solve. It gathers the
  ! daytime leaves of the filtered patches into contiguous arrays, calls the
  ! hook once, and scatters back according to the mode:
  !   off     : not called (the caller tests hook_active); nothing changes
  !   shadow  : raw hook gs goes to gs_diag only; gs_mol, rs_z, ci_z untouched
  !   replace : where the mask holds, gs_mol/rs_z/ci_z are recomputed from the
  !             hook gs with the native statements (including min(.., rsmax0));
  !             elsewhere the native values stay
  !
  ! Plain arrays only, so that the same file is unit-tested outside ELM
  ! (biogeophys/hooks/tests). Compiled to an empty module unless
  ! ELM_NAMED_HOOKS is defined.
  !------------------------------------------------------------------------------

#ifdef ELM_NAMED_HOOKS
#ifdef _OPENACC
#error "ELM_NAMED_HOOKS: a hook is a host call and cannot be made from an acc routine; see hooks/stomatal_conductance.yaml"
#endif
  use shr_kind_mod   , only : r8 => shr_kind_r8
  use named_hooks_mod, only : named_hook_t, hook_active, hook_mode, hook_set_input, &
                              hook_set_param, hook_run, hook_get_output, &
                              hook_error_message, HOOK_REPLACE
  implicit none
  private

  public :: stomatal_hook_site

  real(r8), parameter, public :: gs_floor = 1._r8   ! umol H2O/m**2/s, as in bbb = max(bbbopt*btran, 1)

  ! Counters for this MPI task (updated inside critical sections).
  type, public :: stomatal_hook_stats_type
     integer(kind=8) :: calls     = 0   ! hook_run calls (one per leaf class per leaf-temperature iteration)
     integer(kind=8) :: points    = 0   ! leaves sent
     integer(kind=8) :: valid     = 0   ! leaves where the hook claimed validity
     integer(kind=8) :: committed = 0   ! leaves whose gs was replaced
     integer(kind=8) :: floor_hit = 0   ! limiter: gs raised to gs_floor
     integer(kind=8) :: rsmax_hit = 0   ! limiter: rs capped at rsmax0
     integer(kind=8) :: fallbacks = 0   ! batches that fell back to native (on_error = native)
  end type stomatal_hook_stats_type
  type(stomatal_hook_stats_type), public, save :: stomatal_hook_stats

contains

  !------------------------------------------------------------------------------
  subroutine stomatal_hook_site(hook, begp, endp, begt, fn, filterp, sunlit, rsmax0, rgas, missing, &
       topounit, nrad, c3flag, par_z, an, gb_mol, cair, eair, esat_tv, pbot, tgcm, t_veg, btran, &
       gs_mol, rs_z, ci_z, gs_diag, ierr, errmsg, log_unit)
    !
    ! !ARGUMENTS:
    type(named_hook_t), intent(in)    :: hook
    integer           , intent(in)    :: begp, endp, begt   ! patch bounds, first topounit
    integer           , intent(in)    :: fn                 ! size of patch filter
    integer           , intent(in)    :: filterp(:)         ! patch filter (first fn entries used)
    logical           , intent(in)    :: sunlit             ! sunlit (true) or shaded (false) leaves
    real(r8)          , intent(in)    :: rsmax0             ! maximum stomatal resistance (s/m)
    real(r8)          , intent(in)    :: rgas               ! universal gas constant (J/K/kmole)
    real(r8)          , intent(in)    :: missing            ! value for gs_diag where the hook has no answer (spval)
    integer           , intent(in)    :: topounit(begp:)    ! topounit of each patch
    integer           , intent(in)    :: nrad(begp:)        ! number of canopy layers above snow
    logical           , intent(in)    :: c3flag(begp:)      ! true if C3
    real(r8)          , intent(in)    :: par_z(begp:,:)     ! absorbed PAR per unit LAI (W/m**2)
    real(r8)          , intent(in)    :: an(begp:,:)        ! net leaf photosynthesis (umol CO2/m**2/s)
    real(r8)          , intent(in)    :: gb_mol(begp:)      ! leaf boundary layer conductance (umol H2O/m**2/s)
    real(r8)          , intent(in)    :: cair(begp:)        ! atmospheric CO2 partial pressure (Pa)
    real(r8)          , intent(in)    :: eair(begp:)        ! vapor pressure of canopy air (Pa)
    real(r8)          , intent(in)    :: esat_tv(begp:)     ! saturation vapor pressure at t_veg (Pa)
    real(r8)          , intent(in)    :: pbot(begt:)        ! atmospheric pressure (Pa) [topounit]
    real(r8)          , intent(in)    :: tgcm(begp:)        ! air temperature at reference height (K)
    real(r8)          , intent(in)    :: t_veg(begp:)       ! vegetation temperature (K)
    real(r8)          , intent(in)    :: btran(begp:)       ! transpiration wetness factor (0 to 1)
    real(r8)          , intent(inout) :: gs_mol(begp:,:)    ! leaf stomatal conductance (umol H2O/m**2/s)
    real(r8)          , intent(inout) :: rs_z(begp:,:)      ! leaf stomatal resistance (s/m)
    real(r8)          , intent(inout) :: ci_z(begp:,:)      ! intracellular leaf CO2 (Pa)
    real(r8)          , intent(inout) :: gs_diag(begp:)     ! raw hook gs, layer 1 (umol H2O/m**2/s)
    integer           , intent(out)   :: ierr               ! 0 = ok; otherwise the caller should endrun(errmsg)
    character(len=*)  , intent(out)   :: errmsg
    integer, optional , intent(in)    :: log_unit           ! if > 0, counters are written there at calls 1, 2, 4, 8, ...
    !
    ! !LOCAL VARIABLES:
    integer  :: f, p, t, iv, n, i, ie, nvalid, ncommit, nfloor, nrsmax
    integer  :: ip(fn*size(par_z,2)), il(fn*size(par_z,2))  ! patch and layer of each gathered leaf
    real(r8), dimension(fn*size(par_z,2)) :: x_an, x_cs, x_ea, x_esat, x_gb, x_pbot, &
                                             x_tveg, x_btran, x_par, x_c3, y_gs, y_valid
    real(r8) :: cf, gs
    logical  :: ok
    !------------------------------------------------------------------------------

    ierr = 0
    errmsg = ' '
    if (.not. hook_active(hook)) return

    ! Gather: the same loop nest and the same tests as the native code. A leaf
    ! is sent if its patch is in the filter, its layer is above snow, and it is
    ! day. Night leaves keep the native rs and have no hook diagnostic.

    n = 0
    do f = 1, fn
       p = filterp(f)
       t = topounit(p)
       gs_diag(p) = missing
       do iv = 1, nrad(p)
          if (par_z(p,iv) > 0._r8) then
             n = n + 1
             ip(n) = p
             il(n) = iv
             x_an(n)    = an(p,iv)
             x_cs(n)    = max(cair(p) - 1.4_r8/gb_mol(p) * an(p,iv) * pbot(t), 1.e-06_r8)
             x_ea(n)    = min(eair(p), esat_tv(p))
             x_esat(n)  = esat_tv(p)
             x_gb(n)    = gb_mol(p)
             x_pbot(n)  = pbot(t)
             x_tveg(n)  = t_veg(p)
             x_btran(n) = btran(p)
             x_par(n)   = par_z(p,iv)
             x_c3(n)    = merge(1._r8, 0._r8, c3flag(p))
          end if
       end do
    end do

    ! One host call for the whole batch. The hook object and its buffers are
    ! shared by the threads of this task, and ELM calls CanopyFluxes inside an
    ! OpenMP loop over clumps, so the call is serialised here.

    !$OMP CRITICAL (elm_named_hook_stomatal)
    ie = 0
    call put('an', x_an);     call put('cs', x_cs);       call put('ea', x_ea)
    call put('esat', x_esat); call put('gb', x_gb);       call put('pbot', x_pbot)
    call put('tveg', x_tveg); call put('btran', x_btran); call put('par', x_par)
    call put('c3', x_c3)
    if (ie == 0) call hook_set_param(hook, 'sunlit', merge(1._r8, 0._r8, sunlit), ie)
    ok = .false.
    if (ie == 0) call hook_run(hook, n, ok, ie)     ! ie /= 0: on_error = abort, or a contract violation
    if (ie == 0) call hook_get_output(hook, 'gs', y_gs(1:n), ie)
    if (ie == 0) call hook_get_output(hook, 'valid', y_valid(1:n), ie)
    if (ie /= 0) errmsg = hook_error_message()
    if (ie == 0) then
       stomatal_hook_stats%calls  = stomatal_hook_stats%calls + 1
       stomatal_hook_stats%points = stomatal_hook_stats%points + n
       if (.not. ok) stomatal_hook_stats%fallbacks = stomatal_hook_stats%fallbacks + 1
    end if
    !$OMP END CRITICAL (elm_named_hook_stomatal)
    ierr = ie
    if (ierr /= 0) return

    nvalid = 0; ncommit = 0; nfloor = 0; nrsmax = 0

    ! Scatter. hook_run has already zeroed the mask if the batch fell back.

    do i = 1, n
       if (y_valid(i) /= 1._r8) cycle
       p = ip(i)
       iv = il(i)
       t = topounit(p)
       if (iv == 1) gs_diag(p) = y_gs(i)                 ! raw, before limiters (shadow and replace)
       nvalid = nvalid + 1
       if (hook_mode(hook) /= HOOK_REPLACE) cycle

       gs_mol(p,iv) = y_gs(i)
       if (gs_mol(p,iv) < gs_floor) then                 ! limiter 1: positivity (ci_z divides by gs)
          gs_mol(p,iv) = gs_floor
          nfloor = nfloor + 1
       end if

       ! The native statements of Photosynthesis, applied to the committed gs.
       ci_z(p,iv) = cair(p) - an(p,iv) * pbot(t) * (1.4_r8*gs_mol(p,iv)+1.6_r8*gb_mol(p)) / (gb_mol(p)*gs_mol(p,iv))
       cf = pbot(t)/(rgas*1.e-3_r8*tgcm(p))*1.e06_r8
       gs = gs_mol(p,iv) / cf
       if (1._r8/gs > rsmax0) nrsmax = nrsmax + 1
       rs_z(p,iv) = min(1._r8/gs, rsmax0)                ! limiter 2: the native cap
       ncommit = ncommit + 1
    end do

    !$OMP CRITICAL (elm_named_hook_stomatal)
    stomatal_hook_stats%valid     = stomatal_hook_stats%valid + nvalid
    stomatal_hook_stats%committed = stomatal_hook_stats%committed + ncommit
    stomatal_hook_stats%floor_hit = stomatal_hook_stats%floor_hit + nfloor
    stomatal_hook_stats%rsmax_hit = stomatal_hook_stats%rsmax_hit + nrsmax
    if (present(log_unit)) then
       if (log_unit > 0 .and. iand(stomatal_hook_stats%calls, stomatal_hook_stats%calls - 1) == 0) then
          write(log_unit,'(a,7(1x,i0))') ' named hook elm.photosynthesis.stomatal_conductance: '// &
               'calls points valid committed floor_hit rsmax_hit fallbacks =', stomatal_hook_stats
       end if
    end if
    !$OMP END CRITICAL (elm_named_hook_stomatal)

  contains

    subroutine put(name, x)
      character(len=*), intent(in) :: name
      real(r8)        , intent(in), contiguous :: x(:)
      if (ie == 0) call hook_set_input(hook, name, x(1:n), ie)
    end subroutine put


  end subroutine stomatal_hook_site
#endif

end module StomatalHookMod
