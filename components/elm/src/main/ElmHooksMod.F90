module ElmHooksMod

  !------------------------------------------------------------------------------
  ! ELM host adapter for named hooks (RFC 0001): one per component, not per site.
  ! Maps the namelist group hooks_nl onto the shared keys (mode, package,
  ! on_error), creates one hook per configured site on every MPI task, and hands
  ! the handles to the site adapters (e.g. StomatalHookMod).
  !
  !   &hooks_nl
  !     hook_sites     = 'elm.photosynthesis.stomatal_conductance'
  !     hook_modes     = 'shadow'                     ! off | shadow | replace
  !     hook_packages  = '/path/to/package'
  !     hook_contracts = '/path/to/stomatal_conductance.yaml'
  !     hook_on_error  = 'auto'                       ! auto | abort | native
  !     hook_python_path = '/path/to/site-packages'
  !     hook_python_home = '/path/to/python/prefix'   ! exported as PYTHONHOME before the interpreter starts
  !   /
  !
  ! Compiled to an empty module unless ELM_NAMED_HOOKS is defined. Without the
  ! group in lnd_in, or with mode 'off', no hook is created and the model is
  ! bit-for-bit the default build.
  !------------------------------------------------------------------------------

#ifdef ELM_NAMED_HOOKS
  use iso_c_binding  , only : c_int, c_null_char
  use shr_kind_mod   , only : r8 => shr_kind_r8
  use shr_log_mod    , only : errMsg => shr_log_errMsg
  use abortutils     , only : endrun
  use elm_varctl     , only : iulog
  use named_hooks_mod, only : named_hook_t, hook_create, hook_active, hook_provenance, &
                              hook_error_message
  implicit none
  private

  public :: elm_hooks_readnl    ! read hooks_nl and create the hooks
  public :: elm_hook_index      ! index of a site in elm_hooks, 0 if not configured or off

  integer, parameter, public :: max_hooks = 8
  type(named_hook_t), public, save :: elm_hooks(max_hooks)
  integer           , public, save :: num_hooks = 0
  character(len=128), save :: sites(max_hooks) = ' '

  ! The sites ELM implements, each with the contract version its code was written for.
  character(len=160), parameter :: site_keys(1) = [ character(len=160) :: &
       'elm.photosynthesis.stomatal_conductance@1' ]

contains

  !------------------------------------------------------------------------------
  subroutine elm_hooks_readnl( NLFilename )
    !
    ! !USES:
    use spmdMod       , only : masterproc, mpicom
    use fileutils     , only : getavu, relavu, opnfil
    use shr_nl_mod    , only : shr_nl_find_group_name
    use shr_mpi_mod   , only : shr_mpi_bcast
    !
    ! !ARGUMENTS:
    character(len=*), intent(in) :: NLFilename ! Namelist filename
    !
    ! !LOCAL VARIABLES:
    integer :: ierr, unitn, i, k
    logical :: any_active
    character(len=160) :: key
    character(len=128) :: hook_sites(max_hooks)
    character(len=16)  :: hook_modes(max_hooks)
    character(len=16)  :: hook_on_error(max_hooks)
    character(len=512) :: hook_packages(max_hooks)
    character(len=512) :: hook_contracts(max_hooks)
    character(len=1024):: hook_python_path
    character(len=1024):: hook_python_home

    interface
       integer(c_int) function c_setenv(name, value, overwrite) bind(C, name='setenv')
         use iso_c_binding, only : c_int, c_char
         character(kind=c_char), intent(in) :: name(*), value(*)
         integer(c_int), value :: overwrite
       end function c_setenv
    end interface
    !-----------------------------------------------------------------------

    namelist / hooks_nl / hook_sites, hook_modes, hook_packages, hook_contracts, &
                          hook_on_error, hook_python_path, hook_python_home

    hook_sites(:)     = ' '
    hook_modes(:)     = 'off'
    hook_on_error(:)  = 'auto'    ! abort in replace, native in shadow
    hook_packages(:)  = ' '
    hook_contracts(:) = ' '
    hook_python_path  = ' '
    hook_python_home  = ' '

    if ( masterproc ) then
       unitn = getavu()
       call opnfil (NLFilename, unitn, 'F')
       call shr_nl_find_group_name(unitn, 'hooks_nl', status=ierr)
       if (ierr == 0) then
          read(unitn, hooks_nl, iostat=ierr)
          if (ierr /= 0) then
             call endrun(msg="ERROR reading hooks_nl namelist"//errmsg(__FILE__, __LINE__))
          end if
       end if
       call relavu( unitn )
    end if
    do i = 1, max_hooks
       call shr_mpi_bcast(hook_sites(i), mpicom)
       call shr_mpi_bcast(hook_modes(i), mpicom)
       call shr_mpi_bcast(hook_on_error(i), mpicom)
       call shr_mpi_bcast(hook_packages(i), mpicom)
       call shr_mpi_bcast(hook_contracts(i), mpicom)
    end do
    call shr_mpi_bcast(hook_python_path, mpicom)
    call shr_mpi_bcast(hook_python_home, mpicom)

    ! The embedded interpreter cannot find its standard library from e3sm.exe. Set
    ! PYTHONHOME only if a hook will be created, and never over a value that is
    ! already in the environment (overwrite = 0).
    any_active = .false.
    do i = 1, max_hooks
       if (len_trim(hook_sites(i)) > 0 .and. trim(hook_modes(i)) /= 'off') any_active = .true.
    end do
    if (any_active .and. len_trim(hook_python_home) > 0) then
       ierr = c_setenv('PYTHONHOME'//c_null_char, trim(hook_python_home)//c_null_char, 0_c_int)
    end if

    ! Every task owns its hooks (and, for python packages, its interpreter).
    ! A hook whose mode is off is not created at all.
    num_hooks = 0
    do i = 1, max_hooks
       if (len_trim(hook_sites(i)) == 0 .or. trim(hook_modes(i)) == 'off') cycle
       num_hooks = num_hooks + 1
       sites(num_hooks) = hook_sites(i)
       call hook_create(elm_hooks(num_hooks), trim(hook_contracts(i)), trim(hook_modes(i)), &
            trim(hook_packages(i)), trim(hook_on_error(i)), trim(hook_python_path), ierr)
       if (ierr /= 0) then
          call endrun(msg="ERROR creating hook "//trim(hook_sites(i))//": "// &
               trim(hook_error_message())//errmsg(__FILE__, __LINE__))
       end if
       ! The code at each site is written against one version of its contract. The
       ! provenance starts with the contract's key "site@version" and a blank, so a
       ! contract (and hence a package) at another version is refused.
       key = ' '
       do k = 1, size(site_keys)
          if (index(site_keys(k), trim(hook_sites(i))//'@') == 1) key = site_keys(k)
       end do
       if (len_trim(key) == 0) then
          call endrun(msg="ERROR hook_sites: ELM has no hook site "//trim(hook_sites(i))// &
               errmsg(__FILE__, __LINE__))
       end if
       if (index(hook_provenance(elm_hooks(num_hooks)), trim(key)//' ') /= 1) then
          call endrun(msg="ERROR hook_contracts entry is not "//trim(key)//", which ELM implements"// &
               errmsg(__FILE__, __LINE__))
       end if
       if (masterproc) write(iulog,*) 'named hook: ', trim(hook_provenance(elm_hooks(num_hooks)))
    end do
    if (masterproc .and. num_hooks == 0) write(iulog,*) 'named hooks: none active'

  end subroutine elm_hooks_readnl

  !------------------------------------------------------------------------------
  integer function elm_hook_index( site )
    character(len=*), intent(in) :: site
    integer :: i
    elm_hook_index = 0
    do i = 1, num_hooks
       if (trim(sites(i)) == trim(site)) elm_hook_index = i
    end do
  end function elm_hook_index
#endif

end module ElmHooksMod
