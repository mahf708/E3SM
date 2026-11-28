! Unit test of ELM's site adapter for the named hook
! elm.photosynthesis.stomatal_conductance@1 (StomatalHookMod.F90, compiled as is).
!
! Synthetic patch arrays with ELM's shapes: patches begp:endp that do not start
! at 1, a filter that skips patches, a ragged number of canopy layers (nrad),
! night layers, respiring leaves (an < 0), topounit-indexed pressure. "Native"
! values are filled in first; the hook then runs in each mode through the real
! runtime and python backend.
program test_stomatal_hook
  use shr_kind_mod   , only : r8 => shr_kind_r8
  use named_hooks_mod
  use StomatalHookMod, only : stomatal_hook_site, stomatal_hook_stats, stomatal_hook_stats_type, gs_floor
  implicit none

  integer , parameter :: begp = 11, endp = 22, begt = 3, endt = 5, nlev = 2
  real(r8), parameter :: rsmax0 = 2.e4_r8, rgas = 8314.46261815324_r8, spval = 1.e36_r8
  integer , parameter :: nfilt = 8
  integer , parameter :: filt(nfilt) = [12, 13, 15, 16, 18, 19, 21, 22]   ! 11, 14, 17, 20 are not vegetated

  integer  :: topounit(begp:endp), nrad(begp:endp)
  logical  :: c3flag(begp:endp)
  real(r8) :: par_z(begp:endp,nlev), an(begp:endp,nlev), gb_mol(begp:endp), cair(begp:endp), eair(begp:endp), &
              esat_tv(begp:endp), pbot(begt:endt), tgcm(begp:endp), t_veg(begp:endp), btran(begp:endp)
  real(r8), dimension(begp:endp,nlev) :: gs0, rs0, ci0, gs1, rs1, ci1, gs2, rs2, ci2
  real(r8) :: diag(begp:endp), diag2(begp:endp)
  type(named_hook_t) :: h
  type(stomatal_hook_stats_type) :: s0
  character(len=512) :: msg
  integer :: ierr, nfail, p, iv, f, nday, nvalid, nrep
  real(r8) :: cf, gsl
  logical :: infilt(begp:endp)

  nfail = 0
  call setup()
  infilt = .false.
  infilt(filt) = .true.
  nday = 0; nvalid = 0
  do f = 1, nfilt
     p = filt(f)
     do iv = 1, nrad(p)
        if (par_z(p,iv) > 0._r8) nday = nday + 1
        if (par_z(p,iv) > 0._r8 .and. an(p,iv) > 0._r8) nvalid = nvalid + 1
     end do
  end do
  print '(a,i0,a,i0,a,i0,a)', ' filter: ', nfilt, ' of 12 patches; ', nday, ' daytime leaves; ', nvalid, ' with an > 0'

  ! ---- off: the hook is inert; the host does not call the site (and the site returns at once if called)
  call hook_create(h, CONTRACT, 'off', '', 'abort', '', ierr)
  call check(ierr == 0 .and. .not. hook_active(h), 'off: hook is inert')
  gs1 = gs0; rs1 = rs0; ci1 = ci0; diag = -7._r8
  call site(h, nfilt, filt, .true., gs1, rs1, ci1, diag)
  call check(same(gs1, gs0) .and. same(rs1, rs0) .and. same(ci1, ci0) .and. all(diag == -7._r8), &
       'off: gs_mol, rs_z, ci_z and diagnostics bit-for-bit untouched')
  call check(stomatal_hook_stats%calls == 0, 'off: no hook call')
  call hook_destroy(h)

  ! ---- shadow: prognostics bit-for-bit native, raw hook gs in the diagnostic
  call hook_create(h, CONTRACT, 'shadow', PACKAGE, 'abort', SITE_PACKAGES, ierr)
  if (ierr /= 0) print *, trim(hook_error_message())
  call check(ierr == 0 .and. hook_mode(h) == HOOK_SHADOW, 'shadow: create')
  print *, trim(hook_provenance(h))
  gs1 = gs0; rs1 = rs0; ci1 = ci0; diag = -7._r8
  call site(h, nfilt, filt, .true., gs1, rs1, ci1, diag)
  call check(same(gs1, gs0) .and. same(rs1, rs0) .and. same(ci1, ci0), 'shadow: gs_mol, rs_z, ci_z bit-for-bit native')
  call check(all(diag(pack([(p, p=begp,endp)], .not. infilt)) == -7._r8), 'shadow: patches outside the filter untouched')
  call check(stomatal_hook_stats%calls == 1 .and. stomatal_hook_stats%points == nday .and. &
       stomatal_hook_stats%valid == nvalid .and. stomatal_hook_stats%committed == 0, &
       'shadow: one call, all daytime leaves sent, nothing committed')
  do f = 1, nfilt
     p = filt(f)
     if (par_z(p,1) > 0._r8 .and. an(p,1) > 0._r8) then
        call check(diag(p) > 0._r8 .and. diag(p) < 1.e7_r8 .and. abs(diag(p)-gs0(p,1)) > 1.e-3_r8*gs0(p,1), &
             'shadow: diagnostic holds a hook gs that differs from native')
        call check(within_medlyn(p, 1, diag(p)), 'shadow: hook gs is Medlyn times a factor in [0.85, 1.15]')
     else
        call check(diag(p) == spval, 'shadow: diagnostic is missing at night and where the mask is false')
     end if
  end do
  call hook_destroy(h)

  ! ---- replace: hook where the mask holds, native elsewhere, then the limiters
  call hook_create(h, CONTRACT, 'replace', PACKAGE, 'abort', SITE_PACKAGES, ierr)
  call check(ierr == 0 .and. hook_mode(h) == HOOK_REPLACE, 'replace: create')
  s0 = stomatal_hook_stats
  gs2 = gs0; rs2 = rs0; ci2 = ci0; diag2 = -7._r8
  call site(h, nfilt, filt, .true., gs2, rs2, ci2, diag2)
  call check(same1(diag2, diag), 'replace: raw hook gs equals the shadow diagnostic bit for bit')
  nrep = 0
  do p = begp, endp
     do iv = 1, nlev
        if (infilt(p) .and. iv <= nrad(p) .and. par_z(p,iv) > 0._r8 .and. an(p,iv) > 0._r8) then
           nrep = nrep + 1
           cf = pbot(topounit(p))/(rgas*1.e-3_r8*tgcm(p))*1.e06_r8
           if (iv == 1) then
              gsl = max(diag2(p), gs_floor)
              call check(gs2(p,iv) == gsl, 'replace: gs_mol = max(hook gs, floor)')
           end if
           call check(gs2(p,iv) /= gs0(p,iv), 'replace: gs_mol changed where the mask holds')
           call check(rs2(p,iv) == min(1._r8/(gs2(p,iv)/cf), rsmax0), 'replace: rs_z = min(1/gs, rsmax0)')
           call check(rs2(p,iv) <= rsmax0, 'replace: rs_z <= rsmax0')
           ! (not bitwise: the two compilation units may contract a*b+c differently)
           call check(abs(ci2(p,iv) - (cair(p) - an(p,iv)*pbot(topounit(p))*(1.4_r8*gs2(p,iv)+1.6_r8*gb_mol(p)) &
                / (gb_mol(p)*gs2(p,iv)))) <= 1.e-13_r8*cair(p), 'replace: ci_z re-diagnosed from the committed gs')
        else
           call check(gs2(p,iv) == gs0(p,iv) .and. rs2(p,iv) == rs0(p,iv) .and. ci2(p,iv) == ci0(p,iv), &
                'replace: native kept outside filter / above nrad / at night / where mask is false')
        end if
     end do
  end do
  call check(nrep == nvalid .and. stomatal_hook_stats%committed - s0%committed == nvalid, 'replace: committed count')
  ! patch 22 is the limiter case: btran = 0 and an = 1e-6 give a hook gs of ~0.03 umol
  call check(diag2(22) > 0._r8 .and. diag2(22) < gs_floor .and. gs2(22,1) == gs_floor, &
       'limiter: raw hook gs below the floor is raised to 1 umol (diagnostic keeps the raw value)')
  call check(rs2(22,1) == rsmax0, 'limiter: rs_z capped at rsmax0')
  call check(stomatal_hook_stats%rsmax_hit - s0%rsmax_hit == 1 .and. &
       stomatal_hook_stats%floor_hit - s0%floor_hit == 1, 'limiter: interventions counted')
  print '(a,i0,a,i0,a,i0)', ' replace: committed ', stomatal_hook_stats%committed - s0%committed, &
       ', rsmax0 limiter ', stomatal_hook_stats%rsmax_hit - s0%rsmax_hit, &
       ', gs floor ', stomatal_hook_stats%floor_hit - s0%floor_hit

  ! shaded call: the param changes the answer
  gs1 = gs0; rs1 = rs0; ci1 = ci0
  call site(h, nfilt, filt, .false., gs1, rs1, ci1, diag)
  call check(any(gs1 /= gs2), 'replace: param sunlit reaches the package')

  ! the leaf-temperature iteration shrinks the filter: later calls see a subset, in the same
  ! order, and must give the same answer for the remaining leaves (batch invariance)
  gs1 = gs0; rs1 = rs0; ci1 = ci0; diag = -7._r8
  call site(h, 3, [filt(2), filt(5), filt(8)], .true., gs1, rs1, ci1, diag)
  do p = begp, endp
     if (p == filt(2) .or. p == filt(5) .or. p == filt(8)) then
        call check(all(gs1(p,:) == gs2(p,:)) .and. all(rs1(p,:) == rs2(p,:)), 'iteration: shrunken filter, same answer')
     else
        call check(all(gs1(p,:) == gs0(p,:)) .and. diag(p) == -7._r8, 'iteration: converged patches untouched')
     end if
  end do

  ! empty batch: all leaves of the filter are in the dark
  gs1 = gs0; rs1 = rs0; ci1 = ci0
  call site(h, 1, [16], .true., gs1, rs1, ci1, diag)
  call check(ierr == 0 .and. same(gs1, gs0) .and. diag(16) == spval, 'empty batch (night) is legal')
  call hook_destroy(h)

  ! ---- error paths: an = 1e9 drives gs above the contract maximum
  an(13,1) = 1.e9_r8
  call hook_create(h, CONTRACT, 'replace', PACKAGE, 'native', SITE_PACKAGES, ierr)
  s0 = stomatal_hook_stats
  gs1 = gs0; rs1 = rs0; ci1 = ci0
  call site(h, nfilt, filt, .true., gs1, rs1, ci1, diag)
  call check(ierr == 0 .and. same(gs1, gs0) .and. same(rs1, rs0) .and. same(ci1, ci0) .and. &
       stomatal_hook_stats%fallbacks - s0%fallbacks == 1, 'on_error=native: whole batch falls back to native, counted')
  call hook_destroy(h)
  call hook_create(h, CONTRACT, 'replace', PACKAGE, 'abort', SITE_PACKAGES, ierr)
  gs1 = gs0; rs1 = rs0; ci1 = ci0
  call site(h, nfilt, filt, .true., gs1, rs1, ci1, diag)
  call check(ierr /= 0 .and. index(msg, 'gs above max') > 0 .and. same(gs1, gs0), &
       'on_error=abort: error returned to the host (which calls endrun), nothing committed')
  print *, 'abort message: ', trim(msg)

  ! ---- reference data of the package, through the same runtime path (what hookcheck would do)
  call check_reference()
  call hook_destroy(h)

  if (nfail > 0) then
     print *, 'FAILED', nfail
     stop 1
  end if
  print *, 'PASS'

contains

  subroutine site(hk, fn, filterp, sunlit, gs, rs, ci, gs_diag)
    type(named_hook_t), intent(in) :: hk
    integer, intent(in) :: fn, filterp(:)
    logical, intent(in) :: sunlit
    real(r8), intent(inout) :: gs(begp:,:), rs(begp:,:), ci(begp:,:), gs_diag(begp:)
    ! the call as it is written in Photosynthesis
    call stomatal_hook_site(hk, begp, endp, begt, fn, filterp, sunlit, rsmax0, rgas, spval, &
         topounit, nrad, c3flag, par_z, an, gb_mol, cair, eair, esat_tv, pbot, tgcm, t_veg, btran, &
         gs, rs, ci, gs_diag, ierr, msg)
  end subroutine site

  subroutine setup()
    ! Deterministic synthetic state, then the native statements of Photosynthesis with a
    ! Ball-Berry-like gs (the exact native gs does not matter to the adapter).
    real(r8) :: u, hs
    integer :: k
    pbot = [1.0e5_r8, 9.0e4_r8, 7.5e4_r8]
    k = 0
    do p = begp, endp
       topounit(p) = begt + mod(p, 3)
       nrad(p) = 1 + mod(p, 2)                    ! ragged: even patches 1 layer, odd patches 2
       c3flag(p) = mod(p, 4) /= 3
       tgcm(p) = 280._r8 + 1.5_r8*(p-begp)
       t_veg(p) = tgcm(p) + 1.7_r8
       esat_tv(p) = 611.2_r8*exp(17.67_r8*(t_veg(p)-273.15_r8)/(t_veg(p)-29.65_r8))
       eair(p) = esat_tv(p)*(0.35_r8 + 0.05_r8*(p-begp))
       if (p == 19) eair(p) = 1.2_r8*esat_tv(p)   ! supersaturated canopy air: ea = min(eair, esat)
       cair(p) = 28.4e-5_r8*pbot(topounit(p))
       gb_mol(p) = 1.0e6_r8 + 2.e5_r8*(p-begp)
       btran(p) = 0.3_r8 + 0.06_r8*(p-begp)
       do iv = 1, nlev
          k = k + 1
          u = mod(0.61803398875_r8*k, 1._r8)
          par_z(p,iv) = 20._r8 + 150._r8*u
          an(p,iv) = 2._r8 + 14._r8*mod(u*7._r8, 1._r8)
       end do
    end do
    par_z(16,:) = 0._r8                           ! a patch in the dark
    par_z(13,2) = 0._r8                           ! one dark layer of a lit patch
    an(18,1) = -0.8_r8                            ! respiring leaf: the package says valid = 0
    btran(22) = 0._r8; an(22,1) = 1.e-6_r8        ! limiter case, see the replace block
    gs0 = spval; rs0 = spval; ci0 = spval         ! as in InitAllocate
    do f = 1, nfilt
       p = filt(f)
       cf = pbot(topounit(p))/(rgas*1.e-3_r8*tgcm(p))*1.e06_r8
       do iv = 1, nrad(p)
          if (par_z(p,iv) <= 0._r8) then
             rs0(p,iv) = min(rsmax0, 1._r8/max(1.e4_r8*btran(p), 1._r8) * cf)
             ci0(p,iv) = 0._r8
          else
             hs = min(eair(p), esat_tv(p))/esat_tv(p)
             gs0(p,iv) = 9._r8*max(an(p,iv), 0._r8)*hs/cair(p)*pbot(topounit(p)) + max(1.e4_r8*btran(p), 1._r8)
             ci0(p,iv) = cair(p) - an(p,iv)*pbot(topounit(p))*(1.4_r8*gs0(p,iv)+1.6_r8*gb_mol(p))/(gb_mol(p)*gs0(p,iv))
             rs0(p,iv) = min(1._r8/(gs0(p,iv)/cf), rsmax0)
          end if
       end do
    end do
  end subroutine setup

  logical function within_medlyn(p, iv, gs)
    ! independent Fortran evaluation of the Medlyn part of the stand-in package
    integer, intent(in) :: p, iv
    real(r8), intent(in) :: gs
    real(r8) :: cs, vpd, g1, gm
    cs = max(cair(p) - 1.4_r8/gb_mol(p)*an(p,iv)*pbot(topounit(p)), 1.e-6_r8)
    vpd = max(esat_tv(p) - min(eair(p), esat_tv(p)), 50._r8)*1.e-3_r8
    g1 = merge(4.1_r8, 1.6_r8, c3flag(p))
    gm = 1.e4_r8*btran(p) + 1.6_r8*(1._r8 + g1/sqrt(vpd))*an(p,iv)*pbot(topounit(p))/cs
    within_medlyn = gs >= 0.85_r8*gm .and. gs <= 1.15_r8*gm
  end function within_medlyn

  subroutine check_reference()
    ! reference.txt is the text twin of the package's reference.nc (same numbers, %.17e).
    integer :: n, i, u, ios
    real(r8), allocatable :: x(:,:), y(:), v(:)
    logical :: ok
    character(len=5), parameter :: names(10) = [character(len=5) :: 'an', 'cs', 'ea', 'esat', 'gb', 'pbot', &
                                                'tveg', 'btran', 'par', 'c3']
    real(r8) :: worst
    open(newunit=u, file=PACKAGE//'/reference.txt', status='old', action='read', iostat=ios)
    call check(ios == 0, 'reference: open reference.txt')
    if (ios /= 0) return
    read(u, *) n
    allocate(x(14, n), y(n), v(n))
    read(u, *) x
    close(u)
    worst = 0._r8
    do i = 0, 1       ! sunlit = 1 then 0
       do p = 1, 10
          call hook_set_input(h, trim(names(p)), x(p,:)+0._r8, ierr)
       end do
       call hook_set_param(h, 'sunlit', real(1-i, r8), ierr)
       call hook_run(h, n, ok, ierr)
       call hook_get_output(h, 'gs', y, ierr)
       call hook_get_output(h, 'valid', v, ierr)
       call check(ierr == 0 .and. ok .and. all(v == x(12+2*i,:)), 'reference: mask reproduced')
       worst = max(worst, maxval(abs(y - x(11+2*i,:))/max(1._r8, abs(x(11+2*i,:)))))
    end do
    print '(a,i0,a,es9.2)', ' reference: ', n, ' points x 2 leaf classes, max relative difference ', worst
    call check(worst <= 1.e-12_r8, 'reference: gs reproduced to 1e-12')
  end subroutine check_reference

  logical function same(a, b)
    real(r8), intent(in) :: a(:,:), b(:,:)
    same = all(transfer(a, 1_8, size(a)) == transfer(b, 1_8, size(b)))
  end function same

  logical function same1(a, b)
    real(r8), intent(in) :: a(:), b(:)
    same1 = all(transfer(a, 1_8, size(a)) == transfer(b, 1_8, size(b)))
  end function same1

  subroutine check(cond, what)
    logical, intent(in) :: cond
    character(len=*), intent(in) :: what
    character(len=200), save :: last = ' '
    if (.not. cond) then
       print *, 'FAIL: ', what
       nfail = nfail + 1
    else if (trim(what) /= trim(last)) then
       print *, 'ok:   ', what
    end if
    last = what
  end subroutine check
end program test_stomatal_hook
