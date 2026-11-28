! The same toy contract driven from Fortran through the C ABI.
program test_hook_fortran
  use iso_c_binding, only: c_double
  use named_hooks_mod
  implicit none
  type(named_hook_t) :: h
  real(c_double) :: x(4), w(4), y(4), valid(4)
  integer :: ierr, nfail
  logical :: ok
  character(len=*), parameter :: F = HOOKS_FIXTURE_DIR

  nfail = 0
  x = [-1.0d0, 0.0d0, 2.0d0, 3.0d0]
  w = 1.0d0

  call hook_create(h, F//'/toy.yaml', 'off', '', 'abort', '', ierr, expect='test.toy@2')
  call check(ierr /= 0 .and. index(hook_error_message(), 'expects test.toy@2') > 0, 'expect refuses a wrong version')
  call hook_create(h, F//'/toy.yaml', 'off', '', 'abort', '', ierr, expect='test.toy@1')
  call check(ierr == 0 .and. .not. hook_active(h), 'off is inert')
  call hook_destroy(h)

  call hook_create(h, F//'/toy.yaml', 'replace', F//'/toy_pkg', 'native', HOOKS_SITE_PACKAGES, ierr)
  if (ierr /= 0) print *, trim(hook_error_message())
  call check(ierr == 0 .and. hook_mode(h) == HOOK_REPLACE, 'create replace')
  call hook_set_input(h, 'x', x, ierr);   call check(ierr == 0, 'set x')
  call hook_set_input(h, 'w', w, ierr);   call check(ierr == 0, 'set w')
  call hook_set_param(h, 'dt', 0.5d0, ierr); call check(ierr == 0, 'set dt')
  call hook_run(h, 4, ok, ierr);          call check(ierr == 0 .and. ok, 'run')
  call hook_get_output(h, 'y', y, ierr)
  call hook_get_output(h, 'valid', valid, ierr)
  call check(abs(y(4) - 1.5d0) < 1d-14 .and. valid(1) == 0d0 .and. valid(3) == 1d0, 'values')
  call hook_set_input(h, 'nope', x, ierr)
  call check(ierr /= 0 .and. index(hook_error_message(), 'not an input') > 0, 'error message crosses ABI')
  x(2) = -500d0
  call hook_set_input(h, 'x', x, ierr)
  call hook_run(h, 4, ok, ierr)
  call check(ierr == 0 .and. .not. ok, 'NaN -> native fallback')
  print *, trim(hook_provenance(h))
  call hook_destroy(h)

  if (nfail > 0) then
    print *, 'FAILED', nfail
    stop 1
  end if
  print *, 'PASS'
contains
  subroutine check(cond, what)
    logical, intent(in) :: cond
    character(len=*), intent(in) :: what
    if (.not. cond) then
      print *, 'FAIL: ', what
      nfail = nfail + 1
    end if
  end subroutine
end program
