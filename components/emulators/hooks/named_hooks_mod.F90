!> Fortran interface to named hooks (RFC 0001). Host adapters (EAM, ELM)
!> flatten their data into contiguous real(r8) arrays and call these.
!> Every routine returns ierr /= 0 on error; hook_error_message() explains.
module named_hooks_mod
  use iso_c_binding
  implicit none
  private

  integer, parameter, public :: HOOK_OFF = 0, HOOK_SHADOW = 1, HOOK_REPLACE = 2

  type, public :: named_hook_t
    type(c_ptr) :: h = c_null_ptr
  end type

  public :: hook_create, hook_destroy, hook_mode, hook_active, hook_set_input, hook_set_dim, &
            hook_set_param, hook_run, hook_get_output, hook_provenance, hook_error_message

  interface
    integer(c_int) function c_hook_create(contract, mode, package, on_error, pypath, h) &
        bind(C, name="hook_create")
      import :: c_char, c_int, c_ptr
      character(kind=c_char), intent(in) :: contract(*), mode(*), package(*), on_error(*), pypath(*)
      type(c_ptr), intent(out) :: h
    end function
    integer(c_int) function c_hook_create2(contract, mode, package, on_error, pypath, expect, maxfb, h) &
        bind(C, name="hook_create2")
      import :: c_char, c_int, c_ptr, c_int64_t
      character(kind=c_char), intent(in) :: contract(*), mode(*), package(*), on_error(*), pypath(*), expect(*)
      integer(c_int64_t), value :: maxfb
      type(c_ptr), intent(out) :: h
    end function
    subroutine c_hook_destroy(h) bind(C, name="hook_destroy")
      import :: c_ptr
      type(c_ptr), value :: h
    end subroutine
    integer(c_int) function c_hook_mode(h) bind(C, name="hook_mode")
      import :: c_int, c_ptr
      type(c_ptr), value :: h
    end function
    integer(c_int) function c_hook_set_input(h, name, x, n) bind(C, name="hook_set_input")
      import :: c_int, c_ptr, c_char, c_double, c_int64_t
      type(c_ptr), value :: h
      character(kind=c_char), intent(in) :: name(*)
      real(c_double), intent(in) :: x(*)
      integer(c_int64_t), value :: n
    end function
    integer(c_int) function c_hook_set_dim(h, name, n) bind(C, name="hook_set_dim")
      import :: c_int, c_ptr, c_char, c_int64_t
      type(c_ptr), value :: h
      character(kind=c_char), intent(in) :: name(*)
      integer(c_int64_t), value :: n
    end function
    integer(c_int) function c_hook_set_param(h, name, v) bind(C, name="hook_set_param")
      import :: c_int, c_ptr, c_char, c_double
      type(c_ptr), value :: h
      character(kind=c_char), intent(in) :: name(*)
      real(c_double), value :: v
    end function
    integer(c_int) function c_hook_run(h, n, ok) bind(C, name="hook_run")
      import :: c_int, c_ptr, c_int64_t
      type(c_ptr), value :: h
      integer(c_int64_t), value :: n
      integer(c_int), intent(out) :: ok
    end function
    integer(c_int) function c_hook_get_output(h, name, y, n) bind(C, name="hook_get_output")
      import :: c_int, c_ptr, c_char, c_double, c_int64_t
      type(c_ptr), value :: h
      character(kind=c_char), intent(in) :: name(*)
      real(c_double), intent(out) :: y(*)
      integer(c_int64_t), value :: n
    end function
    subroutine c_hook_provenance(h, buf, len) bind(C, name="hook_provenance")
      import :: c_ptr, c_char, c_int
      type(c_ptr), value :: h
      character(kind=c_char), intent(out) :: buf(*)
      integer(c_int), value :: len
    end subroutine
    subroutine c_hook_last_error(buf, len) bind(C, name="hook_last_error")
      import :: c_char, c_int
      character(kind=c_char), intent(out) :: buf(*)
      integer(c_int), value :: len
    end subroutine
  end interface

contains

  function cstr(s) result(c)
    character(len=*), intent(in) :: s
    character(kind=c_char, len=len_trim(s)+1) :: c
    c = trim(s)//c_null_char
  end function

  function fstr(buf) result(s)
    character(kind=c_char), intent(in) :: buf(:)
    character(len=size(buf)) :: s
    integer :: i
    s = ' '
    do i = 1, size(buf)
      if (buf(i) == c_null_char) exit
      s(i:i) = buf(i)
    end do
  end function

  !> mode: 'off' | 'shadow' | 'replace'; on_error: 'auto' | 'abort' | 'native'.
  !> expect: the site@version this host code implements (refused otherwise);
  !> max_fallbacks: abort after this many fallbacks in replace mode (default: no limit).
  subroutine hook_create(hook, contract, mode, package, on_error, python_path, ierr, expect, max_fallbacks)
    type(named_hook_t), intent(out) :: hook
    character(len=*), intent(in) :: contract, mode, package, on_error, python_path
    integer, intent(out) :: ierr
    character(len=*), intent(in), optional :: expect
    integer, intent(in), optional :: max_fallbacks
    character(len=:), allocatable :: e
    integer(c_int64_t) :: m
    e = ''
    if (present(expect)) e = expect
    m = -1_c_int64_t
    if (present(max_fallbacks)) m = int(max_fallbacks, c_int64_t)
    ierr = c_hook_create2(cstr(contract), cstr(mode), cstr(package), cstr(on_error), &
                          cstr(python_path), cstr(e), m, hook%h)
  end subroutine

  subroutine hook_destroy(hook)
    type(named_hook_t), intent(inout) :: hook
    if (c_associated(hook%h)) call c_hook_destroy(hook%h)
    hook%h = c_null_ptr
  end subroutine

  integer function hook_mode(hook)
    type(named_hook_t), intent(in) :: hook
    hook_mode = HOOK_OFF
    if (c_associated(hook%h)) hook_mode = c_hook_mode(hook%h)
  end function

  logical function hook_active(hook)
    type(named_hook_t), intent(in) :: hook
    hook_active = hook_mode(hook) /= HOOK_OFF
  end function

  subroutine hook_set_input(hook, name, x, ierr)
    type(named_hook_t), intent(in) :: hook
    character(len=*), intent(in) :: name
    real(c_double), intent(in), contiguous :: x(:)
    integer, intent(out) :: ierr
    ierr = c_hook_set_input(hook%h, cstr(name), x, int(size(x), c_int64_t))
  end subroutine

  !> Size of a named dim (contracts whose fields declare dims). Fortran arrays
  !> passed later are flattened with the LAST contract dim fastest, i.e. a
  !> contract field with dims [ncol, nlev] is a Fortran array x(nlev, ncol).
  subroutine hook_set_dim(hook, name, n, ierr)
    type(named_hook_t), intent(in) :: hook
    character(len=*), intent(in) :: name
    integer, intent(in) :: n
    integer, intent(out) :: ierr
    ierr = c_hook_set_dim(hook%h, cstr(name), int(n, c_int64_t))
  end subroutine

  subroutine hook_set_param(hook, name, v, ierr)
    type(named_hook_t), intent(in) :: hook
    character(len=*), intent(in) :: name
    real(c_double), intent(in) :: v
    integer, intent(out) :: ierr
    ierr = c_hook_set_param(hook%h, cstr(name), v)
  end subroutine

  !> ok = .false. means the batch fell back to native (on_error = 'native').
  subroutine hook_run(hook, n, ok, ierr)
    type(named_hook_t), intent(in) :: hook
    integer, intent(in) :: n
    logical, intent(out) :: ok
    integer, intent(out) :: ierr
    integer(c_int) :: iok
    ierr = c_hook_run(hook%h, int(n, c_int64_t), iok)
    ok = iok /= 0
  end subroutine

  subroutine hook_get_output(hook, name, y, ierr)
    type(named_hook_t), intent(in) :: hook
    character(len=*), intent(in) :: name
    real(c_double), intent(out), contiguous :: y(:)
    integer, intent(out) :: ierr
    ierr = c_hook_get_output(hook%h, cstr(name), y, int(size(y), c_int64_t))
  end subroutine

  function hook_provenance(hook) result(s)
    type(named_hook_t), intent(in) :: hook
    character(len=512) :: s
    character(kind=c_char) :: buf(512)
    call c_hook_provenance(hook%h, buf, 512_c_int)
    s = fstr(buf)
  end function

  function hook_error_message() result(s)
    character(len=512) :: s
    character(kind=c_char) :: buf(512)
    call c_hook_last_error(buf, 512_c_int)
    s = fstr(buf)
  end function

end module named_hooks_mod
