module ocn_f2c

   !-------------------------------------------------------------------------
   ! The ocean's own bindings into libemulatorocn.
   !
   ! Everything generic -- set_grid_data, setup_coupling, init, run, finalize,
   ! the grid getters -- comes from emulator_f2c_api and is used unchanged.
   ! What is declared here is only what is specific to an ocean: the
   ! component-local create, the flux hand-over, the model time, and reading
   ! back the surface and the mask.  See ocn_f2c.cpp for the C++ side.
   !
   ! Trap, paid for once: the *create* symbol is not `emulator_create`.
   ! emulator_f2c_api declares `emulator_create`, and emulatoratm's
   ! atm_factory.cpp defines it -- so if both components ever define it, a
   ! coupled executable carrying an emulated atmosphere and an emulated ocean
   ! has two definitions of one symbol and does not link.  ocn_factory.cpp
   ! therefore names its entry point `emulator_create_ocn`, and that is what
   ! this module binds to.  Calling `emulator_create` from the ocean shim
   ! would compile and then fail at link time with an undefined reference
   ! that says nothing about why.
   !-------------------------------------------------------------------------

   use, intrinsic :: iso_c_binding
   use coupler_types, only: emulator_create_cfg

   implicit none
   public

   interface

      !----------------------------------------------------------------------
      ! Construct the C++ EmulatorOcn and parse ocn_in.  Returns an opaque
      ! handle, or C_NULL_PTR if `kind` is not "ocn".
      !----------------------------------------------------------------------
      function emulator_create_ocn(kind, cfg) result(handle) bind(c)
         import :: c_ptr, c_char, emulator_create_cfg
         character(kind=c_char), intent(in) :: kind(*)
         type(emulator_create_cfg), intent(in) :: cfg
         type(c_ptr) :: handle
      end function emulator_create_ocn

      !----------------------------------------------------------------------
      ! Tell the component what model time it is.  Must precede every
      ! emulator_run: the guard that keeps an emulator advance idempotent
      ! compares against this, and a time left at its initial value
      ! suppresses every advance after the first.
      !----------------------------------------------------------------------
      subroutine emulatorocn_set_model_time(handle, ymd, tod) bind(c)
         import :: c_ptr, c_int
         type(c_ptr),    value, intent(in) :: handle
         integer(c_int), value, intent(in) :: ymd
         integer(c_int), value, intent(in) :: tod
      end subroutine emulatorocn_set_model_time

      !----------------------------------------------------------------------
      ! One coupler step of merged fluxes, in the COUPLER's convention.  The
      ! sign flips and the precipitation clip happen on the C++ side; doing
      ! them here as well is a double negation that leaves the forcing
      ! finite, plausible and exactly backwards.
      !----------------------------------------------------------------------
      function emulatorocn_accumulate_coupler_forcing(handle, n, &
           taux, tauy, prec, snow, flus, fsus, flds, fsds, lhflx, shflx) &
           result(ierr) bind(c)
         import :: c_ptr, c_int, c_double
         type(c_ptr),    value, intent(in) :: handle
         integer(c_int), value, intent(in) :: n
         real(c_double), dimension(*), intent(in) :: taux
         real(c_double), dimension(*), intent(in) :: tauy
         real(c_double), dimension(*), intent(in) :: prec
         real(c_double), dimension(*), intent(in) :: snow
         real(c_double), dimension(*), intent(in) :: flus
         real(c_double), dimension(*), intent(in) :: fsus
         real(c_double), dimension(*), intent(in) :: flds
         real(c_double), dimension(*), intent(in) :: fsds
         real(c_double), dimension(*), intent(in) :: lhflx
         real(c_double), dimension(*), intent(in) :: shflx
         integer(c_int) :: ierr
      end function emulatorocn_accumulate_coupler_forcing

      !----------------------------------------------------------------------
      ! Read back the surface state.  Each array is n doubles indexed
      ! j*nx + i, longitude fastest.
      !----------------------------------------------------------------------
      function emulatorocn_get_surface(handle, n, sst, sss, u, v, ssh, &
           dhdx, dhdy, ifrac) result(ierr) bind(c)
         import :: c_ptr, c_int, c_double
         type(c_ptr),    value, intent(in) :: handle
         integer(c_int), value, intent(in) :: n
         real(c_double), dimension(*), intent(out) :: sst
         real(c_double), dimension(*), intent(out) :: sss
         real(c_double), dimension(*), intent(out) :: u
         real(c_double), dimension(*), intent(out) :: v
         real(c_double), dimension(*), intent(out) :: ssh
         real(c_double), dimension(*), intent(out) :: dhdx
         real(c_double), dimension(*), intent(out) :: dhdy
         real(c_double), dimension(*), intent(out) :: ifrac
         integer(c_int) :: ierr
      end function emulatorocn_get_surface

      !----------------------------------------------------------------------
      ! The emulator's ocean mask, which is what the MCT domain's mask and
      ! frac are built from.  Only valid after emulator_init.
      !----------------------------------------------------------------------
      function emulatorocn_get_ocean_mask(handle, n, mask) result(ierr) bind(c)
         import :: c_ptr, c_int, c_double
         type(c_ptr),    value, intent(in) :: handle
         integer(c_int), value, intent(in) :: n
         real(c_double), dimension(*), intent(out) :: mask
         integer(c_int) :: ierr
      end function emulatorocn_get_ocean_mask

      !----------------------------------------------------------------------
      ! Emulator advances performed so far, for a log line.
      !----------------------------------------------------------------------
      function emulatorocn_inference_count(handle) result(n) bind(c)
         import :: c_ptr, c_int
         type(c_ptr), value, intent(in) :: handle
         integer(c_int) :: n
      end function emulatorocn_inference_count

   end interface

end module ocn_f2c
