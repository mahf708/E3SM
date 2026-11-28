"""
HOOKSHADOW: a named hook in shadow mode must not change the answer (RFC 0001 §5).

Case one runs with every p3 named hook off; case two (same build) runs with the
testmod's hook configuration in shadow mode. History must be bit for bit. Use
with a testmod that turns a hook on (e.g. eamxx-p3_hook_shadow_cmp), whose output
stream lists only fields both cases have.
"""
from CIME.SystemTests.system_tests_compare_two import SystemTestsCompareTwo
from CIME.utils import run_cmd_no_fail


class HOOKSHADOW(SystemTestsCompareTwo):
    def __init__(self, case, **kwargs):
        SystemTestsCompareTwo.__init__(
            self, case, separate_builds=False, run_two_suffix="shadow",
            run_one_description="hooks off", run_two_description="hooks in shadow mode", **kwargs)

    def _case_one_setup(self):
        run_cmd_no_fail("./atmchange p3::hooks::warm_rain::mode=off", from_dir=self._case.get_value("CASEROOT"))

    def _case_two_setup(self):
        run_cmd_no_fail("./atmchange p3::hooks::warm_rain::mode=shadow", from_dir=self._case.get_value("CASEROOT"))
