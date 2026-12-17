/* The start-up check of the libm bounds used by the interval path (cert_selfcheck in qsel.c).
 *   - with the real tolerances it must pass on this machine;
 *   - with the tolerances cut to a thousandth it must fail (a check that cannot fail would turn certification
 *     on for any libm).  Built with -DQSEL_TEST_HOOKS, which exports qsel_cert_selfcheck_for_test. */
#include <stdio.h>

int qsel_cert_selfcheck_for_test(double scale);

int main(void) {
    if (!qsel_cert_selfcheck_for_test(1.0)) {
        fprintf(stderr, "selfcheck failed with the real tolerances: this libm exceeds the 1 ulp bounds\n");
        return 1;
    }
    if (qsel_cert_selfcheck_for_test(0.001)) {
        fprintf(stderr, "selfcheck passed with tolerances cut to a thousandth: it cannot fail\n");
        return 1;
    }
    puts("cert selfcheck: passes at the real bounds, fails at 1/1000 of them");
    return 0;
}
