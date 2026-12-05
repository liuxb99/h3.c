/* MI-02 UT: serving sigma schedule = uniform timestep grid (1000..0) pushed
 * through the flow shift (video 12, audio 3), and H3_SIGMA_VIDEO_CSV overrides
 * the video row only. Mirrors what h3.c prints at run start. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "h3_host.h"

static int close_enough(double a, double b) {
    double tol = 1e-5 * (fabs(a) > 1.0 ? fabs(a) : 1.0);
    return fabs(a - b) <= tol;
}

int main(void) {
    int failures = 0;

    /* steps=6 expected video sigmas: base=1-index/6 shifted by 12 */
    const double v6[7] = {1.0, 10.0 / 10.16666666666667, 8.0 / 8.33333333333333,
                          6.0 / 6.5, 4.0 / 4.66666666666667, 2.0 / 2.83333333333333, 0.0};
    h3_sigma_schedule s;
    if (!h3_serving_schedule_build(6, &s)) {
        fprintf(stderr, "UT FAIL: serving build steps=6 rejected\n");
        return 1;
    }
    for (int i = 0; i <= 6; i++) {
        if (!close_enough(s.video[i], v6[i])) {
            fprintf(stderr, "UT FAIL: video[%d] got %.9g want %.9g\n", i, s.video[i], v6[i]);
            failures++;
        }
        double base = 1.0 - (double)i / 6.0;
        double a = i == 6 ? 0.0 : 3.0 * base / (1.0 + 2.0 * base);
        if (!close_enough(s.audio[i], a)) {
            fprintf(stderr, "UT FAIL: audio[%d] got %.9g want %.9g\n", i, s.audio[i], a);
            failures++;
        }
    }
    if (s.video[5] >= 0.9 || s.video[1] <= 0.98) {
        fprintf(stderr, "UT note: shift-12 monotonic grid sanity off\n");
        failures++;
    }
    printf("steps6 video: ");
    for (int i = 0; i <= 6; i++) printf("%.6f ", s.video[i]);
    printf("\nsteps6 audio: ");
    for (int i = 0; i <= 6; i++) printf("%.6f ", s.audio[i]);
    printf("\n");

    /* recipe knots t=[1000,750,500,250,100,40(,0)] with shift 12:
     * H3_SIGMA_VIDEO_CSV supplies the final shifted sigmas verbatim (no
     * re-shift), terminal 0 implicit. Pre-shift here: sigma=12b/(1+11b). */
    const double knots[6] = {1.0, 0.75, 0.5, 0.25, 0.10, 0.04};
    const double want[6] = {12.0 * 1.0 / 12.0, 9.0 / 9.25, 6.0 / 6.5, 3.0 / 3.75,
                            1.2 / 2.1, 0.48 / 1.44};
    (void)knots; /* recipe reference: base = t/1000, sigma = 12b/(1+11b) */
    char csv[512];
    snprintf(csv, sizeof(csv), "%.9g,%.9g,%.9g,%.9g,%.9g,%.9g",
             want[0], want[1], want[2], want[3], want[4], want[5]);
    setenv("H3_SIGMA_VIDEO_CSV", csv, 1);
    h3_sigma_schedule k;
    if (!h3_serving_schedule_build(6, &k)) {
        fprintf(stderr, "UT FAIL: knots CSV build rejected\n");
        return 1;
    }
    for (int i = 0; i < 6; i++) {
        if (!close_enough(k.video[i], want[i])) {
            fprintf(stderr, "UT FAIL: knots video[%d] got %.9g want %.9g\n",
                    i, k.video[i], want[i]);
            failures++;
        }
    }
    if (k.video[6] != 0.0) {
        fprintf(stderr, "UT FAIL: terminal sigma not 0 (%g)\n", k.video[6]);
        failures++;
    }
    printf("knots csv video: ");
    for (int i = 0; i <= 6; i++) printf("%.6f ", k.video[i]);
    printf("\n");

    if (failures) {
        fprintf(stderr, "MI-02 sigma UT: %d FAILURES\n", failures);
        return 1;
    }
    printf("MI-02 sigma UT: PASS\n");
    return 0;
}
