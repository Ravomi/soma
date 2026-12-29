/* Minimal host micro-benchmark for exported SomaCore C99 headers.
 * Compile with:
 *   gcc -std=c99 -O2 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=199309L -include out/rv1106/w128/core.h tools/bench_c_step.c -lm -o /tmp/bench_soma
 */
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <time.h>

#ifndef BENCH_ITERS
#define BENCH_ITERS 20000
#endif

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

int main(void) {
    SomaCoreState state;
    soma_core_reset(&state);

    float x_in[SOMA_WIDTH];
    float y_out[SOMA_WIDTH];
    for (int i = 0; i < SOMA_WIDTH; ++i) {
        x_in[i] = (i % 2 == 0) ? 0.5f : -0.35f;
    }

    /* Warmup */
    for (int k = 0; k < 200; ++k) {
        soma_core_step(&state, x_in, y_out);
    }

    const double t0 = now_ms();
    float checksum = 0.0f;
    for (int k = 0; k < BENCH_ITERS; ++k) {
        x_in[k % SOMA_WIDTH] = -x_in[k % SOMA_WIDTH];
        soma_core_step(&state, x_in, y_out);
        checksum += y_out[k % SOMA_WIDTH];
    }
    const double t1 = now_ms();
    const double us_per_step = ((t1 - t0) * 1000.0) / (double)BENCH_ITERS;

    printf("width=%d layers=%d int8=%d hard_sig=%d state_bytes=%zu iters=%d us_per_step=%.3f checksum=%.6f\n",
           SOMA_WIDTH,
           SOMA_LAYERS,
#ifdef SOMA_INT8_WEIGHTS
           SOMA_INT8_WEIGHTS,
#else
           0,
#endif
           SOMA_HARD_SIGMOID,
           sizeof(SomaCoreState),
           BENCH_ITERS,
           us_per_step,
           checksum);
    return 0;
}
