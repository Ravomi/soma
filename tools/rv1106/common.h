#pragma once
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "rknn_api.h"

#define CHECK(expr)                                                                                     \
    do {                                                                                                \
        int rc = (expr);                                                                                \
        if (rc != 0) {                                                                                  \
            fprintf(stderr, "%s failed (%d)\n", #expr, rc);                                             \
            exit(1);                                                                                    \
        }                                                                                               \
    } while (0)

static double now_us(void) {
    struct timespec ts;
    CHECK(clock_gettime(CLOCK_MONOTONIC, &ts));
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

static int compare(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static rknn_tensor_mem *bind_mem(rknn_context ctx, rknn_tensor_attr *a) {
    rknn_tensor_mem *mem = rknn_create_mem(ctx, a->size_with_stride);
    if (!mem || !mem->virt_addr) {
        fprintf(stderr, "RKNN allocation failed\n");
        exit(1);
    }
    CHECK(rknn_set_io_mem(ctx, mem, a));
    return mem;
}
