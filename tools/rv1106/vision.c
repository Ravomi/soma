// Run an already prepared square frame with and without concurrent SomaCore.
#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#include <sys/timerfd.h>
#include <unistd.h>
#include "common.h"
#include "core.h"

static unsigned side;
static int done;
static void *run_core(void *arg) {
    (void)arg;
    float x[SOMA_WIDTH], y[SOMA_WIDTH];
    SomaCoreState state;
    soma_core_reset(&state);
    uint32_t r = 2026;
    unsigned count = 0, misses = 0;
    // Absolute releases avoid the extra relative sleep tick on non-HRT kernels.
    int fd = timerfd_create(CLOCK_MONOTONIC, TFD_CLOEXEC);
    if (fd < 0) {
        perror("timerfd_create");
        exit(1);
    }
    struct itimerspec timer = {.it_interval = {0, 20000000}};
    CHECK(clock_gettime(CLOCK_MONOTONIC, &timer.it_value));
    double release = timer.it_value.tv_sec * 1e6 + timer.it_value.tv_nsec * 1e-3;
    CHECK(timerfd_settime(fd, TFD_TIMER_ABSTIME, &timer, NULL));
    double max_us = 0, sum = 0, checksum = 0;
    uint64_t pending = 0;
    for (;;) {
        if (!pending && read(fd, &pending, sizeof(pending)) != sizeof(pending)) {
            perror("timerfd read");
            exit(1);
        }
        if (__atomic_load_n(&done, __ATOMIC_ACQUIRE)) break;
        --pending;
        for (int i = 0; i < SOMA_WIDTH; ++i) {
            r = 1664525u * r + 1013904223u;
            x[i] = (r >> 8) * (1.f / 8388608.f) - 1.f;
        }
        soma_core_step(&state, x, y);
        checksum += y[count % SOMA_WIDTH];
        double response = now_us() - release;
        if (response > 20000) ++misses;
        if (response > max_us) max_us = response;
        sum += response;
        ++count;
        release += 20000;
    }
    close(fd);
    if (!count || !isfinite(checksum)) exit(1);
    printf("{\"side\":%u,\"kind\":\"concurrent_cpu\",\"width\":%d,\"steps\":%u,\"deadline_misses\":%u,"
           "\"mean_response_us\":%.2f,\"max_response_us\":%.2f,\"checksum\":%.5f}\n",
           side, SOMA_WIDTH, count, misses, sum / count, max_us, checksum);
    return NULL;
}

static rknn_context ctx;
static rknn_tensor_attr output[3];
static rknn_tensor_mem *dst[3];

static void check_scores(void) {
    float peak[2] = {0}, ref[2];
    FILE *f = fopen("reference.txt", "r");
    if (!f || fscanf(f, "%f%f", &ref[0], &ref[1]) != 2) exit(1);
    fclose(f);
    for (int i = 0; i < 3; ++i) {
        const rknn_tensor_attr *a = output + i;
        const int8_t *q = dst[i]->virt_addr;
        int grid = a->dims[2] * a->dims[3];
        int pack = a->dims[4];
        for (int anchor = 0; anchor < 3; ++anchor) {
            int obj = anchor * 85 + 4;
            for (int k = 0; k < 2; ++k) {
                int cls = obj + (k ? 6 : 1);
                int idx0 = (obj / pack) * grid * pack + obj % pack;
                int idx1 = (cls / pack) * grid * pack + cls % pack;
                for (int j = 0; j < grid; ++j) {
                    int objectness = q[idx0 + j * pack] - a->zp;
                    float score = objectness * (q[idx1 + j * pack] - a->zp) * a->scale * a->scale;
                    if (score > peak[k]) peak[k] = score;
                }
            }
        }
    }
    fprintf(stderr, "Person %.4f (ONNX %.4f), bus %.4f (ONNX %.4f)\n", peak[0], ref[0], peak[1], ref[1]);
    for (int i = 0; i < 2; ++i)
        if (!(peak[i] > 0.5f && fabsf(peak[i] - ref[i]) < .15f)) exit(1);
    printf("{\"side\":%u,\"kind\":\"vision_validation\",\"person\":%.6f,\"bus\":%.6f,"
           "\"reference_person\":%.6f,\"reference_bus\":%.6f}\n",
           side, peak[0], peak[1], ref[0], ref[1]);
}

static void measure(int concurrent) {
    __atomic_store_n(&done, 0, __ATOMIC_RELEASE);
    pthread_t thread;
    enum { N = 100 };
    double t[N], sum = 0;
    if (concurrent) CHECK(pthread_create(&thread, NULL, run_core, NULL));
    for (int i = 0; i < N; ++i) {
        double start = now_us();
        CHECK(rknn_run(ctx, NULL));
        t[i] = now_us() - start;
        sum += t[i];
    }
    if (concurrent) {
        __atomic_store_n(&done, 1, __ATOMIC_RELEASE);
        CHECK(pthread_join(thread, NULL));
    }
    qsort(t, N, sizeof(*t), compare);
    printf("{\"side\":%u,\"kind\":\"vision\",\"concurrent\":%s,\"frames\":%d,\"mean_ms\":%.3f,"
           "\"p95_ms\":%.3f,\"max_ms\":%.3f,\"fps\":%.3f}\n",
           side, concurrent ? "true" : "false", N, sum / (1000 * N), t[94] / 1000, t[N - 1] / 1000,
           N * 1e6 / sum);
}

int main(int argc, char **argv) {
    side = argc == 2 ? (unsigned)atoi(argv[1]) : 640;
    if (side != 320 && side != 448 && side != 640) return 2;
    CHECK(rknn_init(&ctx, "vision.rknn", 0, 0, NULL));
    rknn_tensor_attr in = {0};
    CHECK(rknn_query(ctx, RKNN_QUERY_NATIVE_INPUT_ATTR, &in, sizeof(in)));
    if (in.fmt != RKNN_TENSOR_NHWC || in.dims[1] != side || in.dims[2] != side || in.dims[3] != 3 ||
        in.size_with_stride != side * side * 3) {
        fprintf(stderr, "Unexpected input fmt=%d bytes=%u\n", in.fmt, in.size_with_stride);
        return 1;
    }
    in.type = RKNN_TENSOR_UINT8;
    rknn_tensor_mem *src = bind_mem(ctx, &in);
    FILE *image = fopen("frame.rgb", "rb");
    if (!image || fread(src->virt_addr, 1, in.size_with_stride, image) != in.size_with_stride) return 1;
    fclose(image);
    for (unsigned i = 0; i < 3; ++i) {
        rknn_tensor_attr *a = output + i;
        a->index = i;
        CHECK(rknn_query(ctx, RKNN_QUERY_NATIVE_OUTPUT_ATTR, a, sizeof(*a)));
        if (a->fmt != RKNN_TENSOR_NC1HWC2 || a->type != RKNN_TENSOR_INT8 || a->n_dims != 5 ||
            a->dims[0] != 1 || a->dims[1] * a->dims[4] != 256 || a->w_stride != a->dims[3] ||
            a->dims[2] != (side >> (3 + i)) || a->dims[3] != (side >> (3 + i)) ||
            a->size_with_stride < 256 * a->dims[2] * a->dims[3]) {
            fprintf(stderr, "Unexpected YOLO output %u fmt=%d size=%u w_stride=%u c1=%u c2=%u\n", i,
                    a->fmt, a->size_with_stride, a->w_stride, a->dims[1], a->dims[4]);
            return 1;
        }
        a->pass_through = 1;
        dst[i] = bind_mem(ctx, a);
    }
    for (int i = 0; i < 5; ++i)
        CHECK(rknn_run(ctx, NULL));
    check_scores();
    for (int r = 0; r < 3; ++r) {
        measure(r % 2);
        measure(1 - r % 2);
    }
    CHECK(rknn_destroy_mem(ctx, src));
    for (int i = 0; i < 3; ++i)
        CHECK(rknn_destroy_mem(ctx, dst[i]));
    CHECK(rknn_destroy(ctx));
    return 0;
}
