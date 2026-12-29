// RV1106: identical recurrent step, CPU vs RKNN current projections.
#define _POSIX_C_SOURCE 200809L
#include <arm_neon.h>
#include "common.h"

static void project(int layer, const float *in, float *out);
#define SOMA_PROJECT_CURRENT project
#include "core.h"
#if SOMA_WIDTH % 16 || !SOMA_INT8_WEIGHTS || SOMA_DYNAMIC_DECAY
#error Expected static INT8 Soma with width divisible by 16
#endif

typedef struct {
    rknn_context ctx;
    rknn_tensor_attr in, out;
    rknn_tensor_mem *src, *dst;
    int offset[SOMA_WIDTH];
} Projection;

static Projection layers[SOMA_LAYERS];
enum Backend { CPU, NEON, HYBRID };
static const char *names[] = {"cpu", "neon", "hybrid"};
static enum Backend backend;
static int validate;
static double proj_error, proj_energy, matched_error, matched_energy;
static unsigned runs;

static rknn_tensor_mem *bind_vector(rknn_context ctx, rknn_query_cmd cmd, rknn_tensor_attr *a) {
    CHECK(rknn_query(ctx, cmd, a, sizeof(*a)));
    // Native NC1HWC2 is contiguous across channels only at H=W=1 without padding.
    if (a->type != RKNN_TENSOR_INT8 || a->fmt != RKNN_TENSOR_NC1HWC2 || a->n_dims != 5 ||
        a->dims[0] != 1 || a->dims[2] != 1 || a->dims[3] != 1 || a->n_elems != SOMA_WIDTH ||
        a->size_with_stride != SOMA_WIDTH || a->qnt_type != RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC ||
        !(a->scale > 0)) {
        fprintf(stderr, "Unsupported RKNN layout for %s\n", a->name);
        exit(1);
    }
    a->pass_through = 1;
    return bind_mem(ctx, a);
}

static void init(void) {
    for (int i = 0; i < SOMA_LAYERS; ++i) {
        Projection *p = layers + i;
        char name[32];
        snprintf(name, sizeof(name), "current%d.rknn", i);
        CHECK(rknn_init(&p->ctx, name, 0, 0, NULL));
        if (i == 0) {
            rknn_sdk_version v;
            CHECK(rknn_query(p->ctx, RKNN_QUERY_SDK_VERSION, &v, sizeof(v)));
            fprintf(stderr, "runtime=%s driver=%s\n", v.api_version, v.drv_version);
        }
        p->src = bind_vector(p->ctx, RKNN_QUERY_NATIVE_INPUT_ATTR, &p->in);
        p->dst = bind_vector(p->ctx, RKNN_QUERY_NATIVE_OUTPUT_ATTR, &p->out);
        for (int row = 0; row < SOMA_WIDTH; ++row)
            for (int j = 0; j < SOMA_WIDTH; ++j)
                p->offset[row] -= p->in.zp * SOMA_CURRENT_WEIGHT_Q[i][row * SOMA_WIDTH + j];
    }
}

static int8_t quantize(float z, int zp) {
    int q = (int)(z + (z >= 0 ? .5f : -.5f)) + zp;
    return (int8_t)(q > 127 ? 127 : q < -128 ? -128 : q);
}

// Matched INT8 input/output scales. C weights are in [-127,127], so two
// products with INT8 inputs fit an int16 lane before pairwise widening.
static void neon_project(int layer, const int8_t *x, float *y) {
    Projection *p = layers + layer;
    for (int i = 0; i < SOMA_WIDTH; ++i) {
        const int8_t *row = SOMA_CURRENT_WEIGHT_Q[layer] + i * SOMA_WIDTH;
        int32x4_t sum = vdupq_n_s32(0);
        for (int j = 0; j < SOMA_WIDTH; j += 16) {
            int16x8_t v = vmull_s8(vld1_s8(x + j), vld1_s8(row + j));
            v = vmlal_s8(v, vld1_s8(x + j + 8), vld1_s8(row + j + 8));
            sum = vpadalq_s16(sum, v);
        }
        int32x2_t pair = vadd_s32(vget_low_s32(sum), vget_high_s32(sum));
        int dot = vget_lane_s32(vpadd_s32(pair, pair), 0) + p->offset[i];
        float z = dot * SOMA_CURRENT_SCALE[layer][i] * p->in.scale / p->out.scale;
        y[i] = (quantize(z, p->out.zp) - p->out.zp) * p->out.scale;
    }
}

static void project(int layer, const float *x, float *y) {
    if (backend == CPU) {
        soma_matvec_int8(SOMA_CURRENT_WEIGHT_Q[layer], SOMA_CURRENT_SCALE[layer], x, y);
        return;
    }
    Projection *p = layers + layer;
    int8_t local[SOMA_WIDTH];
    int8_t *src = backend == HYBRID ? p->src->virt_addr : local;
    const int8_t *dst = p->dst->virt_addr;
    float inverse = 1.f / p->in.scale;
    for (int i = 0; i < SOMA_WIDTH; ++i)
        src[i] = quantize(x[i] * inverse, p->in.zp);
    if (backend == NEON) {
        neon_project(layer, src, y);
        return;
    }
    CHECK(rknn_run(p->ctx, NULL));
    ++runs;
    for (int i = 0; i < SOMA_WIDTH; ++i)
        y[i] = (dst[i] - p->out.zp) * p->out.scale;
    if (validate) {
        float ref[SOMA_WIDTH], matched[SOMA_WIDTH];
        neon_project(layer, src, matched);
        soma_matvec_int8(SOMA_CURRENT_WEIGHT_Q[layer], SOMA_CURRENT_SCALE[layer], x, ref);
        for (int i = 0; i < SOMA_WIDTH; ++i) {
            double diff = ref[i] - y[i];
            proj_error += diff * diff;
            matched_energy += matched[i] * matched[i];
            matched_error += (matched[i] - y[i]) * (matched[i] - y[i]);
            proj_energy += ref[i] * ref[i];
        }
    }
}

static void sample(float *x, unsigned t) {
    uint32_t r = 42u + 2654435761u * t;
    for (int i = 0; i < SOMA_WIDTH; ++i) {
        r = 1664525u * r + 1013904223u;
        x[i] = (r >> 8) * (1.f / 8388608.f) - 1.f;
    }
}

static int accuracy(enum Backend baseline) {
    runs = 0;
    matched_energy = matched_error = proj_error = proj_energy = 0;
    SomaCoreState a, b;
    soma_core_reset(&a);
    soma_core_reset(&b);
    float x[SOMA_WIDTH], y[SOMA_WIDTH], z[SOMA_WIDTH];
    double dot = 0, yy = 0, zz = 0;
    unsigned flips = 0;
    validate = 1;
    const int count = 256;
    for (int t = 0; t < count; ++t) {
        sample(x, t);
        backend = baseline;
        soma_core_step(&a, x, y);
        backend = HYBRID;
        soma_core_step(&b, x, z);
        for (int i = 0; i < SOMA_WIDTH; ++i) {
            dot += y[i] * z[i];
            yy += y[i] * y[i];
            zz += z[i] * z[i];
            for (int l = 0; l < SOMA_LAYERS; ++l)
                flips += a.spikes[l][i] != b.spikes[l][i];
        }
    }
    validate = 0;
    double rel = sqrt(proj_error / proj_energy);
    double cos_sim = dot / sqrt(yy * zz);
    double mismatch = (double)flips / (count * SOMA_WIDTH * SOMA_LAYERS);
    fprintf(stderr, "projection_relative_l2=%.6f output_cosine=%.6f spike_mismatch=%.6f\n", rel, cos_sim,
            mismatch);
    if (cos_sim < .99)
        fprintf(stderr, "Warning: hybrid vs %s output cosine below 0.99\n", names[baseline]);
    double matched = sqrt(matched_error / matched_energy);
    if (!(rel < .05) || !isfinite(cos_sim) || !isfinite(matched) || runs != count * SOMA_LAYERS)
        return 1;
    printf("{\"width\":%d,\"kind\":\"validation\",\"steps\":%d,\"projection_relative_l2\":%.7f,"
           "\"output_cosine\":%.7f,\"spike_mismatch\":%.7f,\"baseline\":\"%s\",\"matched_relative_l2\":%"
           ".7f,\"cosine_ge_099\":%s}\n",
           SOMA_WIDTH, count, rel, cos_sim, mismatch, names[baseline], matched,
           cos_sim >= .99 ? "true" : "false");
    return 0;
}

static void measure(enum Backend mode, int round, int count) {
    SomaCoreState s;
    soma_core_reset(&s);
    backend = mode;
    float x[SOMA_WIDTH], y[SOMA_WIDTH];
    double *times = calloc(count, sizeof(*times));
    if (!times) exit(1);
    double sum = 0, checksum = 0;
    runs = 0;
    for (int t = -64; t < count; ++t) {
        sample(x, (unsigned)t);
        double start = now_us();
        soma_core_step(&s, x, y);
        double dt = now_us() - start;
        if (t >= 0) {
            times[t] = dt;
            sum += dt;
            checksum += y[t % SOMA_WIDTH];
        }
    }
    if (!isfinite(checksum) || runs != (unsigned)((mode == HYBRID) * (count + 64) * SOMA_LAYERS))
        exit(1);
    qsort(times, count, sizeof(*times), compare);
    printf("{\"width\":%d,\"kind\":\"%s\",\"round\":%d,\"steps\":%d,\"state_bytes\":%zu,"
           "\"mean_us\":%.3f,\"p50_us\":%.3f,\"p95_us\":%.3f,\"p99_us\":%.3f,"
           "\"max_us\":%.3f,\"checksum\":%.6f}\n",
           SOMA_WIDTH, names[mode], round, count, sizeof(s), sum / count, times[(count - 1) / 2],
           times[(95 * count - 1) / 100], times[(99 * count - 1) / 100], times[count - 1], checksum);
    free(times);
}

int main(int argc, char **argv) {
    int count = argc == 2 ? atoi(argv[1]) : 1000;
    if (count < 1 || count > 100000) return 2;
    init();
    int failed = accuracy(CPU) || accuracy(NEON);
    if (!failed) {
        for (int r = 0; r < 3; ++r) {
            for (int i = 0; i < 3; ++i)
                measure((r + i) % 3, r, count);
        }
    }
    for (int i = 0; i < SOMA_LAYERS; ++i) {
        Projection *p = layers + i;
        CHECK(rknn_destroy_mem(p->ctx, p->src));
        CHECK(rknn_destroy_mem(p->ctx, p->dst));
        CHECK(rknn_destroy(p->ctx));
    }
    return failed;
}
