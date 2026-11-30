#include "maxpool_redmax.hpp"

// Max pooling with the reduction unit. Loop nest, padding and clamp_output() come from
// muRISCV-NN (muriscv_nn_max_pool_s8), only the window max is new.
// All loads are contiguous whole pixels (vle8). What happens next depends on C:
//   C <= 8: several pixels per register -> slide + masked vredmax per channel
//   C >  8: one pixel per register      -> element-wise vmax.vv

// Same as in maxpool_muriscv.cpp
#define MAX(A, B) ((A) > (B) ? (A) : (B))
#define MIN(A, B) ((A) < (B) ? (A) : (B))

// OWN: C <= 8, max over one window for all channels.
// v8 = window row (C channels interleaved), v0 = mask on lanes 0, C, 2C, ...
// Channel c is slid onto the mask and reduced into v16 + c.
#define SEED(a)      "vmv.s.x  v" #a ", %[seed]\n"
#define SLIDE(d, n)  "vslidedown.vi v" #d ", v8, " #n "\n"
#define RED(a, s)    "vredmax.vs v" #a ", v" #s ", v" #a ", v0.t\n"
#define OUT(i, a)    "vmv.x.s  %[t], v" #a "\n" "sb %[t], " #i "(%[dst])\n"

// Per window row: load the first chunk into v8; rows wider than one register are
// folded in chunk by chunk with vmax.vv (labels 3/4). Then STEPS reduces v8.
#define WINDOW_MAX_BODY(SEEDS, STEPS, OUTS)                                                     \
    asm volatile(                                                                               \
        "vsetivli zero, 1, e16, m1, ta, ma\n"                                                   \
        "vmv.s.x  v0, %[mask]\n"                                                                \
        "vsetivli zero, 1, e8, m1, ta, ma\n"                                                    \
        SEEDS                                                                                   \
        "1:\n"                                                                                  \
        "mv       %[p], %[row]\n"                                                               \
        "mv       %[rem], %[rb]\n"                                                              \
        "mv       %[n], %[rem]\n"                                                               \
        "bleu     %[n], %[chunk], 2f\n"                                                         \
        "mv       %[n], %[chunk]\n"                                                             \
        "2:\n"                                                                                  \
        "vsetvli  zero, %[n], e8, m1, tu, ma\n"                                                 \
        "vle8.v   v8, (%[p])\n"                                                                 \
        "add      %[p], %[p], %[n]\n"                                                           \
        "sub      %[rem], %[rem], %[n]\n"                                                       \
        "beqz     %[rem], 5f\n"                                                                 \
        "mv       %[nf], %[n]\n"                                                                \
        "3:\n"                                                                                  \
        "mv       %[n], %[rem]\n"                                                               \
        "bleu     %[n], %[chunk], 4f\n"                                                         \
        "mv       %[n], %[chunk]\n"                                                             \
        "4:\n"                                                                                  \
        "vsetvli  zero, %[n], e8, m1, tu, ma\n"                                                 \
        "vle8.v   v11, (%[p])\n"                                                                \
        "vmax.vv  v8, v8, v11\n"                                                                \
        "add      %[p], %[p], %[n]\n"                                                           \
        "sub      %[rem], %[rem], %[n]\n"                                                       \
        "bnez     %[rem], 3b\n"                                                                 \
        "vsetvli  zero, %[nf], e8, m1, tu, ma\n"                                                \
        "5:\n"                                                                                  \
        STEPS                                                                                   \
        "add      %[row], %[row], %[rs]\n"                                                      \
        "addi     %[rows], %[rows], -1\n"                                                       \
        "bnez     %[rows], 1b\n"                                                                \
        OUTS                                                                                    \
        : [t] "=&r"(t), [p] "=&r"(p), [rem] "=&r"(rem), [n] "=&r"(n), [nf] "=&r"(nf),         \
          [row] "+&r"(row), [rows] "+&r"(rows)                                                  \
        : [mask] "r"(mask), [seed] "r"(-128), [rb] "r"(row_bytes), [chunk] "r"(chunk),          \
          [rs] "r"(row_stride), [dst] "r"(dst)                                                  \
        : "v0", "v8", "v9", "v10", "v11", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", \
          "memory")

static inline void window_max_masked(const int8_t *row, int32_t rows, int32_t row_bytes,
                                     int32_t row_stride, int32_t channel_in, int32_t mask,
                                     int32_t chunk, int8_t *dst)
{
    int32_t t, rem, n, nf;
    const int8_t *p;

    // slides and reductions alternate (v9/v10), so they can overlap on own pipes
    switch (channel_in)
    {
    case 1:
        WINDOW_MAX_BODY(SEED(16), RED(16, 8), OUT(0, 16));
        break;
    case 2:
        WINDOW_MAX_BODY(SEED(16) SEED(17),
                        SLIDE(9, 1) RED(16, 8) RED(17, 9),
                        OUT(0, 16) OUT(1, 17));
        break;
    case 3:
        WINDOW_MAX_BODY(SEED(16) SEED(17) SEED(18),
                        SLIDE(9, 1) RED(16, 8) SLIDE(10, 2) RED(17, 9) RED(18, 10),
                        OUT(0, 16) OUT(1, 17) OUT(2, 18));
        break;
    case 4:
        WINDOW_MAX_BODY(SEED(16) SEED(17) SEED(18) SEED(19),
                        SLIDE(9, 1) RED(16, 8) SLIDE(10, 2) RED(17, 9) SLIDE(9, 3) RED(18, 10)
                        RED(19, 9),
                        OUT(0, 16) OUT(1, 17) OUT(2, 18) OUT(3, 19));
        break;
    case 5:
        WINDOW_MAX_BODY(SEED(16) SEED(17) SEED(18) SEED(19) SEED(20),
                        SLIDE(9, 1) RED(16, 8) SLIDE(10, 2) RED(17, 9) SLIDE(9, 3) RED(18, 10)
                        SLIDE(10, 4) RED(19, 9) RED(20, 10),
                        OUT(0, 16) OUT(1, 17) OUT(2, 18) OUT(3, 19) OUT(4, 20));
        break;
    case 6:
        WINDOW_MAX_BODY(SEED(16) SEED(17) SEED(18) SEED(19) SEED(20) SEED(21),
                        SLIDE(9, 1) RED(16, 8) SLIDE(10, 2) RED(17, 9) SLIDE(9, 3) RED(18, 10)
                        SLIDE(10, 4) RED(19, 9) SLIDE(9, 5) RED(20, 10) RED(21, 9),
                        OUT(0, 16) OUT(1, 17) OUT(2, 18) OUT(3, 19) OUT(4, 20) OUT(5, 21));
        break;
    case 7:
        WINDOW_MAX_BODY(SEED(16) SEED(17) SEED(18) SEED(19) SEED(20) SEED(21) SEED(22),
                        SLIDE(9, 1) RED(16, 8) SLIDE(10, 2) RED(17, 9) SLIDE(9, 3) RED(18, 10)
                        SLIDE(10, 4) RED(19, 9) SLIDE(9, 5) RED(20, 10) SLIDE(10, 6) RED(21, 9)
                        RED(22, 10),
                        OUT(0, 16) OUT(1, 17) OUT(2, 18) OUT(3, 19) OUT(4, 20) OUT(5, 21)
                        OUT(6, 22));
        break;
    case 8:
        WINDOW_MAX_BODY(SEED(16) SEED(17) SEED(18) SEED(19) SEED(20) SEED(21) SEED(22) SEED(23),
                        SLIDE(9, 1) RED(16, 8) SLIDE(10, 2) RED(17, 9) SLIDE(9, 3) RED(18, 10)
                        SLIDE(10, 4) RED(19, 9) SLIDE(9, 5) RED(20, 10) SLIDE(10, 6) RED(21, 9)
                        SLIDE(9, 7) RED(22, 10) RED(23, 9),
                        OUT(0, 16) OUT(1, 17) OUT(2, 18) OUT(3, 19) OUT(4, 20) OUT(5, 21)
                        OUT(6, 22) OUT(7, 23));
        break;
    }
}

// OWN: C > 8, every lane is its own channel -> vmax.vv over the window pixels,
// in slices of up to 16 channels.
static inline void window_max_lanes(const int8_t *start, int32_t rows, int32_t cols,
                                    int32_t channel_in, int32_t row_stride, int8_t *dst)
{
    for (int32_t s = 0; s < channel_in; s += 16)
    {
        const int8_t *row = start + s, *p;
        int32_t r = rows, k;
        asm volatile(
            "vsetvli  zero, %[left], e8, m1, ta, ma\n" // vl = min(channels left, 16)
            "vmv.v.x  v16, %[seed]\n"
            "1:\n"                                     // window row
            "mv       %[p], %[row]\n"
            "mv       %[k], %[cols]\n"
            "2:\n"                                     // pixel
            "vle8.v   v8, (%[p])\n"
            "vmax.vv  v16, v16, v8\n"
            "add      %[p], %[p], %[c]\n"
            "addi     %[k], %[k], -1\n"
            "bnez     %[k], 2b\n"
            "add      %[row], %[row], %[rs]\n"
            "addi     %[r], %[r], -1\n"
            "bnez     %[r], 1b\n"
            "vse8.v   v16, (%[dst])\n"
            : [p] "=&r"(p), [k] "=&r"(k), [row] "+&r"(row), [r] "+&r"(r)
            : [left] "r"(channel_in - s), [seed] "r"(-128), [cols] "r"(cols), [c] "r"(channel_in),
              [rs] "r"(row_stride), [dst] "r"(dst + s)
            : "v8", "v16", "memory");
    }
}

// COPIED from maxpool_muriscv.cpp (translated muRISCV-NN code)
static inline void clamp_output(int8_t *source, int32_t length, const int32_t act_min, const int32_t act_max)
{
    for (size_t cnt = length, vl = 0; cnt > 0; cnt -= vl, source += vl)
    {
        asm volatile(
            "vsetvli %[vl], %[cnt], e8, m8, ta, ma\n"
            "vle8.v  v0, (%[src])\n"
            "vmax.vx v0, v0, %[amin]\n"
            "vmin.vx v0, v0, %[amax]\n"
            "vse8.v  v0, (%[src])\n"
            : [vl] "=&r"(vl)
            : [cnt] "r"(cnt), [src] "r"(source), [amin] "r"(act_min), [amax] "r"(act_max)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "memory");
    }
}

// COPIED from muRISCV-NN muriscv_nn_max_pool_s8(), except the parts marked OWN
muriscv_nn_status maxpool_redmax_s8(const muriscv_nn_context *ctx,
                                    const muriscv_nn_pool_params *pool_params,
                                    const muriscv_nn_dims *input_dims,
                                    const q7_t *src,
                                    const muriscv_nn_dims *filter_dims,
                                    const muriscv_nn_dims *output_dims,
                                    q7_t *dst)
{
    const int32_t input_y = input_dims->h;
    const int32_t input_x = input_dims->w;
    const int32_t output_y = output_dims->h;
    const int32_t output_x = output_dims->w;
    const int32_t stride_y = pool_params->stride.h;
    const int32_t stride_x = pool_params->stride.w;
    const int32_t kernel_y = filter_dims->h;
    const int32_t kernel_x = filter_dims->w;
    const int32_t pad_y = pool_params->padding.h;
    const int32_t pad_x = pool_params->padding.w;
    const int32_t act_min = pool_params->activation.min;
    const int32_t act_max = pool_params->activation.max;
    const int32_t channel_in = input_dims->c;
    (void)ctx;
    int8_t *dst_base = dst;

    // OWN: mask (lanes 0, C, 2C, ...) and chunk (whole pixels per register) for C <= 8
    static const uint16_t MASK[9] = {0, 0xffff, 0x5555, 0x1249, 0x1111, 0x0421, 0x0041, 0x0081, 0x0101};
    static const int8_t  CHUNK[9] = {0, 16, 16, 15, 16, 15, 12, 14, 16};
    const int32_t mask  = channel_in <= 8 ? MASK[channel_in] : 0;
    const int32_t chunk = channel_in <= 8 ? CHUNK[channel_in] : 0;

    if (input_dims->n < 1)
    {
        return MURISCV_NN_ARG_ERROR;
    }

    for (int32_t batch = 0; batch < input_dims->n; batch++)
    {
        for (int32_t i_y = 0, base_idx_y = -pad_y; i_y < output_y; base_idx_y += stride_y, i_y++)
        {
            for (int32_t i_x = 0, base_idx_x = -pad_x; i_x < output_x; base_idx_x += stride_x, i_x++)
            {
                const int32_t ker_y_start = MAX(0, -base_idx_y);
                const int32_t ker_x_start = MAX(0, -base_idx_x);
                const int32_t kernel_y_end = MIN(kernel_y, input_y - base_idx_y);
                const int32_t kernel_x_end = MIN(kernel_x, input_x - base_idx_x);

                // OWN: replaces the k_y/k_x loop (memcpy + compare_and_replace_if_larger)
                const int8_t *start = src + channel_in * (ker_x_start + base_idx_x + (ker_y_start + base_idx_y) * input_x);
                const int32_t rows = kernel_y_end - ker_y_start;
                const int32_t row_bytes = (kernel_x_end - ker_x_start) * channel_in;
                const int32_t row_stride = channel_in * input_x;

                if (channel_in <= 8)
                {
                    window_max_masked(start, rows, row_bytes, row_stride, channel_in, mask, chunk, dst);
                }
                else
                {
                    window_max_lanes(start, rows, kernel_x_end - ker_x_start, channel_in, row_stride, dst);
                }

                dst += channel_in;
            }
        }

        clamp_output(dst_base, output_x * output_y * channel_in, act_min, act_max);
        dst_base = dst;

        src += input_x * input_y * channel_in;
    }

    return MURISCV_NN_SUCCESS;
}
