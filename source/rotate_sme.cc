/*
 *  Copyright 2024 The LibYuv Project Authors. All rights reserved.
 *
 *  Use of this source code is governed by a BSD-style license
 *  that can be found in the LICENSE file in the root of the source
 *  tree. An additional intellectual property rights grant can be found
 *  in the file PATENTS. All contributing project authors may
 *  be found in the AUTHORS file in the root of the source tree.
 */

#include "libyuv/rotate_row.h"
#include "libyuv/row.h"

#ifdef __cplusplus
namespace libyuv {
extern "C" {
#endif

// Note: every register written by an inline asm block (vector, general
// purpose, mask/predicate, "cc" for flags and "memory" for stores) must be
// listed in its clobber list, even when the ABI treats it as caller-saved.
// With LTO/LTCG the compiler may keep values live in any register across the
// asm statement, and other OS ABIs (e.g. Windows) differ in which registers
// are callee-saved. List "memory" first, then "cc", then registers.

#if !defined(LIBYUV_DISABLE_SME) && \
    (defined(CLANG_HAS_SME) || defined(GCC_HAS_SME)) && defined(__aarch64__)

#if defined(__clang__)
#pragma clang attribute push( \
    __attribute__((target("arch=armv8.5-a+i8mm+sme"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.5-a+i8mm+sve2+sme")
#endif

__arm_locally_streaming __arm_new("za") void TransposeWxH_SME(
    const uint8_t* src,
    int src_stride,
    uint8_t* dst,
    int dst_stride,
    int width,
    int height) {
  int vl;
  asm("cntb %x0" : "=r"(vl));

  do {
    const uint8_t* src2 = src;
    uint8_t* dst2 = dst;

    // Process up to VL elements per iteration of the inner loop.
    int block_height = height > vl ? vl : height;

    int width2 = width;
    do {
      const uint8_t* src3 = src2;

      // Process up to VL elements per iteration of the inner loop.
      int block_width = width2 > vl ? vl : width2;

      asm volatile(
          "mov     w12, #0                              \n"

          // Create a predicate to handle loading partial rows.
          "whilelt p0.b, wzr, %w[block_width]           \n"

          // Load H <= VL rows into ZA0.
          "1:                                           \n"
          "ld1b    {za0h.b[w12, 0]}, p0/z, [%[src3]]    \n"
          "add     %[src3], %[src3], %[src_stride]      \n"
          "add     w12, w12, #1                         \n"
          "cmp     w12, %w[block_height]                \n"
          "b.ne    1b                                   \n"

          // Create a predicate to handle storing partial columns.
          "whilelt p0.b, wzr, %w[block_height]          \n"
          "mov     w12, #0                              \n"

          // Store W <= VL columns from ZA0.
          "2:                                           \n"
          "st1b    {za0v.b[w12, 0]}, p0, [%[dst2]]      \n"
          "add     %[dst2], %[dst2], %[dst_stride]      \n"
          "add     w12, w12, #1                         \n"
          "cmp     w12, %w[block_width]                 \n"
          "b.ne    2b                                   \n"
          : [src3] "+r"(src3),                        // %[src3]
            [dst2] "+r"(dst2)                         // %[dst2]
          : [src_stride] "r"((ptrdiff_t)src_stride),  // %[src_stride]
            [dst_stride] "r"((ptrdiff_t)dst_stride),  // %[dst_stride]
            [block_width] "r"(block_width),           // %[block_width]
            [block_height] "r"(block_height)          // %[block_height]
          : "memory", "cc", "p0", "w12", "za");

      src2 += vl;
      width2 -= vl;
    } while (width2 > 0);

    src += vl * src_stride;
    dst += vl;
    height -= vl;
  } while (height > 0);
}

__arm_locally_streaming __arm_new("za") void TransposeUVWxH_SME(
    const uint8_t* src,
    int src_stride,
    uint8_t* dst_a,
    int dst_stride_a,
    uint8_t* dst_b,
    int dst_stride_b,
    int width,
    int height) {
  int vl;
  asm("cnth %x0" : "=r"(vl));

  do {
    const uint8_t* src2 = src;
    uint8_t* dst2_a = dst_a;
    uint8_t* dst2_b = dst_b;

    // Process up to VL bytes per iteration of the inner loop.
    int block_height = height > vl * 2 ? vl * 2 : height;

    int width2 = width;
    do {
      const uint8_t* src3 = src2;

      // Process up to VL 16-bit elements per iteration of the inner loop.
      int block_width = width2 > vl ? vl : width2;

      asm volatile(
          "mov      w12, #0                               \n"

          // Create a predicate to handle loading partial rows,
          // %[block_width] is always a multiple of two here.
          "whilelt  p0.b, wzr, %w[block_width]            \n"

          // Load H <= VL rows into ZA0, such that U/V components exist in
          // alternating columns.
          "1:                                             \n"
          "ld1b     {za0h.b[w12, 0]}, p0/z, [%[src]]      \n"
          "add      %[src], %[src], %[src_stride]         \n"
          "add      w12, w12, #1                          \n"
          "cmp      w12, %w[block_height]                 \n"
          "b.ne     1b                                    \n"

          // Create a predicate to handle storing partial columns.
          "whilelt  p0.b, wzr, %w[block_height]           \n"
          "mov      w12, #0                               \n"

          // Store alternating UV data from pairs of ZA0 columns.
          "2:                                             \n"
          "st1b     {za0v.b[w12, 0]}, p0, [%[dst_a]]      \n"
          "st1b     {za0v.b[w12, 1]}, p0, [%[dst_b]]      \n"
          "add      %[dst_a], %[dst_a], %[dst_stride_a]   \n"
          "add      %[dst_b], %[dst_b], %[dst_stride_b]   \n"
          "add      w12, w12, #2                          \n"
          "cmp      w12, %w[block_width]                  \n"
          "b.ne     2b                                    \n"
          : [src] "+r"(src3),                             // %[src]
            [dst_a] "+r"(dst2_a),                         // %[dst_a]
            [dst_b] "+r"(dst2_b)                          // %[dst_b]
          : [src_stride] "r"((ptrdiff_t)src_stride),      // %[src_stride]
            [dst_stride_a] "r"((ptrdiff_t)dst_stride_a),  // %[dst_stride_a]
            [dst_stride_b] "r"((ptrdiff_t)dst_stride_b),  // %[dst_stride_b]
            [block_width] "r"(block_width * 2),           // %[block_width]
            [block_height] "r"(block_height)              // %[block_height]
          : "memory", "cc", "p0", "w12", "za");

      src2 += 2 * vl;
      width2 -= vl;
    } while (width2 > 0);

    src += 2 * vl * src_stride;
    dst_a += 2 * vl;
    dst_b += 2 * vl;
    height -= 2 * vl;
  } while (height > 0);
}

__arm_locally_streaming __arm_new("za") void TransposeWxH_32_SME(
    const uint8_t* src,
    int src_stride,
    uint8_t* dst,
    int dst_stride,
    int width,
    int height) {
  int vl;
  asm("cntw %x0" : "=r"(vl));

  do {
    const uint8_t* src2 = src;
    uint8_t* dst2 = dst;

    // Process up to VL 32-bit rows per iteration of the outer loop.
    int block_height = height > vl ? vl : height;

    int width2 = width;
    do {
      const uint8_t* src3 = src2;

      // Process up to VL 32-bit columns per iteration of the inner loop.
      int block_width = width2 > vl ? vl : width2;

      asm volatile(
          "mov     w12, #0                              \n"

          // Create a predicate to handle loading partial rows.
          "whilelt p0.s, wzr, %w[block_width]           \n"

          // Load H <= VL rows into ZA0.S.
          "1:                                           \n"
          "ld1w    {za0h.s[w12, 0]}, p0/z, [%[src3]]    \n"
          "add     %[src3], %[src3], %[src_stride]      \n"
          "add     w12, w12, #1                         \n"
          "cmp     w12, %w[block_height]                \n"
          "b.ne    1b                                   \n"

          // Create a predicate to handle storing partial columns.
          "whilelt p0.s, wzr, %w[block_height]          \n"
          "mov     w12, #0                              \n"

          // Store W <= VL columns from ZA0.S.
          "2:                                           \n"
          "st1w    {za0v.s[w12, 0]}, p0, [%[dst2]]      \n"
          "add     %[dst2], %[dst2], %[dst_stride]      \n"
          "add     w12, w12, #1                         \n"
          "cmp     w12, %w[block_width]                 \n"
          "b.ne    2b                                   \n"
          : [src3] "+r"(src3),                        // %[src3]
            [dst2] "+r"(dst2)                         // %[dst2]
          : [src_stride] "r"((ptrdiff_t)src_stride),  // %[src_stride]
            [dst_stride] "r"((ptrdiff_t)dst_stride),  // %[dst_stride]
            [block_width] "r"(block_width),           // %[block_width]
            [block_height] "r"(block_height)          // %[block_height]
          : "memory", "cc", "p0", "w12", "za");

      src2 += vl * 4;
      width2 -= vl;
    } while (width2 > 0);

    src += (ptrdiff_t)vl * src_stride;
    dst += vl * 4;
    height -= vl;
  } while (height > 0);
}

__arm_locally_streaming __arm_new("za") void TransposeWxH_16_SME(
    const uint16_t* src,
    int src_stride,
    uint16_t* dst,
    int dst_stride,
    int width,
    int height) {
  int vl;
  asm("cnth %x0" : "=r"(vl));

  do {
    const uint16_t* src2 = src;
    uint16_t* dst2 = dst;

    // Process up to VL 16-bit rows per iteration of the outer loop.
    int block_height = height > vl ? vl : height;

    int width2 = width;
    do {
      const uint16_t* src3 = src2;

      // Process up to VL 16-bit columns per iteration of the inner loop.
      int block_width = width2 > vl ? vl : width2;

      asm volatile(
          "mov     w12, #0                              \n"

          // Create a predicate to handle loading partial rows.
          "whilelt p0.h, wzr, %w[block_width]           \n"

          // Load H <= VL rows into ZA0.H.
          "1:                                           \n"
          "ld1h    {za0h.h[w12, 0]}, p0/z, [%[src3]]    \n"
          "add     %[src3], %[src3], %[src_stride]      \n"
          "add     w12, w12, #1                         \n"
          "cmp     w12, %w[block_height]                \n"
          "b.ne    1b                                   \n"

          // Create a predicate to handle storing partial columns.
          "whilelt p0.h, wzr, %w[block_height]          \n"
          "mov     w12, #0                              \n"

          // Store W <= VL columns from ZA0.H.
          "2:                                           \n"
          "st1h    {za0v.h[w12, 0]}, p0, [%[dst2]]      \n"
          "add     %[dst2], %[dst2], %[dst_stride]      \n"
          "add     w12, w12, #1                         \n"
          "cmp     w12, %w[block_width]                 \n"
          "b.ne    2b                                   \n"
          : [src3] "+r"(src3),                            // %[src3]
            [dst2] "+r"(dst2)                             // %[dst2]
          : [src_stride] "r"((ptrdiff_t)src_stride * 2),  // %[src_stride]
            [dst_stride] "r"((ptrdiff_t)dst_stride * 2),  // %[dst_stride]
            [block_width] "r"(block_width),               // %[block_width]
            [block_height] "r"(block_height)              // %[block_height]
          : "memory", "cc", "w12", "p0", "za");

      src2 += vl;
      width2 -= vl;
    } while (width2 > 0);

    src += (ptrdiff_t)vl * src_stride;
    dst += vl;
    height -= vl;
  } while (height > 0);
}

#if defined(HAS_TRANSPOSEWXH_24_SME)
static const uint8_t kARGBToRGB24Indices_SME[192] = {
    0,   1,   2,   4,   5,   6,   8,   9,   10,  12,  13,  14,  16,  17,  18,
    20,  21,  22,  24,  25,  26,  28,  29,  30,  32,  33,  34,  36,  37,  38,
    40,  41,  42,  44,  45,  46,  48,  49,  50,  52,  53,  54,  56,  57,  58,
    60,  61,  62,  64,  65,  66,  68,  69,  70,  72,  73,  74,  76,  77,  78,
    80,  81,  82,  84,  85,  86,  88,  89,  90,  92,  93,  94,  96,  97,  98,
    100, 101, 102, 104, 105, 106, 108, 109, 110, 112, 113, 114, 116, 117, 118,
    120, 121, 122, 124, 125, 126, 128, 129, 130, 132, 133, 134, 136, 137, 138,
    140, 141, 142, 144, 145, 146, 148, 149, 150, 152, 153, 154, 156, 157, 158,
    160, 161, 162, 164, 165, 166, 168, 169, 170, 172, 173, 174, 176, 177, 178,
    180, 181, 182, 184, 185, 186, 188, 189, 190, 192, 193, 194, 196, 197, 198,
    200, 201, 202, 204, 205, 206, 208, 209, 210, 212, 213, 214, 216, 217, 218,
    220, 221, 222, 224, 225, 226, 228, 229, 230, 232, 233, 234, 236, 237, 238,
    240, 241, 242, 244, 245, 246, 248, 249, 250, 252, 253, 254};

// Transpose arbitrary WxH 24-bit RGB plane using ZA0.B byte tile:
// loads floor(SVL/3) pixels (e.g. 21 px = 63 B @ SVL=512b) x SVL (64) rows
// directly via ld1b without load-side shuffles, then reads R/G/B vertical
// slices, zips into 4 RGBX vectors, compacts with tbl, and writes 3*SVL
// contiguous bytes per output row.
__arm_locally_streaming __arm_new("za") void TransposeWxH_24_SME(
    const uint8_t* src,
    int src_stride,
    uint8_t* dst,
    int dst_stride,
    int width,
    int height) {
  if (width <= 0 || height <= 0) {
    return;
  }
  int vlb;
  asm("cntb %x0" : "=r"(vlb));
  const int vlw = vlb >> 2;
  const int max_px = vlb / 3;
  const int vlw3 = vlw * 3;
  const ptrdiff_t s = src_stride;
  const ptrdiff_t d = dst_stride;
  const uint8_t* src2;
  const uint8_t* src3;
  uint8_t* dst2;
  uint8_t* dst3;
  int bh, w2, bw, bw3;
  asm volatile(
      "whilelt p3.b, wzr, %w[vlw3]                  \n"
      "ld1b    {z30.b}, p3/z, [%[pidx]]             \n"
      "ptrue   p2.b                                 \n"
      "0:                                           \n"
      "cmp     %w[h], %w[vlb]                       \n"
      "csel    %w[bh], %w[vlb], %w[h], gt           \n"
      "mov     %[src2], %[src]                      \n"
      "mov     %[dst2], %[dst]                      \n"
      "mov     %w[w2], %w[w]                        \n"
      "10:                                          \n"
      "cmp     %w[w2], %w[max_px]                   \n"
      "csel    %w[bw], %w[max_px], %w[w2], gt       \n"
      "add     %w[bw3], %w[bw], %w[bw], lsl #1      \n"
      "whilelt p0.b, wzr, %w[bw3]                   \n"
      "mov     %[src3], %[src2]                     \n"
      "mov     w12, #0                              \n"
      "1:                                           \n"
      "ld1b    {za0h.b[w12, 0]}, p0/z, [%[src3]]    \n"
      "add     %[src3], %[src3], %[s]               \n"
      "add     w12, w12, #1                         \n"
      "cmp     w12, %w[bh]                          \n"
      "b.ne    1b                                   \n"
      "mov     %[dst3], %[dst2]                     \n"
      "cmp     %w[bh], %w[vlb]                      \n"
      "b.ne    3f                                   \n"
      "mov     w12, #0                              \n"
      "2:                                           \n"
      "mova    z0.b, p2/m, za0v.b[w12, 0]           \n"
      "mova    z1.b, p2/m, za0v.b[w12, 1]           \n"
      "mova    z2.b, p2/m, za0v.b[w12, 2]           \n"
      "zip1    z3.b, z0.b, z1.b                     \n"
      "zip2    z4.b, z0.b, z1.b                     \n"
      "zip1    z5.b, z2.b, z2.b                     \n"
      "zip2    z6.b, z2.b, z2.b                     \n"
      "zip1    z7.h, z3.h, z5.h                     \n"
      "zip2    z8.h, z3.h, z5.h                     \n"
      "zip1    z9.h, z4.h, z6.h                     \n"
      "zip2    z10.h, z4.h, z6.h                    \n"
      "tbl     z7.b, {z7.b}, z30.b                  \n"
      "tbl     z8.b, {z8.b}, z30.b                  \n"
      "tbl     z9.b, {z9.b}, z30.b                  \n"
      "tbl     z10.b, {z10.b}, z30.b                \n"
      "mov     x13, %[dst3]                         \n"
      "st1b    {z7.b}, p2, [x13]                    \n"
      "add     x13, x13, %x[vlw3]                   \n"
      "st1b    {z8.b}, p2, [x13]                    \n"
      "add     x13, x13, %x[vlw3]                   \n"
      "st1b    {z9.b}, p2, [x13]                    \n"
      "add     x13, x13, %x[vlw3]                   \n"
      "st1b    {z10.b}, p3, [x13]                   \n"
      "add     %[dst3], %[dst3], %[d]               \n"
      "add     w12, w12, #3                         \n"
      "cmp     w12, %w[bw3]                         \n"
      "b.ne    2b                                   \n"
      "b       9f                                   \n"
      "3:                                           \n"
      "mov     w12, #0                              \n"
      "4:                                           \n"
      "mova    z0.b, p2/m, za0v.b[w12, 0]           \n"
      "mova    z1.b, p2/m, za0v.b[w12, 1]           \n"
      "mova    z2.b, p2/m, za0v.b[w12, 2]           \n"
      "zip1    z3.b, z0.b, z1.b                     \n"
      "zip2    z4.b, z0.b, z1.b                     \n"
      "zip1    z5.b, z2.b, z2.b                     \n"
      "zip2    z6.b, z2.b, z2.b                     \n"
      "zip1    z7.h, z3.h, z5.h                     \n"
      "zip2    z8.h, z3.h, z5.h                     \n"
      "zip1    z9.h, z4.h, z6.h                     \n"
      "zip2    z10.h, z4.h, z6.h                    \n"
      "tbl     z7.b, {z7.b}, z30.b                  \n"
      "tbl     z8.b, {z8.b}, z30.b                  \n"
      "tbl     z9.b, {z9.b}, z30.b                  \n"
      "tbl     z10.b, {z10.b}, z30.b                \n"
      "add     w14, %w[bh], %w[bh], lsl #1          \n"
      "mov     x13, %[dst3]                         \n"
      "whilelt p1.b, wzr, w14                       \n"
      "and     p1.b, p1/z, p1.b, p3.b               \n"
      "st1b    {z7.b}, p1, [x13]                    \n"
      "subs    w14, w14, %w[vlw3]                   \n"
      "b.le    5f                                   \n"
      "add     x13, x13, %x[vlw3]                   \n"
      "whilelt p1.b, wzr, w14                       \n"
      "and     p1.b, p1/z, p1.b, p3.b               \n"
      "st1b    {z8.b}, p1, [x13]                    \n"
      "subs    w14, w14, %w[vlw3]                   \n"
      "b.le    5f                                   \n"
      "add     x13, x13, %x[vlw3]                   \n"
      "whilelt p1.b, wzr, w14                       \n"
      "and     p1.b, p1/z, p1.b, p3.b               \n"
      "st1b    {z9.b}, p1, [x13]                    \n"
      "subs    w14, w14, %w[vlw3]                   \n"
      "b.le    5f                                   \n"
      "add     x13, x13, %x[vlw3]                   \n"
      "whilelt p1.b, wzr, w14                       \n"
      "and     p1.b, p1/z, p1.b, p3.b               \n"
      "st1b    {z10.b}, p1, [x13]                   \n"
      "5:                                           \n"
      "add     %[dst3], %[dst3], %[d]               \n"
      "add     w12, w12, #3                         \n"
      "cmp     w12, %w[bw3]                         \n"
      "b.ne    4b                                   \n"
      "9:                                           \n"
      "mov     %[dst2], %[dst3]                     \n"
      "add     %[src2], %[src2], %x[bw3]            \n"
      "subs    %w[w2], %w[w2], %w[bw]               \n"
      "b.gt    10b                                  \n"
      "madd    %[src], %x[s], %x[vlb], %[src]       \n"
      "add     %[dst], %[dst], %x[vlb]              \n"
      "add     %[dst], %[dst], %x[vlb], lsl #1      \n"
      "subs    %w[h], %w[h], %w[vlb]                \n"
      "b.gt    0b                                   \n"
      : [src] "+r"(src), [dst] "+r"(dst), [h] "+r"(height), [src2] "=&r"(src2),
        [src3] "=&r"(src3), [dst2] "=&r"(dst2), [dst3] "=&r"(dst3),
        [bh] "=&r"(bh), [w2] "=&r"(w2), [bw] "=&r"(bw), [bw3] "=&r"(bw3)
      : [s] "r"(s), [d] "r"(d), [w] "r"(width), [vlb] "r"((ptrdiff_t)vlb),
        [max_px] "r"(max_px), [vlw3] "r"((ptrdiff_t)vlw3),
        [pidx] "r"(kARGBToRGB24Indices_SME)
      : "memory", "cc", "x12", "x13", "x14", "p0", "p1", "p2", "p3", "z0", "z1",
        "z2", "z3", "z4", "z5", "z6", "z7", "z8", "z9", "z10", "z30", "za");
}
#endif  // defined(HAS_TRANSPOSEWXH_24_SME)

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#endif  // !defined(LIBYUV_DISABLE_SME) && (defined(CLANG_HAS_SME) ||
        // defined(GCC_HAS_SME)) && defined(__aarch64__)

#ifdef __cplusplus
}  // extern "C"
}  // namespace libyuv
#endif
