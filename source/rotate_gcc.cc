/*
 *  Copyright 2015 The LibYuv Project Authors. All rights reserved.
 *
 *  Use of this source code is governed by a BSD-style license
 *  that can be found in the LICENSE file in the root of the source
 *  tree. An additional intellectual property rights grant can be found
 *  in the file PATENTS. All contributing project authors may
 *  be found in the AUTHORS file in the root of the source tree.
 */

#include "libyuv/rotate_row.h"
#include "libyuv/row.h"

#include <string.h>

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

// This module is for GCC and clang x86 and x64.
#if !defined(LIBYUV_DISABLE_X86) &&               \
    (defined(__x86_64__) || defined(__i386__)) && \
    !defined(LIBYUV_ENABLE_ROWWIN) &&             \
    (!defined(_MSC_VER) || defined(__clang__))

#if defined(HAS_TRANSPOSEWX8_AVX2) || defined(HAS_TRANSPOSEUVWX8_AVX2)
// Transpose 16x8 bytes using 2 lanes of AVX2. Source row r is in lane r / 4
// of ymm(r % 4). Byte and word unpacks produce 4-row column chunks in each
// lane; vperm2i128 + dword unpack join rows 0..3 and 4..7. Each 128-bit lane
// holds 8 bytes for dst_a (low 64 bits) and 8 bytes for dst_b (high 64 bits).
// Width is a multiple of 16 bytes.
static void TransposeWx8_Byte_AVX2(const uint8_t* src,
                                   int src_stride,
                                   uint8_t* dst_a,
                                   int dst_stride_a,
                                   uint8_t* dst_b,
                                   int dst_stride_b,
                                   int byte_width) {
  const ptrdiff_t d_a = dst_stride_a;
  const ptrdiff_t d_b = dst_stride_b;
  uintptr_t temp;
  asm volatile(
      "1:          \n"
      "vmovdqu     (%[src]),%%xmm0               \n"
      "vmovdqu     (%[src],%[src_stride]),%%xmm1 \n"
      "lea         (%[src],%[src_stride],2),%[temp] \n"
      "lea         0x10(%[src]),%[src]           \n"
      "vmovdqu     (%[temp]),%%xmm2              \n"
      "vmovdqu     (%[temp],%[src_stride]),%%xmm3 \n"
      "lea         (%[temp],%[src_stride],2),%[temp] \n"
      "vinserti128 $1,(%[temp]),%%ymm0,%%ymm0    \n"
      "vinserti128 $1,(%[temp],%[src_stride]),%%ymm1,%%ymm1 \n"
      "lea         (%[temp],%[src_stride],2),%[temp] \n"
      "vinserti128 $1,(%[temp]),%%ymm2,%%ymm2    \n"
      "vinserti128 $1,(%[temp],%[src_stride]),%%ymm3,%%ymm3 \n"

      "vpunpcklbw  %%ymm1,%%ymm0,%%ymm4          \n"
      "vpunpckhbw  %%ymm1,%%ymm0,%%ymm5          \n"
      "vpunpcklbw  %%ymm3,%%ymm2,%%ymm6          \n"
      "vpunpckhbw  %%ymm3,%%ymm2,%%ymm7          \n"

      "vpunpcklwd  %%ymm6,%%ymm4,%%ymm0          \n"
      "vpunpckhwd  %%ymm6,%%ymm4,%%ymm1          \n"
      "vpunpcklwd  %%ymm7,%%ymm5,%%ymm2          \n"
      "vpunpckhwd  %%ymm7,%%ymm5,%%ymm3          \n"

      "vperm2i128  $0x20,%%ymm1,%%ymm0,%%ymm4    \n"
      "vperm2i128  $0x31,%%ymm1,%%ymm0,%%ymm5    \n"
      "vperm2i128  $0x20,%%ymm3,%%ymm2,%%ymm6    \n"
      "vperm2i128  $0x31,%%ymm3,%%ymm2,%%ymm7    \n"

      "vpunpckldq  %%ymm5,%%ymm4,%%ymm0          \n"
      "vpunpckhdq  %%ymm5,%%ymm4,%%ymm1          \n"
      "vpunpckldq  %%ymm7,%%ymm6,%%ymm2          \n"
      "vpunpckhdq  %%ymm7,%%ymm6,%%ymm3          \n"

      "vmovq       %%xmm0,(%[dst_a])             \n"
      "vmovhpd     %%xmm0,(%[dst_b])             \n"
      "add         %[dst_stride_a],%[dst_a]      \n"
      "add         %[dst_stride_b],%[dst_b]      \n"
      "vmovq       %%xmm1,(%[dst_a])             \n"
      "vmovhpd     %%xmm1,(%[dst_b])             \n"
      "add         %[dst_stride_a],%[dst_a]      \n"
      "add         %[dst_stride_b],%[dst_b]      \n"
      "vextracti128 $1,%%ymm0,%%xmm4             \n"
      "vextracti128 $1,%%ymm1,%%xmm5             \n"
      "vmovq       %%xmm4,(%[dst_a])             \n"
      "vmovhpd     %%xmm4,(%[dst_b])             \n"
      "add         %[dst_stride_a],%[dst_a]      \n"
      "add         %[dst_stride_b],%[dst_b]      \n"
      "vmovq       %%xmm5,(%[dst_a])             \n"
      "vmovhpd     %%xmm5,(%[dst_b])             \n"
      "add         %[dst_stride_a],%[dst_a]      \n"
      "add         %[dst_stride_b],%[dst_b]      \n"
      "vmovq       %%xmm2,(%[dst_a])             \n"
      "vmovhpd     %%xmm2,(%[dst_b])             \n"
      "add         %[dst_stride_a],%[dst_a]      \n"
      "add         %[dst_stride_b],%[dst_b]      \n"
      "vmovq       %%xmm3,(%[dst_a])             \n"
      "vmovhpd     %%xmm3,(%[dst_b])             \n"
      "add         %[dst_stride_a],%[dst_a]      \n"
      "add         %[dst_stride_b],%[dst_b]      \n"
      "vextracti128 $1,%%ymm2,%%xmm6             \n"
      "vextracti128 $1,%%ymm3,%%xmm7             \n"
      "vmovq       %%xmm6,(%[dst_a])             \n"
      "vmovhpd     %%xmm6,(%[dst_b])             \n"
      "add         %[dst_stride_a],%[dst_a]      \n"
      "add         %[dst_stride_b],%[dst_b]      \n"
      "vmovq       %%xmm7,(%[dst_a])             \n"
      "vmovhpd     %%xmm7,(%[dst_b])             \n"
      "add         %[dst_stride_a],%[dst_a]      \n"
      "add         %[dst_stride_b],%[dst_b]      \n"
      "subl        $0x10,%[width]                \n"
      "jg          1b                            \n"
      "vzeroupper  \n"
      : [src] "+r"(src), [dst_a] "+r"(dst_a), [dst_b] "+r"(dst_b),
        [width] "+rm"(byte_width), [temp] "=&r"(temp)
      : [src_stride] "r"((ptrdiff_t)src_stride), [dst_stride_a] "rm"(d_a),
        [dst_stride_b] "rm"(d_b)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7");
}
#endif  // defined(HAS_TRANSPOSEWX8_AVX2) || defined(HAS_TRANSPOSEUVWX8_AVX2)

#if defined(HAS_TRANSPOSEWX8_AVX2)
void TransposeWx8_AVX2(const uint8_t* src,
                       int src_stride,
                       uint8_t* dst,
                       int dst_stride,
                       int width) {
  TransposeWx8_Byte_AVX2(src, src_stride, dst, dst_stride * 2, dst + dst_stride,
                         dst_stride * 2, width);
}
#endif  // defined(HAS_TRANSPOSEWX8_AVX2)

#if defined(HAS_TRANSPOSEUVWX8_AVX2)
void TransposeUVWx8_AVX2(const uint8_t* src,
                         int src_stride,
                         uint8_t* dst_a,
                         int dst_stride_a,
                         uint8_t* dst_b,
                         int dst_stride_b,
                         int width) {
  TransposeWx8_Byte_AVX2(src, src_stride, dst_a, dst_stride_a, dst_b,
                         dst_stride_b, width * 2);
}
#endif  // defined(HAS_TRANSPOSEUVWX8_AVX2)

#if defined(HAS_TRANSPOSEWX16_AVX512BW) || defined(HAS_TRANSPOSEUVWX16_AVX512BW)
// Dword permutes to gather 16 rows of a column from 4 lanes.
static const uint32_t kPermdTranspose_AVX512BW[32] = {
    0, 4, 8, 12, 2, 6, 10, 14, 16, 20, 24, 28, 18, 22, 26, 30,
    1, 5, 9, 13, 3, 7, 11, 15, 17, 21, 25, 29, 19, 23, 27, 31};

// Transpose 16x16 bytes held in 4 lanes of 4 zmm registers.
// Source row r is in lane r / 4 of zmm(r % 4). Outputs zmm0..zmm3 are 16
// destination rows, lane n of zmm0/zmm2 for dst_a and lane n of zmm1/zmm3
// for dst_b.
#define TRANSPOSE16X16_AVX512BW                  \
  "vpunpcklbw  %%zmm1,%%zmm0,%%zmm4          \n" \
  "vpunpckhbw  %%zmm1,%%zmm0,%%zmm5          \n" \
  "vpunpcklbw  %%zmm3,%%zmm2,%%zmm0          \n" \
  "vpunpckhbw  %%zmm3,%%zmm2,%%zmm1          \n" \
  "vpunpcklwd  %%zmm0,%%zmm4,%%zmm2          \n" \
  "vpunpckhwd  %%zmm0,%%zmm4,%%zmm3          \n" \
  "vpunpcklwd  %%zmm1,%%zmm5,%%zmm4          \n" \
  "vpunpckhwd  %%zmm1,%%zmm5,%%zmm5          \n" \
  "vmovdqa64   %%zmm2,%%zmm0                 \n" \
  "vpermt2d    %%zmm4,%%zmm6,%%zmm0          \n" \
  "vmovdqa64   %%zmm2,%%zmm1                 \n" \
  "vpermt2d    %%zmm4,%%zmm7,%%zmm1          \n" \
  "vmovdqa64   %%zmm3,%%zmm2                 \n" \
  "vpermt2d    %%zmm5,%%zmm6,%%zmm2          \n" \
  "vpermt2d    %%zmm5,%%zmm7,%%zmm3          \n"

// Transpose 16x16 bytes using 4 lanes of AVX512BW with tail masking.
// Can be used for 8-bit planar transpose (dst_a = even rows, dst_b = odd rows)
// or 16-bit UV split transpose (dst_a = U plane, dst_b = V plane).
// TODO(fbarchard): Port to rotate_win.cc using intrinsics.
// TODO(fbarchard): Use for ARGB (32 bit) and 16 bit channel transposes.
// TODO(fbarchard): Consider removing in favor of TransposeWx16_Byte_AVX2,
// which is within 10% of AVX512BW on most CPUs.
LIBYUV_TARGET_AVX512BW
static void TransposeWx16_Byte_AVX512BW(const uint8_t* src,
                                        int src_stride,
                                        uint8_t* dst_a,
                                        int dst_stride_a,
                                        uint8_t* dst_b,
                                        int dst_stride_b,
                                        int byte_width) {
  uintptr_t temp;
  asm volatile(
      "vmovdqu32   (%[shuf]),%%zmm6              \n"
      "vmovdqu32   0x40(%[shuf]),%%zmm7          \n"
      "sub         $0x10,%[width]                \n"
      "jl          2f                            \n"

      // Main loop: 16 source rows x 16 bytes.
      LABELALIGN
      "1:          \n"
      "vmovdqu     (%[src]),%%xmm0 \n"
      "vmovdqu     (%[src],%[src_stride]),%%xmm1 \n"
      "lea         (%[src],%[src_stride],2),%[temp] \n"
      "lea         0x10(%[src]),%[src] \n"
      "vmovdqu     (%[temp]),%%xmm2 \n"
      "vmovdqu     (%[temp],%[src_stride]),%%xmm3 \n"
      "lea         (%[temp],%[src_stride],2),%[temp] \n"
      "vinserti32x4 $1,(%[temp]),%%zmm0,%%zmm0 \n"
      "vinserti32x4 $1,(%[temp],%[src_stride]),%%zmm1,%%zmm1 \n"
      "lea         (%[temp],%[src_stride],2),%[temp] \n"
      "vinserti32x4 $1,(%[temp]),%%zmm2,%%zmm2 \n"
      "vinserti32x4 $1,(%[temp],%[src_stride]),%%zmm3,%%zmm3 \n"
      "lea         (%[temp],%[src_stride],2),%[temp] \n"
      "vinserti32x4 $2,(%[temp]),%%zmm0,%%zmm0 \n"
      "vinserti32x4 $2,(%[temp],%[src_stride]),%%zmm1,%%zmm1 \n"
      "lea         (%[temp],%[src_stride],2),%[temp] \n"
      "vinserti32x4 $2,(%[temp]),%%zmm2,%%zmm2 \n"
      "vinserti32x4 $2,(%[temp],%[src_stride]),%%zmm3,%%zmm3 \n"
      "lea         (%[temp],%[src_stride],2),%[temp] \n"
      "vinserti32x4 $3,(%[temp]),%%zmm0,%%zmm0 \n"
      "vinserti32x4 $3,(%[temp],%[src_stride]),%%zmm1,%%zmm1 \n"
      "lea         (%[temp],%[src_stride],2),%[temp] \n"
      "vinserti32x4 $3,(%[temp]),%%zmm2,%%zmm2 \n"
      "vinserti32x4 $3,(%[temp],%[src_stride]),%%zmm3,%%zmm3 \n"

      TRANSPOSE16X16_AVX512BW

      "vmovdqu     %%xmm0,(%[dst_a])             \n"
      "vmovdqu     %%xmm1,(%[dst_b])             \n"
      "vextracti32x4 $1,%%zmm0,(%[dst_a],%[dst_stride_a]) \n"
      "vextracti32x4 $1,%%zmm1,(%[dst_b],%[dst_stride_b]) \n"
      "lea         (%[dst_a],%[dst_stride_a],2),%[dst_a] \n"
      "lea         (%[dst_b],%[dst_stride_b],2),%[dst_b] \n"
      "vmovdqu     %%xmm2,(%[dst_a])             \n"
      "vmovdqu     %%xmm3,(%[dst_b])             \n"
      "vextracti32x4 $1,%%zmm2,(%[dst_a],%[dst_stride_a]) \n"
      "vextracti32x4 $1,%%zmm3,(%[dst_b],%[dst_stride_b]) \n"
      "lea         (%[dst_a],%[dst_stride_a],2),%[dst_a] \n"
      "lea         (%[dst_b],%[dst_stride_b],2),%[dst_b] \n"
      "vextracti32x4 $2,%%zmm0,(%[dst_a])        \n"
      "vextracti32x4 $2,%%zmm1,(%[dst_b])        \n"
      "vextracti32x4 $3,%%zmm0,(%[dst_a],%[dst_stride_a]) \n"
      "vextracti32x4 $3,%%zmm1,(%[dst_b],%[dst_stride_b]) \n"
      "lea         (%[dst_a],%[dst_stride_a],2),%[dst_a] \n"
      "lea         (%[dst_b],%[dst_stride_b],2),%[dst_b] \n"
      "vextracti32x4 $2,%%zmm2,(%[dst_a])        \n"
      "vextracti32x4 $2,%%zmm3,(%[dst_b])        \n"
      "vextracti32x4 $3,%%zmm2,(%[dst_a],%[dst_stride_a]) \n"
      "vextracti32x4 $3,%%zmm3,(%[dst_b],%[dst_stride_b]) \n"
      "lea         (%[dst_a],%[dst_stride_a],2),%[dst_a] \n"
      "lea         (%[dst_b],%[dst_stride_b],2),%[dst_b] \n"
      "sub         $0x10,%[width]                \n"
      "jge         1b                            \n"

      // Remainder: 1 to 15 bytes, masked loads.
      "2:          \n"
      "add         $0x10,%[width]                \n"
      "je          99f                           \n"
      "mov         $-1,%k[temp]                  \n"
      "bzhi        %k[width],%k[temp],%k[temp]   \n"
      "kmovw       %k[temp],%%k1                 \n"
      "vmovdqu8    (%[src]),%%xmm0%{%%k1%}%{z%} \n"
      "vmovdqu8    (%[src],%[src_stride]),%%xmm1%{%%k1%}%{z%} \n"
      "lea         (%[src],%[src_stride],2),%[src] \n"
      "vmovdqu8    (%[src]),%%xmm2%{%%k1%}%{z%} \n"
      "vmovdqu8    (%[src],%[src_stride]),%%xmm3%{%%k1%}%{z%} \n"
      "lea         (%[src],%[src_stride],2),%[src] \n"
      "vmovdqu8    (%[src]),%%xmm4%{%%k1%}%{z%} \n"
      "vinserti32x4 $1,%%xmm4,%%zmm0,%%zmm0 \n"
      "vmovdqu8    (%[src],%[src_stride]),%%xmm4%{%%k1%}%{z%} \n"
      "vinserti32x4 $1,%%xmm4,%%zmm1,%%zmm1 \n"
      "lea         (%[src],%[src_stride],2),%[src] \n"
      "vmovdqu8    (%[src]),%%xmm4%{%%k1%}%{z%} \n"
      "vinserti32x4 $1,%%xmm4,%%zmm2,%%zmm2 \n"
      "vmovdqu8    (%[src],%[src_stride]),%%xmm4%{%%k1%}%{z%} \n"
      "vinserti32x4 $1,%%xmm4,%%zmm3,%%zmm3 \n"
      "lea         (%[src],%[src_stride],2),%[src] \n"
      "vmovdqu8    (%[src]),%%xmm4%{%%k1%}%{z%} \n"
      "vinserti32x4 $2,%%xmm4,%%zmm0,%%zmm0 \n"
      "vmovdqu8    (%[src],%[src_stride]),%%xmm4%{%%k1%}%{z%} \n"
      "vinserti32x4 $2,%%xmm4,%%zmm1,%%zmm1 \n"
      "lea         (%[src],%[src_stride],2),%[src] \n"
      "vmovdqu8    (%[src]),%%xmm4%{%%k1%}%{z%} \n"
      "vinserti32x4 $2,%%xmm4,%%zmm2,%%zmm2 \n"
      "vmovdqu8    (%[src],%[src_stride]),%%xmm4%{%%k1%}%{z%} \n"
      "vinserti32x4 $2,%%xmm4,%%zmm3,%%zmm3 \n"
      "lea         (%[src],%[src_stride],2),%[src] \n"
      "vmovdqu8    (%[src]),%%xmm4%{%%k1%}%{z%} \n"
      "vinserti32x4 $3,%%xmm4,%%zmm0,%%zmm0 \n"
      "vmovdqu8    (%[src],%[src_stride]),%%xmm4%{%%k1%}%{z%} \n"
      "vinserti32x4 $3,%%xmm4,%%zmm1,%%zmm1 \n"
      "lea         (%[src],%[src_stride],2),%[src] \n"
      "vmovdqu8    (%[src]),%%xmm4%{%%k1%}%{z%} \n"
      "vinserti32x4 $3,%%xmm4,%%zmm2,%%zmm2 \n"
      "vmovdqu8    (%[src],%[src_stride]),%%xmm4%{%%k1%}%{z%} \n"
      "vinserti32x4 $3,%%xmm4,%%zmm3,%%zmm3 \n"

      TRANSPOSE16X16_AVX512BW

      // Store 1 destination row per remaining byte.
      "vmovdqu     %%xmm0,(%[dst_a])             \n"
      "sub         $0x1,%[width]                 \n"
      "je          99f                           \n"
      "vmovdqu     %%xmm1,(%[dst_b])             \n"
      "sub         $0x1,%[width]                 \n"
      "je          99f                           \n"
      "vextracti32x4 $1,%%zmm0,(%[dst_a],%[dst_stride_a]) \n"
      "lea         (%[dst_a],%[dst_stride_a],2),%[dst_a] \n"
      "sub         $0x1,%[width]                 \n"
      "je          99f                           \n"
      "vextracti32x4 $1,%%zmm1,(%[dst_b],%[dst_stride_b]) \n"
      "lea         (%[dst_b],%[dst_stride_b],2),%[dst_b] \n"
      "sub         $0x1,%[width]                 \n"
      "je          99f                           \n"
      "vmovdqu     %%xmm2,(%[dst_a])             \n"
      "sub         $0x1,%[width]                 \n"
      "je          99f                           \n"
      "vmovdqu     %%xmm3,(%[dst_b])             \n"
      "sub         $0x1,%[width]                 \n"
      "je          99f                           \n"
      "vextracti32x4 $1,%%zmm2,(%[dst_a],%[dst_stride_a]) \n"
      "lea         (%[dst_a],%[dst_stride_a],2),%[dst_a] \n"
      "sub         $0x1,%[width]                 \n"
      "je          99f                           \n"
      "vextracti32x4 $1,%%zmm3,(%[dst_b],%[dst_stride_b]) \n"
      "lea         (%[dst_b],%[dst_stride_b],2),%[dst_b] \n"
      "sub         $0x1,%[width]                 \n"
      "je          99f                           \n"
      "vextracti32x4 $2,%%zmm0,(%[dst_a])        \n"
      "sub         $0x1,%[width]                 \n"
      "je          99f                           \n"
      "vextracti32x4 $2,%%zmm1,(%[dst_b])        \n"
      "sub         $0x1,%[width]                 \n"
      "je          99f                           \n"
      "vextracti32x4 $3,%%zmm0,(%[dst_a],%[dst_stride_a]) \n"
      "lea         (%[dst_a],%[dst_stride_a],2),%[dst_a] \n"
      "sub         $0x1,%[width]                 \n"
      "je          99f                           \n"
      "vextracti32x4 $3,%%zmm1,(%[dst_b],%[dst_stride_b]) \n"
      "lea         (%[dst_b],%[dst_stride_b],2),%[dst_b] \n"
      "sub         $0x1,%[width]                 \n"
      "je          99f                           \n"
      "vextracti32x4 $2,%%zmm2,(%[dst_a])        \n"
      "sub         $0x1,%[width]                 \n"
      "je          99f                           \n"
      "vextracti32x4 $2,%%zmm3,(%[dst_b])        \n"
      "sub         $0x1,%[width]                 \n"
      "je          99f                           \n"
      "vextracti32x4 $3,%%zmm2,(%[dst_a],%[dst_stride_a]) \n"

      "99:         \n"
      "vzeroupper  \n"
      : [src] "+r"(src), [dst_a] "+r"(dst_a), [dst_b] "+r"(dst_b),
        [width] "+r"(byte_width), [temp] "=&r"(temp)
      : [src_stride] "r"((ptrdiff_t)src_stride),
        [dst_stride_a] "r"((ptrdiff_t)dst_stride_a),
        [dst_stride_b] "r"((ptrdiff_t)dst_stride_b),
        [shuf] "r"(kPermdTranspose_AVX512BW)
      : "memory", "cc", "k1", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5",
        "xmm6", "xmm7");
}
#undef TRANSPOSE16X16_AVX512BW
#endif  // defined(HAS_TRANSPOSEWX16_AVX512BW) ||
        // defined(HAS_TRANSPOSEUVWX16_AVX512BW)

#if defined(HAS_TRANSPOSEWX16_AVX512BW)
void TransposeWx16_AVX512BW(const uint8_t* src,
                            int src_stride,
                            uint8_t* dst,
                            int dst_stride,
                            int width) {
  TransposeWx16_Byte_AVX512BW(src, src_stride, dst, dst_stride * 2,
                              dst + (width > 1 ? dst_stride : 0),
                              dst_stride * 2, width);
}
#endif  // defined(HAS_TRANSPOSEWX16_AVX512BW)

#if defined(HAS_TRANSPOSEUVWX16_AVX512BW)
void TransposeUVWx16_AVX512BW(const uint8_t* src,
                              int src_stride,
                              uint8_t* dst_a,
                              int dst_stride_a,
                              uint8_t* dst_b,
                              int dst_stride_b,
                              int width) {
  TransposeWx16_Byte_AVX512BW(src, src_stride, dst_a, dst_stride_a, dst_b,
                              dst_stride_b, width * 2);
}
#endif  // defined(HAS_TRANSPOSEUVWX16_AVX512BW)

#if defined(HAS_TRANSPOSEWXH_ACEV1) || defined(HAS_TRANSPOSEUVWXH_ACEV1) || \
    defined(HAS_TRANSPOSEWXH_16_ACEV1) || defined(HAS_TRANSPOSEWXH_32_ACEV1)
// Palette 2 tile configuration: 8 tiles of 16 rows x 64 bytes (16 dwords).
alignas(64) static const uint8_t kTileCfgPalette2[64] = {2};
#endif

#if defined(HAS_TRANSPOSEWXH_ACEV1)
LIBYUV_TARGET_ACEV1
void TransposeWxH_ACEV1(const uint8_t* src,
                        int src_stride,
                        uint8_t* dst,
                        int dst_stride,
                        int width,
                        int height) {
  if (width <= 0 || height <= 0) {
    return;
  }
  const uint8_t* src2;
  const uint8_t* src3;
  uint8_t* dst2;
  int w;
  int cnt;
  asm volatile(
      "ldtilecfg %[tilecfg]                             \n"

      // Process up to 16 rows per iteration of the outer loop.
      "1:                                               \n"
      "movl      $16, %k[cnt]                           \n"
      "cmpl      $16, %k[height]                        \n"
      "cmovlel   %k[height], %k[cnt]                    \n"
      "movl      $-1, %%eax                             \n"
      "bzhil     %k[cnt], %%eax, %%eax                  \n"
      "kmovw     %%eax, %%k2                            \n"
      "movq      %[src], %[src2]                        \n"
      "movq      %[dst], %[dst2]                        \n"
      "movl      %[width], %k[w]                        \n"

      // Process up to 16 columns per iteration of the inner loop.
      "2:                                               \n"
      "movl      $16, %%eax                             \n"
      "cmpl      $16, %k[w]                             \n"
      "cmovlel   %k[w], %%eax                           \n"
      "movl      $-1, %k[cnt]                           \n"
      "bzhil     %%eax, %k[cnt], %k[cnt]                \n"
      "kmovw     %k[cnt], %%k1                          \n"
      "movq      %[src2], %[src3]                       \n"

      // Load H <= 16 rows into TMM0 columns.
      "movl      $16, %k[cnt]                           \n"
      "cmpl      $16, %k[height]                        \n"
      "cmovlel   %k[height], %k[cnt]                    \n"
      "xorl      %%eax, %%eax                           \n"
      "3:                                               \n"
      "vpmovzxbd (%[src3]), %%zmm0%{%%k1%}%{z%}         \n"
      // tilemovcol %eax, %zmm0, %tmm0
      ".byte     0x62, 0xf2, 0xfd, 0x48, 0x4b, 0xc0     \n"
      "addq      %[src_stride], %[src3]                 \n"
      "incl      %%eax                                  \n"
      "cmpl      %k[cnt], %%eax                         \n"
      "jne       3b                                     \n"

      // Store W <= 16 rows from TMM0 rows.
      "movl      $16, %k[cnt]                           \n"
      "cmpl      $16, %k[w]                             \n"
      "cmovlel   %k[w], %k[cnt]                         \n"
      "xorl      %%eax, %%eax                           \n"
      "4:                                               \n"
      // tilemovrow %eax, %tmm0, %zmm0
      ".byte     0x62, 0xf2, 0x7d, 0x48, 0x4a, 0xc0     \n"
      "vpmovdb   %%zmm0, (%[dst2])%{%%k2%}              \n"
      "addq      %[dst_stride], %[dst2]                 \n"
      "incl      %%eax                                  \n"
      "cmpl      %k[cnt], %%eax                         \n"
      "jne       4b                                     \n"

      "addq      $16, %[src2]                           \n"
      "subl      $16, %k[w]                             \n"
      "jg        2b                                     \n"

      "movq      %[src_stride], %%rax                   \n"
      "salq      $4, %%rax                              \n"
      "addq      %%rax, %[src]                          \n"
      "addq      $16, %[dst]                            \n"
      "subl      $16, %k[height]                        \n"
      "jg        1b                                     \n"

      "tilerelease                                      \n"
      "vzeroupper                                       \n"
      : [src] "+r"(src),                          // %[src]
        [dst] "+r"(dst),                          // %[dst]
        [height] "+r"(height),                    // %[height]
        [src2] "=&r"(src2),                       // %[src2]
        [src3] "=&r"(src3),                       // %[src3]
        [dst2] "=&r"(dst2),                       // %[dst2]
        [w] "=&r"(w),                             // %[w]
        [cnt] "=&r"(cnt)                          // %[cnt]
      : [src_stride] "r"((ptrdiff_t)src_stride),  // %[src_stride]
        [dst_stride] "r"((ptrdiff_t)dst_stride),  // %[dst_stride]
        [width] "rm"(width),                      // %[width]
        [tilecfg] "m"(kTileCfgPalette2)           // %[tilecfg]
      : "memory", "cc", "rax", "k1", "k2", "xmm0"
#if defined(__clang__)
        ,
        "tmm0"
#endif
  );
}
#endif  // defined(HAS_TRANSPOSEWXH_ACEV1)

#if defined(HAS_TRANSPOSEUVWXH_ACEV1)
LIBYUV_TARGET_ACEV1
void TransposeUVWxH_ACEV1(const uint8_t* src,
                          int src_stride,
                          uint8_t* dst_a,
                          int dst_stride_a,
                          uint8_t* dst_b,
                          int dst_stride_b,
                          int width,
                          int height) {
  if (width <= 0 || height <= 0) {
    return;
  }
  const uint8_t* src2;
  const uint8_t* src3;
  uint8_t* dst2_a;
  uint8_t* dst2_b;
  int w;
  int cnt;
  asm volatile(
      "ldtilecfg %[tilecfg]                             \n"

      // Process up to 16 rows per iteration of the outer loop.
      "1:                                               \n"
      "movl      $16, %k[cnt]                           \n"
      "cmpl      $16, %k[height]                        \n"
      "cmovlel   %k[height], %k[cnt]                    \n"
      "movl      $-1, %%eax                             \n"
      "bzhil     %k[cnt], %%eax, %%eax                  \n"
      "kmovw     %%eax, %%k2                            \n"
      "movq      %[src], %[src2]                        \n"
      "movq      %[dst_a], %[dst2_a]                    \n"
      "movq      %[dst_b], %[dst2_b]                    \n"
      "movl      %[width], %k[w]                        \n"

      // Process up to 16 UV pairs per iteration of the inner loop.
      "2:                                               \n"
      "movl      $16, %%eax                             \n"
      "cmpl      $16, %k[w]                             \n"
      "cmovlel   %k[w], %%eax                           \n"
      "movl      $-1, %k[cnt]                           \n"
      "bzhil     %%eax, %k[cnt], %k[cnt]                \n"
      "kmovw     %k[cnt], %%k1                          \n"
      "movq      %[src2], %[src3]                       \n"

      // Load H <= 16 rows of UV pairs into TMM0 columns.
      "movl      $16, %k[cnt]                           \n"
      "cmpl      $16, %k[height]                        \n"
      "cmovlel   %k[height], %k[cnt]                    \n"
      "xorl      %%eax, %%eax                           \n"
      "3:                                               \n"
      "vpmovzxwd (%[src3]), %%zmm0%{%%k1%}%{z%}         \n"
      // tilemovcol %eax, %zmm0, %tmm0
      ".byte     0x62, 0xf2, 0xfd, 0x48, 0x4b, 0xc0     \n"
      "addq      %[src_stride], %[src3]                 \n"
      "incl      %%eax                                  \n"
      "cmpl      %k[cnt], %%eax                         \n"
      "jne       3b                                     \n"

      // Store W <= 16 U and V rows from TMM0 rows.
      "movl      $16, %k[cnt]                           \n"
      "cmpl      $16, %k[w]                             \n"
      "cmovlel   %k[w], %k[cnt]                         \n"
      "xorl      %%eax, %%eax                           \n"
      "4:                                               \n"
      // tilemovrow %eax, %tmm0, %zmm0
      ".byte     0x62, 0xf2, 0x7d, 0x48, 0x4a, 0xc0     \n"
      "vpmovdb   %%zmm0, (%[dst2_a])%{%%k2%}            \n"
      "vpsrld    $8, %%zmm0, %%zmm0                     \n"
      "vpmovdb   %%zmm0, (%[dst2_b])%{%%k2%}            \n"
      "addq      %[dst_stride_a], %[dst2_a]             \n"
      "addq      %[dst_stride_b], %[dst2_b]             \n"
      "incl      %%eax                                  \n"
      "cmpl      %k[cnt], %%eax                         \n"
      "jne       4b                                     \n"

      "addq      $32, %[src2]                           \n"
      "subl      $16, %k[w]                             \n"
      "jg        2b                                     \n"

      "movq      %[src_stride], %%rax                   \n"
      "salq      $4, %%rax                              \n"
      "addq      %%rax, %[src]                          \n"
      "addq      $16, %[dst_a]                          \n"
      "addq      $16, %[dst_b]                          \n"
      "subl      $16, %k[height]                        \n"
      "jg        1b                                     \n"

      "tilerelease                                      \n"
      "vzeroupper                                       \n"
      : [src] "+m"(src),                              // %[src]
        [dst_a] "+m"(dst_a),                          // %[dst_a]
        [dst_b] "+m"(dst_b),                          // %[dst_b]
        [height] "+r"(height),                        // %[height]
        [src2] "=&r"(src2),                           // %[src2]
        [src3] "=&r"(src3),                           // %[src3]
        [dst2_a] "=&r"(dst2_a),                       // %[dst2_a]
        [dst2_b] "=&r"(dst2_b),                       // %[dst2_b]
        [w] "=&r"(w),                                 // %[w]
        [cnt] "=&r"(cnt)                              // %[cnt]
      : [src_stride] "r"((ptrdiff_t)src_stride),      // %[src_stride]
        [dst_stride_a] "r"((ptrdiff_t)dst_stride_a),  // %[dst_stride_a]
        [dst_stride_b] "r"((ptrdiff_t)dst_stride_b),  // %[dst_stride_b]
        [width] "m"(width),                           // %[width]
        [tilecfg] "m"(kTileCfgPalette2)               // %[tilecfg]
      : "memory", "cc", "rax", "k1", "k2", "xmm0"
#if defined(__clang__)
        ,
        "tmm0"
#endif
  );
}
#endif  // defined(HAS_TRANSPOSEUVWXH_ACEV1)

#if defined(__x86_64__)
#if defined(HAS_TRANSPOSEWX16_AVX2) || defined(HAS_TRANSPOSEUVWX16_AVX2)
// Transpose 16x16 bytes using 2 lanes of AVX2. Source row r is in lane r / 8
// of ymm(r % 8). 3 unpack stages leave each lane with 2 columns x 8 rows, and
// vpermq joins the rows 0..7 and 8..15 halves. Lane 0 of each output is an
// even column for dst_a and lane 1 an odd column for dst_b.
// Width is a multiple of 16 bytes.
static void TransposeWx16_Byte_AVX2(const uint8_t* src,
                                    int src_stride,
                                    uint8_t* dst_a,
                                    int dst_stride_a,
                                    uint8_t* dst_b,
                                    int dst_stride_b,
                                    int byte_width) {
  uintptr_t temp;
  asm volatile(
      "1:          \n"
      "vmovdqu     (%[src]),%%xmm0               \n"
      "vmovdqu     (%[src],%[src_stride]),%%xmm1 \n"
      "lea         (%[src],%[src_stride],2),%[temp] \n"
      "lea         0x10(%[src]),%[src]           \n"
      "vmovdqu     (%[temp]),%%xmm2              \n"
      "vmovdqu     (%[temp],%[src_stride]),%%xmm3 \n"
      "lea         (%[temp],%[src_stride],2),%[temp] \n"
      "vmovdqu     (%[temp]),%%xmm4              \n"
      "vmovdqu     (%[temp],%[src_stride]),%%xmm5 \n"
      "lea         (%[temp],%[src_stride],2),%[temp] \n"
      "vmovdqu     (%[temp]),%%xmm6              \n"
      "vmovdqu     (%[temp],%[src_stride]),%%xmm7 \n"
      "lea         (%[temp],%[src_stride],2),%[temp] \n"
      "vinserti128 $1,(%[temp]),%%ymm0,%%ymm0    \n"
      "vinserti128 $1,(%[temp],%[src_stride]),%%ymm1,%%ymm1 \n"
      "lea         (%[temp],%[src_stride],2),%[temp] \n"
      "vinserti128 $1,(%[temp]),%%ymm2,%%ymm2    \n"
      "vinserti128 $1,(%[temp],%[src_stride]),%%ymm3,%%ymm3 \n"
      "lea         (%[temp],%[src_stride],2),%[temp] \n"
      "vinserti128 $1,(%[temp]),%%ymm4,%%ymm4    \n"
      "vinserti128 $1,(%[temp],%[src_stride]),%%ymm5,%%ymm5 \n"
      "lea         (%[temp],%[src_stride],2),%[temp] \n"
      "vinserti128 $1,(%[temp]),%%ymm6,%%ymm6    \n"
      "vinserti128 $1,(%[temp],%[src_stride]),%%ymm7,%%ymm7 \n"

      "vpunpcklbw  %%ymm1,%%ymm0,%%ymm8          \n"
      "vpunpckhbw  %%ymm1,%%ymm0,%%ymm9          \n"
      "vpunpcklbw  %%ymm3,%%ymm2,%%ymm10         \n"
      "vpunpckhbw  %%ymm3,%%ymm2,%%ymm11         \n"
      "vpunpcklbw  %%ymm5,%%ymm4,%%ymm12         \n"
      "vpunpckhbw  %%ymm5,%%ymm4,%%ymm13         \n"
      "vpunpcklbw  %%ymm7,%%ymm6,%%ymm14         \n"
      "vpunpckhbw  %%ymm7,%%ymm6,%%ymm15         \n"

      "vpunpcklwd  %%ymm10,%%ymm8,%%ymm0         \n"
      "vpunpckhwd  %%ymm10,%%ymm8,%%ymm1         \n"
      "vpunpcklwd  %%ymm11,%%ymm9,%%ymm2         \n"
      "vpunpckhwd  %%ymm11,%%ymm9,%%ymm3         \n"
      "vpunpcklwd  %%ymm14,%%ymm12,%%ymm4        \n"
      "vpunpckhwd  %%ymm14,%%ymm12,%%ymm5        \n"
      "vpunpcklwd  %%ymm15,%%ymm13,%%ymm6        \n"
      "vpunpckhwd  %%ymm15,%%ymm13,%%ymm7        \n"

      "vpunpckldq  %%ymm4,%%ymm0,%%ymm8          \n"
      "vpunpckhdq  %%ymm4,%%ymm0,%%ymm9          \n"
      "vpunpckldq  %%ymm5,%%ymm1,%%ymm10         \n"
      "vpunpckhdq  %%ymm5,%%ymm1,%%ymm11         \n"
      "vpunpckldq  %%ymm6,%%ymm2,%%ymm12         \n"
      "vpunpckhdq  %%ymm6,%%ymm2,%%ymm13         \n"
      "vpunpckldq  %%ymm7,%%ymm3,%%ymm14         \n"
      "vpunpckhdq  %%ymm7,%%ymm3,%%ymm15         \n"

      "vpermq      $0xd8,%%ymm8,%%ymm8           \n"
      "vpermq      $0xd8,%%ymm9,%%ymm9           \n"
      "vpermq      $0xd8,%%ymm10,%%ymm10         \n"
      "vpermq      $0xd8,%%ymm11,%%ymm11         \n"
      "vpermq      $0xd8,%%ymm12,%%ymm12         \n"
      "vpermq      $0xd8,%%ymm13,%%ymm13         \n"
      "vpermq      $0xd8,%%ymm14,%%ymm14         \n"
      "vpermq      $0xd8,%%ymm15,%%ymm15         \n"

      "vmovdqu     %%xmm8,(%[dst_a])             \n"
      "vextracti128 $1,%%ymm8,(%[dst_b])         \n"
      "vmovdqu     %%xmm9,(%[dst_a],%[dst_stride_a]) \n"
      "vextracti128 $1,%%ymm9,(%[dst_b],%[dst_stride_b]) \n"
      "lea         (%[dst_a],%[dst_stride_a],2),%[dst_a] \n"
      "lea         (%[dst_b],%[dst_stride_b],2),%[dst_b] \n"
      "vmovdqu     %%xmm10,(%[dst_a])            \n"
      "vextracti128 $1,%%ymm10,(%[dst_b])        \n"
      "vmovdqu     %%xmm11,(%[dst_a],%[dst_stride_a]) \n"
      "vextracti128 $1,%%ymm11,(%[dst_b],%[dst_stride_b]) \n"
      "lea         (%[dst_a],%[dst_stride_a],2),%[dst_a] \n"
      "lea         (%[dst_b],%[dst_stride_b],2),%[dst_b] \n"
      "vmovdqu     %%xmm12,(%[dst_a])            \n"
      "vextracti128 $1,%%ymm12,(%[dst_b])        \n"
      "vmovdqu     %%xmm13,(%[dst_a],%[dst_stride_a]) \n"
      "vextracti128 $1,%%ymm13,(%[dst_b],%[dst_stride_b]) \n"
      "lea         (%[dst_a],%[dst_stride_a],2),%[dst_a] \n"
      "lea         (%[dst_b],%[dst_stride_b],2),%[dst_b] \n"
      "vmovdqu     %%xmm14,(%[dst_a])            \n"
      "vextracti128 $1,%%ymm14,(%[dst_b])        \n"
      "vmovdqu     %%xmm15,(%[dst_a],%[dst_stride_a]) \n"
      "vextracti128 $1,%%ymm15,(%[dst_b],%[dst_stride_b]) \n"
      "lea         (%[dst_a],%[dst_stride_a],2),%[dst_a] \n"
      "lea         (%[dst_b],%[dst_stride_b],2),%[dst_b] \n"
      "sub         $0x10,%[width]                \n"
      "jg          1b                            \n"
      "vzeroupper  \n"
      : [src] "+r"(src), [dst_a] "+r"(dst_a), [dst_b] "+r"(dst_b),
        [width] "+r"(byte_width), [temp] "=&r"(temp)
      : [src_stride] "r"((ptrdiff_t)src_stride),
        [dst_stride_a] "r"((ptrdiff_t)dst_stride_a),
        [dst_stride_b] "r"((ptrdiff_t)dst_stride_b)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14",
        "xmm15");
}
#endif  // defined(HAS_TRANSPOSEWX16_AVX2) || defined(HAS_TRANSPOSEUVWX16_AVX2)

#if defined(HAS_TRANSPOSEWX16_AVX2)
void TransposeWx16_AVX2(const uint8_t* src,
                        int src_stride,
                        uint8_t* dst,
                        int dst_stride,
                        int width) {
  TransposeWx16_Byte_AVX2(src, src_stride, dst, dst_stride * 2,
                          dst + dst_stride, dst_stride * 2, width);
}
#endif  // defined(HAS_TRANSPOSEWX16_AVX2)

#if defined(HAS_TRANSPOSEUVWX16_AVX2)
void TransposeUVWx16_AVX2(const uint8_t* src,
                          int src_stride,
                          uint8_t* dst_a,
                          int dst_stride_a,
                          uint8_t* dst_b,
                          int dst_stride_b,
                          int width) {
  TransposeWx16_Byte_AVX2(src, src_stride, dst_a, dst_stride_a, dst_b,
                          dst_stride_b, width * 2);
}
#endif  // defined(HAS_TRANSPOSEUVWX16_AVX2)
#else   // !defined(__x86_64__)
#if defined(HAS_TRANSPOSEWX16_AVX2)
void TransposeWx16_AVX2(const uint8_t* src,
                        int src_stride,
                        uint8_t* dst,
                        int dst_stride,
                        int width) {
  TransposeWx8_AVX2(src, src_stride, dst, dst_stride, width);
  TransposeWx8_AVX2(src + 8 * (ptrdiff_t)src_stride, src_stride, dst + 8,
                    dst_stride, width);
}
#endif  // defined(HAS_TRANSPOSEWX16_AVX2)

#if defined(HAS_TRANSPOSEUVWX16_AVX2)
void TransposeUVWx16_AVX2(const uint8_t* src,
                          int src_stride,
                          uint8_t* dst_a,
                          int dst_stride_a,
                          uint8_t* dst_b,
                          int dst_stride_b,
                          int width) {
  TransposeUVWx8_AVX2(src, src_stride, dst_a, dst_stride_a, dst_b, dst_stride_b,
                      width);
  TransposeUVWx8_AVX2(src + 8 * (ptrdiff_t)src_stride, src_stride, dst_a + 8,
                      dst_stride_a, dst_b + 8, dst_stride_b, width);
}
#endif  // defined(HAS_TRANSPOSEUVWX16_AVX2)
#endif  // defined(__x86_64__)

#if defined(HAS_TRANSPOSEWX16_16_AVX2)
#if defined(__x86_64__)
void TransposeWx16_16_AVX2(const uint16_t* src,
                           int src_stride,
                           uint16_t* dst,
                           int dst_stride,
                           int width) {
  const ptrdiff_t s = (ptrdiff_t)src_stride * 2;
  const ptrdiff_t d = (ptrdiff_t)dst_stride * 2;
  const uint8_t* src_b = (const uint8_t*)src;
  uint8_t* dst_b = (uint8_t*)dst;
  const uint8_t* temp;
  asm volatile(
      "1:                                          \n"
      "vmovdqu      (%[src]),%%xmm0                \n"
      "vmovdqu      (%[src],%[s]),%%xmm1           \n"
      "lea          (%[src],%[s],2),%[temp]        \n"
      "vmovdqu      (%[temp]),%%xmm2               \n"
      "vmovdqu      (%[temp],%[s]),%%xmm3          \n"
      "lea          (%[temp],%[s],2),%[temp]       \n"
      "vmovdqu      (%[temp]),%%xmm4               \n"
      "vmovdqu      (%[temp],%[s]),%%xmm5          \n"
      "lea          (%[temp],%[s],2),%[temp]       \n"
      "vmovdqu      (%[temp]),%%xmm6               \n"
      "vmovdqu      (%[temp],%[s]),%%xmm7          \n"
      "lea          (%[temp],%[s],2),%[temp]       \n"

      "vinserti128  $1,(%[temp]),%%ymm0,%%ymm0     \n"
      "vinserti128  $1,(%[temp],%[s]),%%ymm1,%%ymm1 \n"
      "lea          (%[temp],%[s],2),%[temp]       \n"
      "vinserti128  $1,(%[temp]),%%ymm2,%%ymm2     \n"
      "vinserti128  $1,(%[temp],%[s]),%%ymm3,%%ymm3 \n"
      "lea          (%[temp],%[s],2),%[temp]       \n"
      "vinserti128  $1,(%[temp]),%%ymm4,%%ymm4     \n"
      "vinserti128  $1,(%[temp],%[s]),%%ymm5,%%ymm5 \n"
      "lea          (%[temp],%[s],2),%[temp]       \n"
      "vinserti128  $1,(%[temp]),%%ymm6,%%ymm6     \n"
      "vinserti128  $1,(%[temp],%[s]),%%ymm7,%%ymm7 \n"
      "add          $0x10,%[src]                   \n"

      // Stage 1: 16-bit unpack -> ymm8..ymm15
      "vpunpcklwd   %%ymm1,%%ymm0,%%ymm8           \n"
      "vpunpckhwd   %%ymm1,%%ymm0,%%ymm9           \n"
      "vpunpcklwd   %%ymm3,%%ymm2,%%ymm10          \n"
      "vpunpckhwd   %%ymm3,%%ymm2,%%ymm11          \n"
      "vpunpcklwd   %%ymm5,%%ymm4,%%ymm12          \n"
      "vpunpckhwd   %%ymm5,%%ymm4,%%ymm13          \n"
      "vpunpcklwd   %%ymm7,%%ymm6,%%ymm14          \n"
      "vpunpckhwd   %%ymm7,%%ymm6,%%ymm15          \n"

      // Stage 2: 32-bit unpack -> ymm0..ymm7
      "vpunpckldq   %%ymm10,%%ymm8,%%ymm0          \n"
      "vpunpckhdq   %%ymm10,%%ymm8,%%ymm1          \n"
      "vpunpckldq   %%ymm11,%%ymm9,%%ymm2          \n"
      "vpunpckhdq   %%ymm11,%%ymm9,%%ymm3          \n"
      "vpunpckldq   %%ymm14,%%ymm12,%%ymm4         \n"
      "vpunpckhdq   %%ymm14,%%ymm12,%%ymm5         \n"
      "vpunpckldq   %%ymm15,%%ymm13,%%ymm6         \n"
      "vpunpckhdq   %%ymm15,%%ymm13,%%ymm7         \n"

      // Stage 3: 64-bit unpack -> ymm8..ymm15
      "vpunpcklqdq  %%ymm4,%%ymm0,%%ymm8           \n"
      "vpunpckhqdq  %%ymm4,%%ymm0,%%ymm9           \n"
      "vpunpcklqdq  %%ymm5,%%ymm1,%%ymm10          \n"
      "vpunpckhqdq  %%ymm5,%%ymm1,%%ymm11          \n"
      "vpunpcklqdq  %%ymm6,%%ymm2,%%ymm12          \n"
      "vpunpckhqdq  %%ymm6,%%ymm2,%%ymm13          \n"
      "vpunpcklqdq  %%ymm7,%%ymm3,%%ymm14          \n"
      "vpunpckhqdq  %%ymm7,%%ymm3,%%ymm15          \n"

      "vmovdqu      %%ymm8,(%[dst])                \n"
      "vmovdqu      %%ymm9,(%[dst],%[d])           \n"
      "lea          (%[dst],%[d],2),%[dst]         \n"
      "vmovdqu      %%ymm10,(%[dst])               \n"
      "vmovdqu      %%ymm11,(%[dst],%[d])          \n"
      "lea          (%[dst],%[d],2),%[dst]         \n"
      "vmovdqu      %%ymm12,(%[dst])               \n"
      "vmovdqu      %%ymm13,(%[dst],%[d])          \n"
      "lea          (%[dst],%[d],2),%[dst]         \n"
      "vmovdqu      %%ymm14,(%[dst])               \n"
      "vmovdqu      %%ymm15,(%[dst],%[d])          \n"
      "lea          (%[dst],%[d],2),%[dst]         \n"
      "sub          $0x8,%[w]                      \n"
      "jg           1b                             \n"
      "vzeroupper                                  \n"
      : [src] "+r"(src_b),  // %[src]
        [dst] "+r"(dst_b),  // %[dst]
        [w] "+r"(width),    // %[w]
        [temp] "=&r"(temp)  // %[temp]
      : [s] "r"(s),         // %[s]
        [d] "r"(d)          // %[d]
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14",
        "xmm15");
}
#endif  // defined(__x86_64__)
#endif  // defined(HAS_TRANSPOSEWX16_16_AVX2)

#if defined(HAS_TRANSPOSEWX8_16_AVX2)
void TransposeWx8_16_AVX2(const uint16_t* src,
                          int src_stride,
                          uint16_t* dst,
                          int dst_stride,
                          int width) {
  const ptrdiff_t s = (ptrdiff_t)src_stride * 2;
  const ptrdiff_t d = (ptrdiff_t)dst_stride * 2;
  const uint8_t* src_b = (const uint8_t*)src;
  uint8_t* dst_b = (uint8_t*)dst;
  const uint8_t* temp;
  asm volatile(
      "1:                                          \n"
      "vmovdqu      (%[src]),%%xmm0                \n"
      "vmovdqu      (%[src],%[s]),%%xmm1           \n"
      "lea          (%[src],%[s],2),%[temp]        \n"
      "vmovdqu      (%[temp]),%%xmm2               \n"
      "vmovdqu      (%[temp],%[s]),%%xmm3          \n"
      "lea          (%[temp],%[s],2),%[temp]       \n"
      "vinserti128  $1,(%[temp]),%%ymm0,%%ymm0     \n"
      "vinserti128  $1,(%[temp],%[s]),%%ymm1,%%ymm1 \n"
      "lea          (%[temp],%[s],2),%[temp]       \n"
      "vinserti128  $1,(%[temp]),%%ymm2,%%ymm2     \n"
      "vinserti128  $1,(%[temp],%[s]),%%ymm3,%%ymm3 \n"
      "add          $0x10,%[src]                   \n"

      "vpunpcklwd   %%ymm1,%%ymm0,%%ymm4           \n"
      "vpunpckhwd   %%ymm1,%%ymm0,%%ymm5           \n"
      "vpunpcklwd   %%ymm3,%%ymm2,%%ymm6           \n"
      "vpunpckhwd   %%ymm3,%%ymm2,%%ymm7           \n"

      "vpunpckldq   %%ymm6,%%ymm4,%%ymm0           \n"
      "vpunpckhdq   %%ymm6,%%ymm4,%%ymm1           \n"
      "vpunpckldq   %%ymm7,%%ymm5,%%ymm2           \n"
      "vpunpckhdq   %%ymm7,%%ymm5,%%ymm3           \n"

      "vpermq       $0xd8,%%ymm0,%%ymm0            \n"
      "vpermq       $0xd8,%%ymm1,%%ymm1            \n"
      "vpermq       $0xd8,%%ymm2,%%ymm2            \n"
      "vpermq       $0xd8,%%ymm3,%%ymm3            \n"

      "vmovdqu      %%xmm0,(%[dst])                \n"
      "vextracti128 $1,%%ymm0,(%[dst],%[d])        \n"
      "lea          (%[dst],%[d],2),%[dst]         \n"
      "vmovdqu      %%xmm1,(%[dst])                \n"
      "vextracti128 $1,%%ymm1,(%[dst],%[d])        \n"
      "lea          (%[dst],%[d],2),%[dst]         \n"
      "vmovdqu      %%xmm2,(%[dst])                \n"
      "vextracti128 $1,%%ymm2,(%[dst],%[d])        \n"
      "lea          (%[dst],%[d],2),%[dst]         \n"
      "vmovdqu      %%xmm3,(%[dst])                \n"
      "vextracti128 $1,%%ymm3,(%[dst],%[d])        \n"
      "lea          (%[dst],%[d],2),%[dst]         \n"
      "subl         $0x8,%[w]                      \n"
      "jg           1b                             \n"
      "vzeroupper                                  \n"
      : [src] "+r"(src_b), [dst] "+r"(dst_b),
#if defined(__i386__)
        [w] "+m"(width),
#else
        [w] "+rm"(width),
#endif
        [temp] "=&r"(temp)
      : [s] "r"(s), [d] "r"(d)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7");
}
#endif  // defined(HAS_TRANSPOSEWX8_16_AVX2)

#if defined(HAS_TRANSPOSEWX16_16_AVX2) && !defined(__x86_64__)
void TransposeWx16_16_AVX2(const uint16_t* src,
                           int src_stride,
                           uint16_t* dst,
                           int dst_stride,
                           int width) {
  TransposeWx8_16_AVX2(src, src_stride, dst, dst_stride, width);
  TransposeWx8_16_AVX2(src + 8 * (ptrdiff_t)src_stride, src_stride, dst + 8,
                       dst_stride, width);
}
#endif  // defined(HAS_TRANSPOSEWX16_16_AVX2) && !defined(__x86_64__)

#if defined(HAS_TRANSPOSEWX32_16_AVX512BW)
// Transpose 32 rows of 16 bit plane (arbitrary width) using 8x32 tiles in
// zmm0..zmm15 with k1-masked right tail.
LIBYUV_TARGET_AVX512BW
void TransposeWx32_16_AVX512BW(const uint16_t* src,
                               int src_stride,
                               uint16_t* dst,
                               int dst_stride,
                               int width) {
  const ptrdiff_t s = (ptrdiff_t)src_stride * 2;
  const ptrdiff_t d = (ptrdiff_t)dst_stride * 2;
  const uint8_t* src_b = (const uint8_t*)src;
  uint8_t* dst_b = (uint8_t*)dst;
  const int n = width & ~7;
  if (n > 0) {
    int cnt = n;
    const uint8_t* temp;
    asm volatile(
        "1:                                          \n"
        "vmovdqu      (%[src]),%%xmm0                \n"
        "vmovdqu      (%[src],%[s]),%%xmm1           \n"
        "lea          (%[src],%[s],2),%[temp]        \n"
        "vmovdqu      (%[temp]),%%xmm2               \n"
        "vmovdqu      (%[temp],%[s]),%%xmm3          \n"
        "lea          (%[temp],%[s],2),%[temp]       \n"
        "vmovdqu      (%[temp]),%%xmm4               \n"
        "vmovdqu      (%[temp],%[s]),%%xmm5          \n"
        "lea          (%[temp],%[s],2),%[temp]       \n"
        "vmovdqu      (%[temp]),%%xmm6               \n"
        "vmovdqu      (%[temp],%[s]),%%xmm7          \n"
        "lea          (%[temp],%[s],2),%[temp]       \n"

        "vinserti32x4 $1,(%[temp]),%%zmm0,%%zmm0     \n"
        "vinserti32x4 $1,(%[temp],%[s]),%%zmm1,%%zmm1 \n"
        "lea          (%[temp],%[s],2),%[temp]       \n"
        "vinserti32x4 $1,(%[temp]),%%zmm2,%%zmm2     \n"
        "vinserti32x4 $1,(%[temp],%[s]),%%zmm3,%%zmm3 \n"
        "lea          (%[temp],%[s],2),%[temp]       \n"
        "vinserti32x4 $1,(%[temp]),%%zmm4,%%zmm4     \n"
        "vinserti32x4 $1,(%[temp],%[s]),%%zmm5,%%zmm5 \n"
        "lea          (%[temp],%[s],2),%[temp]       \n"
        "vinserti32x4 $1,(%[temp]),%%zmm6,%%zmm6     \n"
        "vinserti32x4 $1,(%[temp],%[s]),%%zmm7,%%zmm7 \n"
        "lea          (%[temp],%[s],2),%[temp]       \n"

        "vinserti32x4 $2,(%[temp]),%%zmm0,%%zmm0     \n"
        "vinserti32x4 $2,(%[temp],%[s]),%%zmm1,%%zmm1 \n"
        "lea          (%[temp],%[s],2),%[temp]       \n"
        "vinserti32x4 $2,(%[temp]),%%zmm2,%%zmm2     \n"
        "vinserti32x4 $2,(%[temp],%[s]),%%zmm3,%%zmm3 \n"
        "lea          (%[temp],%[s],2),%[temp]       \n"
        "vinserti32x4 $2,(%[temp]),%%zmm4,%%zmm4     \n"
        "vinserti32x4 $2,(%[temp],%[s]),%%zmm5,%%zmm5 \n"
        "lea          (%[temp],%[s],2),%[temp]       \n"
        "vinserti32x4 $2,(%[temp]),%%zmm6,%%zmm6     \n"
        "vinserti32x4 $2,(%[temp],%[s]),%%zmm7,%%zmm7 \n"
        "lea          (%[temp],%[s],2),%[temp]       \n"

        "vinserti32x4 $3,(%[temp]),%%zmm0,%%zmm0     \n"
        "vinserti32x4 $3,(%[temp],%[s]),%%zmm1,%%zmm1 \n"
        "lea          (%[temp],%[s],2),%[temp]       \n"
        "vinserti32x4 $3,(%[temp]),%%zmm2,%%zmm2     \n"
        "vinserti32x4 $3,(%[temp],%[s]),%%zmm3,%%zmm3 \n"
        "lea          (%[temp],%[s],2),%[temp]       \n"
        "vinserti32x4 $3,(%[temp]),%%zmm4,%%zmm4     \n"
        "vinserti32x4 $3,(%[temp],%[s]),%%zmm5,%%zmm5 \n"
        "lea          (%[temp],%[s],2),%[temp]       \n"
        "vinserti32x4 $3,(%[temp]),%%zmm6,%%zmm6     \n"
        "vinserti32x4 $3,(%[temp],%[s]),%%zmm7,%%zmm7 \n"
        "add          $0x10,%[src]                   \n"

        // Stage 1: 16-bit unpack -> zmm8..zmm15
        "vpunpcklwd   %%zmm1,%%zmm0,%%zmm8           \n"
        "vpunpckhwd   %%zmm1,%%zmm0,%%zmm9           \n"
        "vpunpcklwd   %%zmm3,%%zmm2,%%zmm10          \n"
        "vpunpckhwd   %%zmm3,%%zmm2,%%zmm11          \n"
        "vpunpcklwd   %%zmm5,%%zmm4,%%zmm12          \n"
        "vpunpckhwd   %%zmm5,%%zmm4,%%zmm13          \n"
        "vpunpcklwd   %%zmm7,%%zmm6,%%zmm14          \n"
        "vpunpckhwd   %%zmm7,%%zmm6,%%zmm15          \n"

        // Stage 2: 32-bit unpack -> zmm0..zmm7
        "vpunpckldq   %%zmm10,%%zmm8,%%zmm0          \n"
        "vpunpckhdq   %%zmm10,%%zmm8,%%zmm1          \n"
        "vpunpckldq   %%zmm11,%%zmm9,%%zmm2          \n"
        "vpunpckhdq   %%zmm11,%%zmm9,%%zmm3          \n"
        "vpunpckldq   %%zmm14,%%zmm12,%%zmm4         \n"
        "vpunpckhdq   %%zmm14,%%zmm12,%%zmm5         \n"
        "vpunpckldq   %%zmm15,%%zmm13,%%zmm6         \n"
        "vpunpckhdq   %%zmm15,%%zmm13,%%zmm7         \n"

        // Stage 3: 64-bit unpack -> zmm8..zmm15
        "vpunpcklqdq  %%zmm4,%%zmm0,%%zmm8           \n"
        "vpunpckhqdq  %%zmm4,%%zmm0,%%zmm9           \n"
        "vpunpcklqdq  %%zmm5,%%zmm1,%%zmm10          \n"
        "vpunpckhqdq  %%zmm5,%%zmm1,%%zmm11          \n"
        "vpunpcklqdq  %%zmm6,%%zmm2,%%zmm12          \n"
        "vpunpckhqdq  %%zmm6,%%zmm2,%%zmm13          \n"
        "vpunpcklqdq  %%zmm7,%%zmm3,%%zmm14          \n"
        "vpunpckhqdq  %%zmm7,%%zmm3,%%zmm15          \n"

        "vmovdqu16    %%zmm8,(%[dst])                \n"
        "vmovdqu16    %%zmm9,(%[dst],%[d])           \n"
        "lea          (%[dst],%[d],2),%[dst]         \n"
        "vmovdqu16    %%zmm10,(%[dst])               \n"
        "vmovdqu16    %%zmm11,(%[dst],%[d])          \n"
        "lea          (%[dst],%[d],2),%[dst]         \n"
        "vmovdqu16    %%zmm12,(%[dst])               \n"
        "vmovdqu16    %%zmm13,(%[dst],%[d])          \n"
        "lea          (%[dst],%[d],2),%[dst]         \n"
        "vmovdqu16    %%zmm14,(%[dst])               \n"
        "vmovdqu16    %%zmm15,(%[dst],%[d])          \n"
        "lea          (%[dst],%[d],2),%[dst]         \n"
        "sub          $0x8,%[cnt]                    \n"
        "jg           1b                             \n"
        "vzeroupper                                  \n"
        : [src] "+r"(src_b),  // %[src]
          [dst] "+r"(dst_b),  // %[dst]
          [cnt] "+r"(cnt),    // %[cnt]
          [temp] "=&r"(temp)  // %[temp]
        : [s] "r"(s),         // %[s]
          [d] "r"(d)          // %[d]
        : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5",
          "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13",
          "xmm14", "xmm15");
    width -= n;
  }
  if (width > 0) {
    const uint32_t col_mask = (1u << width) - 1;
    const uint8_t* temp;
    asm volatile(
        "kmovw        %[col_mask],%%k1                   \n"
        "vmovdqu16    (%[src]),%%xmm0%{%%k1%}%{z%}       \n"
        "vmovdqu16    (%[src],%[s]),%%xmm1%{%%k1%}%{z%}  \n"
        "lea          (%[src],%[s],2),%[temp]            \n"
        "vmovdqu16    (%[temp]),%%xmm2%{%%k1%}%{z%}      \n"
        "vmovdqu16    (%[temp],%[s]),%%xmm3%{%%k1%}%{z%} \n"
        "lea          (%[temp],%[s],2),%[temp]           \n"
        "vmovdqu16    (%[temp]),%%xmm4%{%%k1%}%{z%}      \n"
        "vmovdqu16    (%[temp],%[s]),%%xmm5%{%%k1%}%{z%} \n"
        "lea          (%[temp],%[s],2),%[temp]           \n"
        "vmovdqu16    (%[temp]),%%xmm6%{%%k1%}%{z%}      \n"
        "vmovdqu16    (%[temp],%[s]),%%xmm7%{%%k1%}%{z%} \n"
        "lea          (%[temp],%[s],2),%[temp]           \n"

        "vmovdqu16    (%[temp]),%%xmm16%{%%k1%}%{z%}     \n"
        "vinserti32x4 $1,%%xmm16,%%zmm0,%%zmm0           \n"
        "vmovdqu16    (%[temp],%[s]),%%xmm16%{%%k1%}%{z%} \n"
        "vinserti32x4 $1,%%xmm16,%%zmm1,%%zmm1           \n"
        "lea          (%[temp],%[s],2),%[temp]           \n"
        "vmovdqu16    (%[temp]),%%xmm16%{%%k1%}%{z%}     \n"
        "vinserti32x4 $1,%%xmm16,%%zmm2,%%zmm2           \n"
        "vmovdqu16    (%[temp],%[s]),%%xmm16%{%%k1%}%{z%} \n"
        "vinserti32x4 $1,%%xmm16,%%zmm3,%%zmm3           \n"
        "lea          (%[temp],%[s],2),%[temp]           \n"
        "vmovdqu16    (%[temp]),%%xmm16%{%%k1%}%{z%}     \n"
        "vinserti32x4 $1,%%xmm16,%%zmm4,%%zmm4           \n"
        "vmovdqu16    (%[temp],%[s]),%%xmm16%{%%k1%}%{z%} \n"
        "vinserti32x4 $1,%%xmm16,%%zmm5,%%zmm5           \n"
        "lea          (%[temp],%[s],2),%[temp]           \n"
        "vmovdqu16    (%[temp]),%%xmm16%{%%k1%}%{z%}     \n"
        "vinserti32x4 $1,%%xmm16,%%zmm6,%%zmm6           \n"
        "vmovdqu16    (%[temp],%[s]),%%xmm16%{%%k1%}%{z%} \n"
        "vinserti32x4 $1,%%xmm16,%%zmm7,%%zmm7           \n"
        "lea          (%[temp],%[s],2),%[temp]           \n"

        "vmovdqu16    (%[temp]),%%xmm16%{%%k1%}%{z%}     \n"
        "vinserti32x4 $2,%%xmm16,%%zmm0,%%zmm0           \n"
        "vmovdqu16    (%[temp],%[s]),%%xmm16%{%%k1%}%{z%} \n"
        "vinserti32x4 $2,%%xmm16,%%zmm1,%%zmm1           \n"
        "lea          (%[temp],%[s],2),%[temp]           \n"
        "vmovdqu16    (%[temp]),%%xmm16%{%%k1%}%{z%}     \n"
        "vinserti32x4 $2,%%xmm16,%%zmm2,%%zmm2           \n"
        "vmovdqu16    (%[temp],%[s]),%%xmm16%{%%k1%}%{z%} \n"
        "vinserti32x4 $2,%%xmm16,%%zmm3,%%zmm3           \n"
        "lea          (%[temp],%[s],2),%[temp]           \n"
        "vmovdqu16    (%[temp]),%%xmm16%{%%k1%}%{z%}     \n"
        "vinserti32x4 $2,%%xmm16,%%zmm4,%%zmm4           \n"
        "vmovdqu16    (%[temp],%[s]),%%xmm16%{%%k1%}%{z%} \n"
        "vinserti32x4 $2,%%xmm16,%%zmm5,%%zmm5           \n"
        "lea          (%[temp],%[s],2),%[temp]           \n"
        "vmovdqu16    (%[temp]),%%xmm16%{%%k1%}%{z%}     \n"
        "vinserti32x4 $2,%%xmm16,%%zmm6,%%zmm6           \n"
        "vmovdqu16    (%[temp],%[s]),%%xmm16%{%%k1%}%{z%} \n"
        "vinserti32x4 $2,%%xmm16,%%zmm7,%%zmm7           \n"
        "lea          (%[temp],%[s],2),%[temp]           \n"

        "vmovdqu16    (%[temp]),%%xmm16%{%%k1%}%{z%}     \n"
        "vinserti32x4 $3,%%xmm16,%%zmm0,%%zmm0           \n"
        "vmovdqu16    (%[temp],%[s]),%%xmm16%{%%k1%}%{z%} \n"
        "vinserti32x4 $3,%%xmm16,%%zmm1,%%zmm1           \n"
        "lea          (%[temp],%[s],2),%[temp]           \n"
        "vmovdqu16    (%[temp]),%%xmm16%{%%k1%}%{z%}     \n"
        "vinserti32x4 $3,%%xmm16,%%zmm2,%%zmm2           \n"
        "vmovdqu16    (%[temp],%[s]),%%xmm16%{%%k1%}%{z%} \n"
        "vinserti32x4 $3,%%xmm16,%%zmm3,%%zmm3           \n"
        "lea          (%[temp],%[s],2),%[temp]           \n"
        "vmovdqu16    (%[temp]),%%xmm16%{%%k1%}%{z%}     \n"
        "vinserti32x4 $3,%%xmm16,%%zmm4,%%zmm4           \n"
        "vmovdqu16    (%[temp],%[s]),%%xmm16%{%%k1%}%{z%} \n"
        "vinserti32x4 $3,%%xmm16,%%zmm5,%%zmm5           \n"
        "lea          (%[temp],%[s],2),%[temp]           \n"
        "vmovdqu16    (%[temp]),%%xmm16%{%%k1%}%{z%}     \n"
        "vinserti32x4 $3,%%xmm16,%%zmm6,%%zmm6           \n"
        "vmovdqu16    (%[temp],%[s]),%%xmm16%{%%k1%}%{z%} \n"
        "vinserti32x4 $3,%%xmm16,%%zmm7,%%zmm7           \n"

        // Stage 1: 16-bit unpack -> zmm8..zmm15
        "vpunpcklwd   %%zmm1,%%zmm0,%%zmm8               \n"
        "vpunpckhwd   %%zmm1,%%zmm0,%%zmm9               \n"
        "vpunpcklwd   %%zmm3,%%zmm2,%%zmm10              \n"
        "vpunpckhwd   %%zmm3,%%zmm2,%%zmm11              \n"
        "vpunpcklwd   %%zmm5,%%zmm4,%%zmm12              \n"
        "vpunpckhwd   %%zmm5,%%zmm4,%%zmm13              \n"
        "vpunpcklwd   %%zmm7,%%zmm6,%%zmm14              \n"
        "vpunpckhwd   %%zmm7,%%zmm6,%%zmm15              \n"

        // Stage 2: 32-bit unpack -> zmm0..zmm7
        "vpunpckldq   %%zmm10,%%zmm8,%%zmm0              \n"
        "vpunpckhdq   %%zmm10,%%zmm8,%%zmm1              \n"
        "vpunpckldq   %%zmm11,%%zmm9,%%zmm2              \n"
        "vpunpckhdq   %%zmm11,%%zmm9,%%zmm3              \n"
        "vpunpckldq   %%zmm14,%%zmm12,%%zmm4             \n"
        "vpunpckhdq   %%zmm14,%%zmm12,%%zmm5             \n"
        "vpunpckldq   %%zmm15,%%zmm13,%%zmm6             \n"
        "vpunpckhdq   %%zmm15,%%zmm13,%%zmm7             \n"

        // Stage 3: 64-bit unpack -> zmm8..zmm15
        "vpunpcklqdq  %%zmm4,%%zmm0,%%zmm8               \n"
        "vpunpckhqdq  %%zmm4,%%zmm0,%%zmm9               \n"
        "vpunpcklqdq  %%zmm5,%%zmm1,%%zmm10              \n"
        "vpunpckhqdq  %%zmm5,%%zmm1,%%zmm11              \n"
        "vpunpcklqdq  %%zmm6,%%zmm2,%%zmm12              \n"
        "vpunpckhqdq  %%zmm6,%%zmm2,%%zmm13              \n"
        "vpunpcklqdq  %%zmm7,%%zmm3,%%zmm14              \n"
        "vpunpckhqdq  %%zmm7,%%zmm3,%%zmm15              \n"

        "vmovdqu16    %%zmm8,(%[dst])                    \n"
        "cmp          $1,%[width]                        \n"
        "jle          2f                                 \n"
        "vmovdqu16    %%zmm9,(%[dst],%[d])               \n"
        "cmp          $2,%[width]                        \n"
        "jle          2f                                 \n"
        "lea          (%[dst],%[d],2),%[dst]             \n"
        "vmovdqu16    %%zmm10,(%[dst])                   \n"
        "cmp          $3,%[width]                        \n"
        "jle          2f                                 \n"
        "vmovdqu16    %%zmm11,(%[dst],%[d])              \n"
        "cmp          $4,%[width]                        \n"
        "jle          2f                                 \n"
        "lea          (%[dst],%[d],2),%[dst]             \n"
        "vmovdqu16    %%zmm12,(%[dst])                   \n"
        "cmp          $5,%[width]                        \n"
        "jle          2f                                 \n"
        "vmovdqu16    %%zmm13,(%[dst],%[d])              \n"
        "cmp          $6,%[width]                        \n"
        "jle          2f                                 \n"
        "lea          (%[dst],%[d],2),%[dst]             \n"
        "vmovdqu16    %%zmm14,(%[dst])                   \n"
        "2:                                              \n"
        "vzeroupper                                      \n"
        : [dst] "+r"(dst_b),         // %[dst]
          [temp] "=&r"(temp)         // %[temp]
        : [src] "r"(src_b),          // %[src]
          [s] "r"(s),                // %[s]
          [d] "r"(d),                // %[d]
          [col_mask] "r"(col_mask),  // %[col_mask]
          [width] "r"(width)         // %[width]
        : "memory", "cc", "k1", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5",
          "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13",
          "xmm14", "xmm15", "xmm16");
  }
}
#endif  // defined(HAS_TRANSPOSEWX32_16_AVX512BW)

#if defined(HAS_TRANSPOSEWXH_16_ACEV1)
LIBYUV_TARGET_ACEV1
void TransposeWxH_16_ACEV1(const uint16_t* src,
                           int src_stride,
                           uint16_t* dst,
                           int dst_stride,
                           int width,
                           int height) {
  if (width <= 0 || height <= 0) {
    return;
  }
  const uint16_t* src2;
  const uint16_t* src3;
  uint16_t* dst2;
  int w;
  int cnt;
  asm volatile(
      "ldtilecfg %[tilecfg]                             \n"

      // Process up to 16 16-bit rows per iteration of the outer loop.
      "1:                                               \n"
      "movl      $16, %k[cnt]                           \n"
      "cmpl      $16, %k[height]                        \n"
      "cmovlel   %k[height], %k[cnt]                    \n"
      "movl      $-1, %%eax                             \n"
      "bzhil     %k[cnt], %%eax, %%eax                  \n"
      "kmovw     %%eax, %%k2                            \n"
      "movq      %[src], %[src2]                        \n"
      "movq      %[dst], %[dst2]                        \n"
      "movl      %[width], %k[w]                        \n"

      // Process up to 16 16-bit columns per iteration of the inner loop.
      "2:                                               \n"
      "movl      $16, %%eax                             \n"
      "cmpl      $16, %k[w]                             \n"
      "cmovlel   %k[w], %%eax                           \n"
      "movl      $-1, %k[cnt]                           \n"
      "bzhil     %%eax, %k[cnt], %k[cnt]                \n"
      "kmovw     %k[cnt], %%k1                          \n"
      "movq      %[src2], %[src3]                       \n"

      // Load H <= 16 rows into TMM0 columns.
      "movl      $16, %k[cnt]                           \n"
      "cmpl      $16, %k[height]                        \n"
      "cmovlel   %k[height], %k[cnt]                    \n"
      "xorl      %%eax, %%eax                           \n"
      "3:                                               \n"
      "vpmovzxwd (%[src3]), %%zmm0%{%%k1%}%{z%}         \n"
      // tilemovcol %eax, %zmm0, %tmm0
      ".byte     0x62, 0xf2, 0xfd, 0x48, 0x4b, 0xc0     \n"
      "addq      %[src_stride], %[src3]                 \n"
      "incl      %%eax                                  \n"
      "cmpl      %k[cnt], %%eax                         \n"
      "jne       3b                                     \n"

      // Store W <= 16 rows from TMM0 rows.
      "movl      $16, %k[cnt]                           \n"
      "cmpl      $16, %k[w]                             \n"
      "cmovlel   %k[w], %k[cnt]                         \n"
      "xorl      %%eax, %%eax                           \n"
      "4:                                               \n"
      // tilemovrow %eax, %tmm0, %zmm0
      ".byte     0x62, 0xf2, 0x7d, 0x48, 0x4a, 0xc0     \n"
      "vpmovdw   %%zmm0, (%[dst2])%{%%k2%}              \n"
      "addq      %[dst_stride], %[dst2]                 \n"
      "incl      %%eax                                  \n"
      "cmpl      %k[cnt], %%eax                         \n"
      "jne       4b                                     \n"

      "addq      $32, %[src2]                           \n"
      "subl      $16, %k[w]                             \n"
      "jg        2b                                     \n"

      "movq      %[src_stride], %%rax                   \n"
      "salq      $4, %%rax                              \n"
      "addq      %%rax, %[src]                          \n"
      "addq      $32, %[dst]                            \n"
      "subl      $16, %k[height]                        \n"
      "jg        1b                                     \n"

      "tilerelease                                      \n"
      "vzeroupper                                       \n"
      : [src] "+r"(src),                              // %[src]
        [dst] "+r"(dst),                              // %[dst]
        [height] "+r"(height),                        // %[height]
        [src2] "=&r"(src2),                           // %[src2]
        [src3] "=&r"(src3),                           // %[src3]
        [dst2] "=&r"(dst2),                           // %[dst2]
        [w] "=&r"(w),                                 // %[w]
        [cnt] "=&r"(cnt)                              // %[cnt]
      : [src_stride] "r"((ptrdiff_t)src_stride * 2),  // %[src_stride]
        [dst_stride] "r"((ptrdiff_t)dst_stride * 2),  // %[dst_stride]
        [width] "rm"(width),                          // %[width]
        [tilecfg] "m"(kTileCfgPalette2)               // %[tilecfg]
      : "memory", "cc", "rax", "k1", "k2", "xmm0"
#if defined(__clang__)
        ,
        "tmm0"
#endif
  );
}
#endif  // defined(HAS_TRANSPOSEWXH_16_ACEV1)

#if defined(HAS_TRANSPOSEWX4_32_AVX2)
// Transpose 32 bit values (ARGB). Read a column of 4 pixels across 8 rows per
// AVX2 iteration (with a 4-row VEX 128-bit tail) and write 4 destination rows.
void TransposeWx4_32_AVX2(const uint8_t* src,
                          int src_stride,
                          uint8_t* dst,
                          int dst_stride,
                          int width) {
  const ptrdiff_t s = src_stride;
  const ptrdiff_t d = dst_stride;
  uintptr_t temp;
  asm volatile(
      "subl         $0x8,%[width]                  \n"
      "jl           2f                             \n"

      // Main loop: 8 source rows of 4 pixels -> 4 dst rows of 8 pixels (32 B).
      "1:                                          \n"
      "vmovdqu      (%[src]),%%xmm0                \n"
      "vmovdqu      (%[src],%[s]),%%xmm1           \n"
      "lea          (%[src],%[s],2),%[temp]        \n"
      "vmovdqu      (%[temp]),%%xmm2               \n"
      "vmovdqu      (%[temp],%[s]),%%xmm3          \n"
      "lea          (%[temp],%[s],2),%[temp]       \n"
      "vinserti128  $1,(%[temp]),%%ymm0,%%ymm0     \n"
      "vinserti128  $1,(%[temp],%[s]),%%ymm1,%%ymm1 \n"
      "lea          (%[temp],%[s],2),%[temp]       \n"
      "vinserti128  $1,(%[temp]),%%ymm2,%%ymm2     \n"
      "vinserti128  $1,(%[temp],%[s]),%%ymm3,%%ymm3 \n"
      "lea          (%[temp],%[s],2),%[src]        \n"

      "vpunpckldq   %%ymm1,%%ymm0,%%ymm4           \n"
      "vpunpckldq   %%ymm3,%%ymm2,%%ymm5           \n"
      "vpunpckhdq   %%ymm1,%%ymm0,%%ymm6           \n"
      "vpunpckhdq   %%ymm3,%%ymm2,%%ymm7           \n"

      "vpunpcklqdq  %%ymm5,%%ymm4,%%ymm0           \n"
      "vpunpckhqdq  %%ymm5,%%ymm4,%%ymm1           \n"
      "vpunpcklqdq  %%ymm7,%%ymm6,%%ymm2           \n"
      "vpunpckhqdq  %%ymm7,%%ymm6,%%ymm3           \n"

      "vmovdqu      %%ymm0,(%[dst])                \n"
      "vmovdqu      %%ymm1,(%[dst],%[d])           \n"
      "lea          (%[dst],%[d],2),%[temp]        \n"
      "vmovdqu      %%ymm2,(%[temp])               \n"
      "vmovdqu      %%ymm3,(%[temp],%[d])          \n"
      "add          $0x20,%[dst]                   \n"
      "subl         $0x8,%[width]                  \n"
      "jge          1b                             \n"

      // Tail: 4 source rows of 4 pixels -> 4 dst rows of 4 pixels (16 B).
      "2:                                          \n"
      "addl         $0x8,%[width]                  \n"
      "je           99f                            \n"
      "vmovdqu      (%[src]),%%xmm0                \n"
      "vmovdqu      (%[src],%[s]),%%xmm1           \n"
      "lea          (%[src],%[s],2),%[temp]        \n"
      "vmovdqu      (%[temp]),%%xmm2               \n"
      "vmovdqu      (%[temp],%[s]),%%xmm3          \n"

      "vpunpckldq   %%xmm1,%%xmm0,%%xmm4           \n"
      "vpunpckldq   %%xmm3,%%xmm2,%%xmm5           \n"
      "vpunpckhdq   %%xmm1,%%xmm0,%%xmm6           \n"
      "vpunpckhdq   %%xmm3,%%xmm2,%%xmm7           \n"

      "vpunpcklqdq  %%xmm5,%%xmm4,%%xmm0           \n"
      "vpunpckhqdq  %%xmm5,%%xmm4,%%xmm1           \n"
      "vpunpcklqdq  %%xmm7,%%xmm6,%%xmm2           \n"
      "vpunpckhqdq  %%xmm7,%%xmm6,%%xmm3           \n"

      "vmovdqu      %%xmm0,(%[dst])                \n"
      "vmovdqu      %%xmm1,(%[dst],%[d])           \n"
      "lea          (%[dst],%[d],2),%[temp]        \n"
      "vmovdqu      %%xmm2,(%[temp])               \n"
      "vmovdqu      %%xmm3,(%[temp],%[d])          \n"

      "99:                                         \n"
      "vzeroupper                                  \n"
      : [src] "+r"(src),       // %[src]
        [dst] "+r"(dst),       // %[dst]
        [width] "+rm"(width),  // %[width]
        [temp] "=&r"(temp)     // %[temp]
      : [s] "r"(s),            // %[s]
        [d] "r"(d)             // %[d]
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7");
}
#endif  // defined(HAS_TRANSPOSEWX4_32_AVX2)

#if defined(HAS_TRANSPOSEWX8_32_AVX2)
// Transpose 8 rows of 32 bit plane (width multiple of 4) using 4x8 YMM vertical
// tiles in ymm0..ymm7.
void TransposeWx8_32_AVX2(const uint8_t* src,
                          int src_stride,
                          uint8_t* dst,
                          int dst_stride,
                          int width) {
  const ptrdiff_t s = src_stride;
  const ptrdiff_t d = dst_stride;
  const uint8_t* temp;
  asm volatile(
      "1:                                          \n"
      "vmovdqu      (%[src]),%%xmm0                \n"
      "vmovdqu      (%[src],%[s]),%%xmm1           \n"
      "lea          (%[src],%[s],2),%[temp]        \n"
      "vmovdqu      (%[temp]),%%xmm2               \n"
      "vmovdqu      (%[temp],%[s]),%%xmm3          \n"
      "lea          (%[temp],%[s],2),%[temp]       \n"

      "vinserti128  $1,(%[temp]),%%ymm0,%%ymm0     \n"
      "vinserti128  $1,(%[temp],%[s]),%%ymm1,%%ymm1 \n"
      "lea          (%[temp],%[s],2),%[temp]       \n"
      "vinserti128  $1,(%[temp]),%%ymm2,%%ymm2     \n"
      "vinserti128  $1,(%[temp],%[s]),%%ymm3,%%ymm3 \n"
      "add          $0x10,%[src]                   \n"

      // Stage 1: 32-bit unpack across both 128-bit lanes
      "vpunpckldq   %%ymm1,%%ymm0,%%ymm4           \n"
      "vpunpckldq   %%ymm3,%%ymm2,%%ymm5           \n"
      "vpunpckhdq   %%ymm1,%%ymm0,%%ymm6           \n"
      "vpunpckhdq   %%ymm3,%%ymm2,%%ymm7           \n"

      // Stage 2: 64-bit unpack across both 128-bit lanes
      "vpunpcklqdq  %%ymm5,%%ymm4,%%ymm0           \n"
      "vpunpckhqdq  %%ymm5,%%ymm4,%%ymm1           \n"
      "vpunpcklqdq  %%ymm7,%%ymm6,%%ymm2           \n"
      "vpunpckhqdq  %%ymm7,%%ymm6,%%ymm3           \n"

      // Store 4 full 256-bit (32 B) rows = 8 32-bit pixels each
      "vmovdqu      %%ymm0,(%[dst])                \n"
      "vmovdqu      %%ymm1,(%[dst],%[d])           \n"
      "lea          (%[dst],%[d],2),%[dst]         \n"
      "vmovdqu      %%ymm2,(%[dst])                \n"
      "vmovdqu      %%ymm3,(%[dst],%[d])           \n"
      "lea          (%[dst],%[d],2),%[dst]         \n"
      "subl         $0x4,%[width]                  \n"
      "jg           1b                             \n"
      "vzeroupper                                  \n"
      : [src] "+r"(src),       // %[src]
        [dst] "+r"(dst),       // %[dst]
        [width] "+rm"(width),  // %[width]
        [temp] "=&r"(temp)     // %[temp]
      : [s] "r"(s),            // %[s]
        [d] "r"(d)             // %[d]
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7");
}
#endif  // defined(HAS_TRANSPOSEWX8_32_AVX2)

#if defined(HAS_TRANSPOSEWXH_32_AVX2)
// Transpose rem_w (1..3) columns x 8 rows of 32-bit pixels using AVX2.
static void TransposeRemWx8_32_AVX2(const uint8_t* src,
                                    ptrdiff_t s,
                                    uint8_t* dst,
                                    ptrdiff_t d,
                                    int rem_w) {
  const uint8_t* temp;
  asm volatile(
      "cmpl         $2,%[rem_w]                    \n"
      "jl           1f                             \n"
      "je           2f                             \n"

      // rem_w == 3: load 12 bytes per row from 8 rows.
      "vmovq        (%[src]),%%xmm0                \n"
      "vpinsrd      $2,8(%[src]),%%xmm0,%%xmm0     \n"
      "vmovq        (%[src],%[s]),%%xmm1           \n"
      "vpinsrd      $2,8(%[src],%[s]),%%xmm1,%%xmm1 \n"
      "lea          (%[src],%[s],2),%[temp]        \n"
      "vmovq        (%[temp]),%%xmm2               \n"
      "vpinsrd      $2,8(%[temp]),%%xmm2,%%xmm2    \n"
      "vmovq        (%[temp],%[s]),%%xmm3          \n"
      "vpinsrd      $2,8(%[temp],%[s]),%%xmm3,%%xmm3 \n"
      "lea          (%[temp],%[s],2),%[temp]       \n"
      "vmovq        (%[temp]),%%xmm4               \n"
      "vpinsrd      $2,8(%[temp]),%%xmm4,%%xmm4    \n"
      "vinserti128  $1,%%xmm4,%%ymm0,%%ymm0        \n"
      "vmovq        (%[temp],%[s]),%%xmm5          \n"
      "vpinsrd      $2,8(%[temp],%[s]),%%xmm5,%%xmm5 \n"
      "vinserti128  $1,%%xmm5,%%ymm1,%%ymm1        \n"
      "lea          (%[temp],%[s],2),%[temp]       \n"
      "vmovq        (%[temp]),%%xmm4               \n"
      "vpinsrd      $2,8(%[temp]),%%xmm4,%%xmm4    \n"
      "vinserti128  $1,%%xmm4,%%ymm2,%%ymm2        \n"
      "vmovq        (%[temp],%[s]),%%xmm5          \n"
      "vpinsrd      $2,8(%[temp],%[s]),%%xmm5,%%xmm5 \n"
      "vinserti128  $1,%%xmm5,%%ymm3,%%ymm3        \n"
      "jmp          3f                             \n"

      // rem_w == 2: load 8 bytes per row from 8 rows.
      "2:                                          \n"
      "vmovq        (%[src]),%%xmm0                \n"
      "vmovq        (%[src],%[s]),%%xmm1           \n"
      "lea          (%[src],%[s],2),%[temp]        \n"
      "vmovq        (%[temp]),%%xmm2               \n"
      "vmovq        (%[temp],%[s]),%%xmm3          \n"
      "lea          (%[temp],%[s],2),%[temp]       \n"
      "vmovq        (%[temp]),%%xmm4               \n"
      "vinserti128  $1,%%xmm4,%%ymm0,%%ymm0        \n"
      "vmovq        (%[temp],%[s]),%%xmm5          \n"
      "vinserti128  $1,%%xmm5,%%ymm1,%%ymm1        \n"
      "lea          (%[temp],%[s],2),%[temp]       \n"
      "vmovq        (%[temp]),%%xmm4               \n"
      "vinserti128  $1,%%xmm4,%%ymm2,%%ymm2        \n"
      "vmovq        (%[temp],%[s]),%%xmm5          \n"
      "vinserti128  $1,%%xmm5,%%ymm3,%%ymm3        \n"
      "jmp          3f                             \n"

      // rem_w == 1: load 4 bytes per row from 8 rows.
      "1:                                          \n"
      "vmovd        (%[src]),%%xmm0                \n"
      "vmovd        (%[src],%[s]),%%xmm1           \n"
      "lea          (%[src],%[s],2),%[temp]        \n"
      "vmovd        (%[temp]),%%xmm2               \n"
      "vmovd        (%[temp],%[s]),%%xmm3          \n"
      "lea          (%[temp],%[s],2),%[temp]       \n"
      "vmovd        (%[temp]),%%xmm4               \n"
      "vinserti128  $1,%%xmm4,%%ymm0,%%ymm0        \n"
      "vmovd        (%[temp],%[s]),%%xmm5          \n"
      "vinserti128  $1,%%xmm5,%%ymm1,%%ymm1        \n"
      "lea          (%[temp],%[s],2),%[temp]       \n"
      "vmovd        (%[temp]),%%xmm4               \n"
      "vinserti128  $1,%%xmm4,%%ymm2,%%ymm2        \n"
      "vmovd        (%[temp],%[s]),%%xmm5          \n"
      "vinserti128  $1,%%xmm5,%%ymm3,%%ymm3        \n"

      "3:                                          \n"
      "vpunpckldq   %%ymm1,%%ymm0,%%ymm4           \n"
      "vpunpckldq   %%ymm3,%%ymm2,%%ymm5           \n"
      "vpunpcklqdq  %%ymm5,%%ymm4,%%ymm6           \n"
      "vmovdqu      %%ymm6,(%[dst])                \n"
      "cmpl         $1,%[rem_w]                    \n"
      "jle          4f                             \n"
      "vpunpckhqdq  %%ymm5,%%ymm4,%%ymm7           \n"
      "vmovdqu      %%ymm7,(%[dst],%[d])           \n"
      "cmpl         $2,%[rem_w]                    \n"
      "jle          4f                             \n"
      "vpunpckhdq   %%ymm1,%%ymm0,%%ymm4           \n"
      "vpunpckhdq   %%ymm3,%%ymm2,%%ymm5           \n"
      "vpunpcklqdq  %%ymm5,%%ymm4,%%ymm6           \n"
      "vmovdqu      %%ymm6,(%[dst],%[d],2)         \n"
      "4:                                          \n"
      "vzeroupper                                  \n"
      : [temp] "=&r"(temp)
      : [src] "r"(src), [s] "r"(s), [dst] "r"(dst), [d] "r"(d),
        [rem_w] "rm"(rem_w)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7");
}

// Transpose rem_w (1..3) columns x 4 rows of 32-bit pixels using VEX 128-bit.
static void TransposeRemWx4_32_AVX2(const uint8_t* src,
                                    ptrdiff_t s,
                                    uint8_t* dst,
                                    ptrdiff_t d,
                                    int rem_w) {
  const uint8_t* temp;
  asm volatile(
      "cmpl         $2,%[rem_w]                    \n"
      "jl           1f                             \n"
      "je           2f                             \n"

      // rem_w == 3: load 12 bytes per row from 4 rows.
      "vmovq        (%[src]),%%xmm0                \n"
      "vpinsrd      $2,8(%[src]),%%xmm0,%%xmm0     \n"
      "vmovq        (%[src],%[s]),%%xmm1           \n"
      "vpinsrd      $2,8(%[src],%[s]),%%xmm1,%%xmm1 \n"
      "lea          (%[src],%[s],2),%[temp]        \n"
      "vmovq        (%[temp]),%%xmm2               \n"
      "vpinsrd      $2,8(%[temp]),%%xmm2,%%xmm2    \n"
      "vmovq        (%[temp],%[s]),%%xmm3          \n"
      "vpinsrd      $2,8(%[temp],%[s]),%%xmm3,%%xmm3 \n"
      "jmp          3f                             \n"

      // rem_w == 2: load 8 bytes per row from 4 rows.
      "2:                                          \n"
      "vmovq        (%[src]),%%xmm0                \n"
      "vmovq        (%[src],%[s]),%%xmm1           \n"
      "lea          (%[src],%[s],2),%[temp]        \n"
      "vmovq        (%[temp]),%%xmm2               \n"
      "vmovq        (%[temp],%[s]),%%xmm3          \n"
      "jmp          3f                             \n"

      // rem_w == 1: load 4 bytes per row from 4 rows.
      "1:                                          \n"
      "vmovd        (%[src]),%%xmm0                \n"
      "vmovd        (%[src],%[s]),%%xmm1           \n"
      "lea          (%[src],%[s],2),%[temp]        \n"
      "vmovd        (%[temp]),%%xmm2               \n"
      "vmovd        (%[temp],%[s]),%%xmm3          \n"

      "3:                                          \n"
      "vpunpckldq   %%xmm1,%%xmm0,%%xmm4           \n"
      "vpunpckldq   %%xmm3,%%xmm2,%%xmm5           \n"
      "vpunpcklqdq  %%xmm5,%%xmm4,%%xmm6           \n"
      "vmovdqu      %%xmm6,(%[dst])                \n"
      "cmpl         $1,%[rem_w]                    \n"
      "jle          4f                             \n"
      "vpunpckhqdq  %%xmm5,%%xmm4,%%xmm7           \n"
      "vmovdqu      %%xmm7,(%[dst],%[d])           \n"
      "cmpl         $2,%[rem_w]                    \n"
      "jle          4f                             \n"
      "vpunpckhdq   %%xmm1,%%xmm0,%%xmm4           \n"
      "vpunpckhdq   %%xmm3,%%xmm2,%%xmm5           \n"
      "vpunpcklqdq  %%xmm5,%%xmm4,%%xmm6           \n"
      "vmovdqu      %%xmm6,(%[dst],%[d],2)         \n"
      "4:                                          \n"
      : [temp] "=&r"(temp)
      : [src] "r"(src), [s] "r"(s), [dst] "r"(dst), [d] "r"(d),
        [rem_w] "rm"(rem_w)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7");
}

// Transpose arbitrary WxH 32-bit plane using AVX2 (4x8, 8x4, 4x4, and 4x{1..3}
// tiles plus exact remainder handling).
void TransposeWxH_32_AVX2(const uint8_t* src,
                          int src_stride,
                          uint8_t* dst,
                          int dst_stride,
                          int width,
                          int height) {
  const ptrdiff_t s = src_stride;
  const ptrdiff_t d = dst_stride;
  const int w4 = width & ~3;
  const int rem_w = width & 3;

  // Tier 1: 8-row strips using 4x8 YMM tiles + rem_w x 8 YMM tail.
  while (height >= 8) {
    if (w4 > 0) {
      TransposeWx8_32_AVX2(src, src_stride, dst, dst_stride, w4);
    }
    if (rem_w > 0) {
      TransposeRemWx8_32_AVX2(src + (ptrdiff_t)w4 * 4, s,
                              dst + (ptrdiff_t)w4 * d, d, rem_w);
    }
    src += 8 * s;
    dst += 32;
    height -= 8;
  }

  // Tier 2: 4-row strip using 8x4 YMM tiles + 4x4 XMM block + rem_w x 4 tail.
  if (height >= 4) {
    const int w8 = width & ~7;
    if (w8 > 0) {
      const uint8_t* src_p = src;
      uint8_t* dst_p = dst;
      int cnt = w8;
      const uint8_t* temp;
      asm volatile(
          "1:                                          \n"
          "vmovdqu      (%[src]),%%ymm0                \n"
          "vmovdqu      (%[src],%[s]),%%ymm1           \n"
          "lea          (%[src],%[s],2),%[temp]        \n"
          "vmovdqu      (%[temp]),%%ymm2               \n"
          "vmovdqu      (%[temp],%[s]),%%ymm3          \n"
          "add          $0x20,%[src]                   \n"

          "vpunpckldq   %%ymm1,%%ymm0,%%ymm4           \n"
          "vpunpckldq   %%ymm3,%%ymm2,%%ymm5           \n"
          "vpunpckhdq   %%ymm1,%%ymm0,%%ymm6           \n"
          "vpunpckhdq   %%ymm3,%%ymm2,%%ymm7           \n"

          "vpunpcklqdq  %%ymm5,%%ymm4,%%ymm0           \n"
          "vpunpckhqdq  %%ymm5,%%ymm4,%%ymm1           \n"
          "vpunpcklqdq  %%ymm7,%%ymm6,%%ymm2           \n"
          "vpunpckhqdq  %%ymm7,%%ymm6,%%ymm3           \n"

          "vmovdqu      %%xmm0,(%[dst])                \n"
          "vmovdqu      %%xmm1,(%[dst],%[d])           \n"
          "lea          (%[dst],%[d],2),%[dst]         \n"
          "vmovdqu      %%xmm2,(%[dst])                \n"
          "vmovdqu      %%xmm3,(%[dst],%[d])           \n"
          "lea          (%[dst],%[d],2),%[dst]         \n"
          "vextracti128 $1,%%ymm0,(%[dst])             \n"
          "vextracti128 $1,%%ymm1,(%[dst],%[d])        \n"
          "lea          (%[dst],%[d],2),%[dst]         \n"
          "vextracti128 $1,%%ymm2,(%[dst])             \n"
          "vextracti128 $1,%%ymm3,(%[dst],%[d])        \n"
          "lea          (%[dst],%[d],2),%[dst]         \n"
          "subl         $0x8,%[cnt]                    \n"
          "jg           1b                             \n"
          "vzeroupper                                  \n"
          : [src] "+r"(src_p), [dst] "+r"(dst_p), [cnt] "+rm"(cnt),
            [temp] "=&r"(temp)
          : [s] "r"(s), [d] "r"(d)
          : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5",
            "xmm6", "xmm7");
    }
    if (width & 4) {
      const uint8_t* src_p = src + (ptrdiff_t)w8 * 4;
      uint8_t* dst_p = dst + (ptrdiff_t)w8 * d;
      uintptr_t temp;
      asm volatile(
          "vmovdqu      (%[src]),%%xmm0                \n"
          "vmovdqu      (%[src],%[s]),%%xmm1           \n"
          "lea          (%[src],%[s],2),%[temp]        \n"
          "vmovdqu      (%[temp]),%%xmm2               \n"
          "vmovdqu      (%[temp],%[s]),%%xmm3          \n"

          "vpunpckldq   %%xmm1,%%xmm0,%%xmm4           \n"
          "vpunpckldq   %%xmm3,%%xmm2,%%xmm5           \n"
          "vpunpckhdq   %%xmm1,%%xmm0,%%xmm6           \n"
          "vpunpckhdq   %%xmm3,%%xmm2,%%xmm7           \n"

          "vpunpcklqdq  %%xmm5,%%xmm4,%%xmm0           \n"
          "vpunpckhqdq  %%xmm5,%%xmm4,%%xmm1           \n"
          "vpunpcklqdq  %%xmm7,%%xmm6,%%xmm2           \n"
          "vpunpckhqdq  %%xmm7,%%xmm6,%%xmm3           \n"

          "vmovdqu      %%xmm0,(%[dst])                \n"
          "vmovdqu      %%xmm1,(%[dst],%[d])           \n"
          "lea          (%[dst],%[d],2),%[temp]        \n"
          "vmovdqu      %%xmm2,(%[temp])               \n"
          "vmovdqu      %%xmm3,(%[temp],%[d])          \n"
          : [temp] "=&r"(temp)
          : [src] "r"(src_p), [dst] "r"(dst_p), [s] "r"(s), [d] "r"(d)
          : "memory", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
            "xmm7");
    }
    if (rem_w > 0) {
      TransposeRemWx4_32_AVX2(src + (ptrdiff_t)w4 * 4, s,
                              dst + (ptrdiff_t)w4 * d, d, rem_w);
    }
    src += 4 * s;
    dst += 16;
    height -= 4;
  }

  // Tier 3: 1..3 remaining source rows using 4 x height XMM tiles + corner.
  if (height > 0) {
    if (w4 > 0) {
      const uint8_t* src_p = src;
      uint8_t* dst_p = dst;
      int cnt = w4;
      if (height == 1) {
        asm volatile(
            "1:                                          \n"
            "vmovdqu      (%[src]),%%xmm0                \n"
            "add          $0x10,%[src]                   \n"
            "vmovd        %%xmm0,(%[dst])                \n"
            "vpextrd      $1,%%xmm0,(%[dst],%[d])        \n"
            "lea          (%[dst],%[d],2),%[dst]         \n"
            "vpextrd      $2,%%xmm0,(%[dst])             \n"
            "vpextrd      $3,%%xmm0,(%[dst],%[d])        \n"
            "lea          (%[dst],%[d],2),%[dst]         \n"
            "sub          $0x4,%[cnt]                    \n"
            "jg           1b                             \n"
            : [src] "+r"(src_p), [dst] "+r"(dst_p), [cnt] "+r"(cnt)
            : [d] "r"(d)
            : "memory", "cc", "xmm0");
      } else if (height == 2) {
        asm volatile(
            "1:                                          \n"
            "vmovdqu      (%[src]),%%xmm0                \n"
            "vmovdqu      (%[src],%[s]),%%xmm1           \n"
            "add          $0x10,%[src]                   \n"
            "vpunpckldq   %%xmm1,%%xmm0,%%xmm2           \n"
            "vpunpckhdq   %%xmm1,%%xmm0,%%xmm3           \n"
            "vmovq        %%xmm2,(%[dst])                \n"
            "vmovhpd      %%xmm2,(%[dst],%[d])           \n"
            "lea          (%[dst],%[d],2),%[dst]         \n"
            "vmovq        %%xmm3,(%[dst])                \n"
            "vmovhpd      %%xmm3,(%[dst],%[d])           \n"
            "lea          (%[dst],%[d],2),%[dst]         \n"
            "sub          $0x4,%[cnt]                    \n"
            "jg           1b                             \n"
            : [src] "+r"(src_p), [dst] "+r"(dst_p), [cnt] "+r"(cnt)
            : [s] "r"(s), [d] "r"(d)
            : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3");
      } else {
        asm volatile(
            "vpxor        %%xmm3,%%xmm3,%%xmm3           \n"
            "1:                                          \n"
            "vmovdqu      (%[src]),%%xmm0                \n"
            "vmovdqu      (%[src],%[s]),%%xmm1           \n"
            "vmovdqu      (%[src],%[s],2),%%xmm2         \n"
            "add          $0x10,%[src]                   \n"
            "vpunpckldq   %%xmm1,%%xmm0,%%xmm4           \n"
            "vpunpckldq   %%xmm3,%%xmm2,%%xmm5           \n"
            "vpunpckhdq   %%xmm1,%%xmm0,%%xmm6           \n"
            "vpunpckhdq   %%xmm3,%%xmm2,%%xmm7           \n"
            "vpunpcklqdq  %%xmm5,%%xmm4,%%xmm0           \n"
            "vpunpckhqdq  %%xmm5,%%xmm4,%%xmm1           \n"
            "vpunpcklqdq  %%xmm7,%%xmm6,%%xmm2           \n"
            "vmovq        %%xmm0,(%[dst])                \n"
            "vpextrd      $2,%%xmm0,8(%[dst])            \n"
            "vmovq        %%xmm1,(%[dst],%[d])           \n"
            "vpextrd      $2,%%xmm1,8(%[dst],%[d])       \n"
            "lea          (%[dst],%[d],2),%[dst]         \n"
            "vmovq        %%xmm2,(%[dst])                \n"
            "vpextrd      $2,%%xmm2,8(%[dst])            \n"
            "vpunpckhqdq  %%xmm7,%%xmm6,%%xmm4           \n"
            "vmovq        %%xmm4,(%[dst],%[d])           \n"
            "vpextrd      $2,%%xmm4,8(%[dst],%[d])       \n"
            "lea          (%[dst],%[d],2),%[dst]         \n"
            "sub          $0x4,%[cnt]                    \n"
            "jg           1b                             \n"
            : [src] "+r"(src_p), [dst] "+r"(dst_p), [cnt] "+r"(cnt)
            : [s] "r"(s), [d] "r"(d)
            : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5",
              "xmm6", "xmm7");
      }
    }
    for (int x = w4; x < width; ++x) {
      uint8_t* dst_row = dst + (ptrdiff_t)x * d;
      for (int y = 0; y < height; ++y) {
        memcpy(dst_row + y * 4, src + (ptrdiff_t)y * s + x * 4, 4);
      }
    }
  }
}
#endif  // defined(HAS_TRANSPOSEWXH_32_AVX2)

#if defined(HAS_TRANSPOSEWX16_32_AVX512BW)
// Transpose 16 rows of 32 bit plane (arbitrary width) using 4x16 ZMM vertical
// tiles in zmm0..zmm7 with k1-masked right tail.
LIBYUV_TARGET_AVX512BW
void TransposeWx16_32_AVX512BW(const uint8_t* src,
                               int src_stride,
                               uint8_t* dst,
                               int dst_stride,
                               int width) {
  const ptrdiff_t s = src_stride;
  const ptrdiff_t d = dst_stride;
  const int n = width & ~3;
  if (n > 0) {
    int cnt = n;
    const uint8_t* temp;
    asm volatile(
        "1:                                           \n"
        "vmovdqu      (%[src]),%%xmm0                 \n"
        "vmovdqu      (%[src],%[s]),%%xmm1            \n"
        "lea          (%[src],%[s],2),%[temp]         \n"
        "vmovdqu      (%[temp]),%%xmm2                \n"
        "vmovdqu      (%[temp],%[s]),%%xmm3           \n"
        "lea          (%[temp],%[s],2),%[temp]        \n"

        "vinserti32x4 $1,(%[temp]),%%zmm0,%%zmm0      \n"
        "vinserti32x4 $1,(%[temp],%[s]),%%zmm1,%%zmm1 \n"
        "lea          (%[temp],%[s],2),%[temp]        \n"
        "vinserti32x4 $1,(%[temp]),%%zmm2,%%zmm2      \n"
        "vinserti32x4 $1,(%[temp],%[s]),%%zmm3,%%zmm3 \n"
        "lea          (%[temp],%[s],2),%[temp]        \n"

        "vinserti32x4 $2,(%[temp]),%%zmm0,%%zmm0      \n"
        "vinserti32x4 $2,(%[temp],%[s]),%%zmm1,%%zmm1 \n"
        "lea          (%[temp],%[s],2),%[temp]        \n"
        "vinserti32x4 $2,(%[temp]),%%zmm2,%%zmm2      \n"
        "vinserti32x4 $2,(%[temp],%[s]),%%zmm3,%%zmm3 \n"
        "lea          (%[temp],%[s],2),%[temp]        \n"

        "vinserti32x4 $3,(%[temp]),%%zmm0,%%zmm0      \n"
        "vinserti32x4 $3,(%[temp],%[s]),%%zmm1,%%zmm1 \n"
        "lea          (%[temp],%[s],2),%[temp]        \n"
        "vinserti32x4 $3,(%[temp]),%%zmm2,%%zmm2      \n"
        "vinserti32x4 $3,(%[temp],%[s]),%%zmm3,%%zmm3 \n"
        "add          $0x10,%[src]                    \n"

        // Stage 1: 32-bit unpack across all 4 128-bit lanes
        "vpunpckldq   %%zmm1,%%zmm0,%%zmm16            \n"
        "vpunpckldq   %%zmm3,%%zmm2,%%zmm17            \n"
        "vpunpckhdq   %%zmm1,%%zmm0,%%zmm18            \n"
        "vpunpckhdq   %%zmm3,%%zmm2,%%zmm19            \n"

        // Stage 2: 64-bit unpack across all 4 128-bit lanes
        "vpunpcklqdq  %%zmm17,%%zmm16,%%zmm0           \n"
        "vpunpckhqdq  %%zmm17,%%zmm16,%%zmm1           \n"
        "vpunpcklqdq  %%zmm19,%%zmm18,%%zmm2           \n"
        "vpunpckhqdq  %%zmm19,%%zmm18,%%zmm3           \n"

        // Store 4 full 512-bit (64 B) rows = 16 32-bit pixels each
        "vmovdqu32    %%zmm0,(%[dst])                 \n"
        "vmovdqu32    %%zmm1,(%[dst],%[d])            \n"
        "lea          (%[dst],%[d],2),%[dst]          \n"
        "vmovdqu32    %%zmm2,(%[dst])                 \n"
        "vmovdqu32    %%zmm3,(%[dst],%[d])            \n"
        "lea          (%[dst],%[d],2),%[dst]          \n"
        "sub          $0x4,%[cnt]                     \n"
        "jg           1b                              \n"
        "vzeroupper                                   \n"
        : [src] "+r"(src),    // %[src]
          [dst] "+r"(dst),    // %[dst]
          [cnt] "+r"(cnt),    // %[cnt]
          [temp] "=&r"(temp)  // %[temp]
        : [s] "r"(s),         // %[s]
          [d] "r"(d)          // %[d]
        : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm16", "xmm17",
          "xmm18", "xmm19");
    width -= n;
  }
  if (width > 0) {
    const uint32_t col_mask = (1u << width) - 1;
    const uint8_t* temp;
    asm volatile(
        "kmovw        %[col_mask],%%k1                   \n"
        "vmovdqu32    (%[src]),%%xmm0%{%%k1%}%{z%}       \n"
        "vmovdqu32    (%[src],%[s]),%%xmm1%{%%k1%}%{z%}  \n"
        "lea          (%[src],%[s],2),%[temp]            \n"
        "vmovdqu32    (%[temp]),%%xmm2%{%%k1%}%{z%}      \n"
        "vmovdqu32    (%[temp],%[s]),%%xmm3%{%%k1%}%{z%} \n"
        "lea          (%[temp],%[s],2),%[temp]           \n"

        "vmovdqu32    (%[temp]),%%xmm20%{%%k1%}%{z%}     \n"
        "vinserti32x4 $1,%%xmm20,%%zmm0,%%zmm0           \n"
        "vmovdqu32    (%[temp],%[s]),%%xmm20%{%%k1%}%{z%} \n"
        "vinserti32x4 $1,%%xmm20,%%zmm1,%%zmm1           \n"
        "lea          (%[temp],%[s],2),%[temp]           \n"
        "vmovdqu32    (%[temp]),%%xmm20%{%%k1%}%{z%}     \n"
        "vinserti32x4 $1,%%xmm20,%%zmm2,%%zmm2           \n"
        "vmovdqu32    (%[temp],%[s]),%%xmm20%{%%k1%}%{z%} \n"
        "vinserti32x4 $1,%%xmm20,%%zmm3,%%zmm3           \n"
        "lea          (%[temp],%[s],2),%[temp]           \n"

        "vmovdqu32    (%[temp]),%%xmm20%{%%k1%}%{z%}     \n"
        "vinserti32x4 $2,%%xmm20,%%zmm0,%%zmm0           \n"
        "vmovdqu32    (%[temp],%[s]),%%xmm20%{%%k1%}%{z%} \n"
        "vinserti32x4 $2,%%xmm20,%%zmm1,%%zmm1           \n"
        "lea          (%[temp],%[s],2),%[temp]           \n"
        "vmovdqu32    (%[temp]),%%xmm20%{%%k1%}%{z%}     \n"
        "vinserti32x4 $2,%%xmm20,%%zmm2,%%zmm2           \n"
        "vmovdqu32    (%[temp],%[s]),%%xmm20%{%%k1%}%{z%} \n"
        "vinserti32x4 $2,%%xmm20,%%zmm3,%%zmm3           \n"
        "lea          (%[temp],%[s],2),%[temp]           \n"

        "vmovdqu32    (%[temp]),%%xmm20%{%%k1%}%{z%}     \n"
        "vinserti32x4 $3,%%xmm20,%%zmm0,%%zmm0           \n"
        "vmovdqu32    (%[temp],%[s]),%%xmm20%{%%k1%}%{z%} \n"
        "vinserti32x4 $3,%%xmm20,%%zmm1,%%zmm1           \n"
        "lea          (%[temp],%[s],2),%[temp]           \n"
        "vmovdqu32    (%[temp]),%%xmm20%{%%k1%}%{z%}     \n"
        "vinserti32x4 $3,%%xmm20,%%zmm2,%%zmm2           \n"
        "vmovdqu32    (%[temp],%[s]),%%xmm20%{%%k1%}%{z%} \n"
        "vinserti32x4 $3,%%xmm20,%%zmm3,%%zmm3           \n"

        "vpunpckldq   %%zmm1,%%zmm0,%%zmm16              \n"
        "vpunpckldq   %%zmm3,%%zmm2,%%zmm17              \n"
        "vpunpckhdq   %%zmm1,%%zmm0,%%zmm18              \n"
        "vpunpckhdq   %%zmm3,%%zmm2,%%zmm19              \n"

        "vpunpcklqdq  %%zmm17,%%zmm16,%%zmm0             \n"
        "vpunpckhqdq  %%zmm17,%%zmm16,%%zmm1             \n"
        "vpunpcklqdq  %%zmm19,%%zmm18,%%zmm2             \n"
        "vpunpckhqdq  %%zmm19,%%zmm18,%%zmm3             \n"

        "vmovdqu32    %%zmm0,(%[dst])                    \n"
        "cmp          $1,%[width]                        \n"
        "jle          2f                                 \n"
        "vmovdqu32    %%zmm1,(%[dst],%[d])               \n"
        "cmp          $2,%[width]                        \n"
        "jle          2f                                 \n"
        "lea          (%[dst],%[d],2),%[dst]             \n"
        "vmovdqu32    %%zmm2,(%[dst])                    \n"
        "2:                                              \n"
        "vzeroupper                                      \n"
        : [dst] "+r"(dst),           // %[dst]
          [temp] "=&r"(temp)         // %[temp]
        : [src] "r"(src),            // %[src]
          [s] "r"(s),                // %[s]
          [d] "r"(d),                // %[d]
          [col_mask] "r"(col_mask),  // %[col_mask]
          [width] "r"(width)         // %[width]
        : "memory", "cc", "k1", "xmm0", "xmm1", "xmm2", "xmm3", "xmm16",
          "xmm17", "xmm18", "xmm19", "xmm20");
  }
}
#endif  // defined(HAS_TRANSPOSEWX16_32_AVX512BW)

#if defined(HAS_TRANSPOSEWXH_32_ACEV1)
LIBYUV_TARGET_ACEV1
void TransposeWxH_32_ACEV1(const uint8_t* src,
                           int src_stride,
                           uint8_t* dst,
                           int dst_stride,
                           int width,
                           int height) {
  if (width <= 0 || height <= 0) {
    return;
  }
  const uint8_t* src2;
  const uint8_t* src3;
  uint8_t* dst2;
  int w;
  int cnt;
  asm volatile(
      "ldtilecfg %[tilecfg]                             \n"

      // Process up to 16 32-bit rows per iteration of the outer loop.
      "1:                                               \n"
      "movl      $16, %k[cnt]                           \n"
      "cmpl      $16, %k[height]                        \n"
      "cmovlel   %k[height], %k[cnt]                    \n"
      "movl      $-1, %%eax                             \n"
      "bzhil     %k[cnt], %%eax, %%eax                  \n"
      "kmovw     %%eax, %%k2                            \n"
      "movq      %[src], %[src2]                        \n"
      "movq      %[dst], %[dst2]                        \n"
      "movl      %[width], %k[w]                        \n"

      // Process up to 16 32-bit columns per iteration of the inner loop.
      "2:                                               \n"
      "movl      $16, %%eax                             \n"
      "cmpl      $16, %k[w]                             \n"
      "cmovlel   %k[w], %%eax                           \n"
      "movl      $-1, %k[cnt]                           \n"
      "bzhil     %%eax, %k[cnt], %k[cnt]                \n"
      "kmovw     %k[cnt], %%k1                          \n"
      "movq      %[src2], %[src3]                       \n"

      // Load H <= 16 rows into TMM0 columns.
      "movl      $16, %k[cnt]                           \n"
      "cmpl      $16, %k[height]                        \n"
      "cmovlel   %k[height], %k[cnt]                    \n"
      "xorl      %%eax, %%eax                           \n"
      "3:                                               \n"
      "vmovdqu32 (%[src3]), %%zmm0%{%%k1%}%{z%}         \n"
      // tilemovcol %eax, %zmm0, %tmm0
      ".byte     0x62, 0xf2, 0xfd, 0x48, 0x4b, 0xc0     \n"
      "addq      %[src_stride], %[src3]                 \n"
      "incl      %%eax                                  \n"
      "cmpl      %k[cnt], %%eax                         \n"
      "jne       3b                                     \n"

      // Store W <= 16 rows from TMM0 rows.
      "movl      $16, %k[cnt]                           \n"
      "cmpl      $16, %k[w]                             \n"
      "cmovlel   %k[w], %k[cnt]                         \n"
      "xorl      %%eax, %%eax                           \n"
      "4:                                               \n"
      // tilemovrow %eax, %tmm0, %zmm0
      ".byte     0x62, 0xf2, 0x7d, 0x48, 0x4a, 0xc0     \n"
      "vmovdqu32 %%zmm0, (%[dst2])%{%%k2%}              \n"
      "addq      %[dst_stride], %[dst2]                 \n"
      "incl      %%eax                                  \n"
      "cmpl      %k[cnt], %%eax                         \n"
      "jne       4b                                     \n"

      "addq      $64, %[src2]                           \n"
      "subl      $16, %k[w]                             \n"
      "jg        2b                                     \n"

      "movq      %[src_stride], %%rax                   \n"
      "salq      $4, %%rax                              \n"
      "addq      %%rax, %[src]                          \n"
      "addq      $64, %[dst]                            \n"
      "subl      $16, %k[height]                        \n"
      "jg        1b                                     \n"

      "tilerelease                                      \n"
      "vzeroupper                                       \n"
      : [src] "+r"(src),                          // %[src]
        [dst] "+r"(dst),                          // %[dst]
        [height] "+r"(height),                    // %[height]
        [src2] "=&r"(src2),                       // %[src2]
        [src3] "=&r"(src3),                       // %[src3]
        [dst2] "=&r"(dst2),                       // %[dst2]
        [w] "=&r"(w),                             // %[w]
        [cnt] "=&r"(cnt)                          // %[cnt]
      : [src_stride] "r"((ptrdiff_t)src_stride),  // %[src_stride]
        [dst_stride] "r"((ptrdiff_t)dst_stride),  // %[dst_stride]
        [width] "rm"(width),                      // %[width]
        [tilecfg] "m"(kTileCfgPalette2)           // %[tilecfg]
      : "memory", "cc", "rax", "k1", "k2", "xmm0"
#if defined(__clang__)
        ,
        "tmm0"
#endif
  );
}
#endif  // defined(HAS_TRANSPOSEWXH_32_ACEV1)

#if defined(HAS_TRANSPOSEWXH_24_AVX2)
#if defined(__x86_64__)
alignas(32) static const uint8_t kShufExp24To32_AVX2[32] = {
    0, 1, 2, 0x80, 3, 4, 5, 0x80, 6,  7,  8,  0x80, 9,  10, 11, 0x80,
    4, 5, 6, 0x80, 7, 8, 9, 0x80, 10, 11, 12, 0x80, 13, 14, 15, 0x80};
#endif
alignas(32) static const uint8_t kShufExp24To32_Lane_AVX2[32] = {
    0, 1, 2, 0x80, 3, 4, 5, 0x80, 6, 7, 8, 0x80, 9, 10, 11, 0x80,
    0, 1, 2, 0x80, 3, 4, 5, 0x80, 6, 7, 8, 0x80, 9, 10, 11, 0x80};
alignas(32) static const uint8_t kShufPack32To24_AVX2[32] = {
    0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 0x80, 0x80, 0x80, 0x80,
    0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 0x80, 0x80, 0x80, 0x80};
alignas(32) static const uint32_t kPermdPack32To24_AVX2[8] = {0, 1, 2, 4,
                                                              5, 6, 3, 7};

static inline void Copy3_GCC(uint8_t* dst, const uint8_t* src) {
  dst[0] = src[0];
  dst[1] = src[1];
  dst[2] = src[2];
}

// Transpose 4x4 24-bit pixels using VEX 128-bit (exact 12-byte loads/stores).
static void Transpose4x4_24_AVX2(const uint8_t* src,
                                 ptrdiff_t s,
                                 uint8_t* dst,
                                 ptrdiff_t d,
                                 int count4) {
  const uint8_t* temp;
  asm volatile(
      "vmovdqa     %[sexp], %%xmm6                 \n"
      "vmovdqa     %[spack], %%xmm7                \n"
      "1:                                          \n"
      "vmovq       (%[src]), %%xmm0                \n"
      "vpinsrd     $2, 8(%[src]), %%xmm0, %%xmm0   \n"
      "vmovq       (%[src],%[s]), %%xmm1           \n"
      "vpinsrd     $2, 8(%[src],%[s]), %%xmm1, %%xmm1 \n"
      "lea         (%[src],%[s],2), %[temp]        \n"
      "vmovq       (%[temp]), %%xmm2               \n"
      "vpinsrd     $2, 8(%[temp]), %%xmm2, %%xmm2  \n"
      "vmovq       (%[temp],%[s]), %%xmm3          \n"
      "vpinsrd     $2, 8(%[temp],%[s]), %%xmm3, %%xmm3 \n"
      "add         $12, %[src]                     \n"
      "vpshufb     %%xmm6, %%xmm0, %%xmm0          \n"
      "vpshufb     %%xmm6, %%xmm1, %%xmm1          \n"
      "vpshufb     %%xmm6, %%xmm2, %%xmm2          \n"
      "vpshufb     %%xmm6, %%xmm3, %%xmm3          \n"
      "vpunpckldq  %%xmm1, %%xmm0, %%xmm4          \n"
      "vpunpckhdq  %%xmm1, %%xmm0, %%xmm5          \n"
      "vpunpckldq  %%xmm3, %%xmm2, %%xmm0          \n"
      "vpunpckhdq  %%xmm3, %%xmm2, %%xmm1          \n"
      "vpunpcklqdq %%xmm0, %%xmm4, %%xmm2          \n"
      "vpunpckhqdq %%xmm0, %%xmm4, %%xmm3          \n"
      "vpunpcklqdq %%xmm1, %%xmm5, %%xmm4          \n"
      "vpunpckhqdq %%xmm1, %%xmm5, %%xmm5          \n"
      "vpshufb     %%xmm7, %%xmm2, %%xmm2          \n"
      "vpshufb     %%xmm7, %%xmm3, %%xmm3          \n"
      "vpshufb     %%xmm7, %%xmm4, %%xmm4          \n"
      "vpshufb     %%xmm7, %%xmm5, %%xmm5          \n"
      "vmovq       %%xmm2, (%[dst])                \n"
      "vpextrd     $2, %%xmm2, 8(%[dst])           \n"
      "vmovq       %%xmm3, (%[dst],%[d])           \n"
      "vpextrd     $2, %%xmm3, 8(%[dst],%[d])      \n"
      "lea         (%[dst],%[d],2), %[dst]         \n"
      "vmovq       %%xmm4, (%[dst])                \n"
      "vpextrd     $2, %%xmm4, 8(%[dst])           \n"
      "vmovq       %%xmm5, (%[dst],%[d])           \n"
      "vpextrd     $2, %%xmm5, 8(%[dst],%[d])      \n"
      "lea         (%[dst],%[d],2), %[dst]         \n"
      "subl        $4, %[cnt]                      \n"
      "jg          1b                              \n"
      : [src] "+r"(src), [dst] "+r"(dst),
#if defined(__i386__)
        [cnt] "+m"(count4),
#else
        [cnt] "+r"(count4),
#endif
        [temp] "=&r"(temp)
      : [s] "r"(s), [d] "r"(d), [sexp] "m"(kShufExp24To32_Lane_AVX2),
        [spack] "m"(kShufPack32To24_AVX2)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7");
}

// Transpose 4x8 24-bit pixels using ymm0..ymm7 (32-bit and 64-bit safe).
static void Transpose4x8_24_AVX2(const uint8_t* src,
                                 ptrdiff_t s,
                                 uint8_t* dst,
                                 ptrdiff_t d,
                                 int count4) {
  const uint8_t* temp;
  asm volatile(
      "1:                                          \n"
      "vmovq       (%[src]), %%xmm0                \n"
      "vpinsrd     $2, 8(%[src]), %%xmm0, %%xmm0   \n"
      "vmovq       (%[src],%[s]), %%xmm1           \n"
      "vpinsrd     $2, 8(%[src],%[s]), %%xmm1, %%xmm1 \n"
      "lea         (%[src],%[s],2), %[temp]        \n"
      "vmovq       (%[temp]), %%xmm2               \n"
      "vpinsrd     $2, 8(%[temp]), %%xmm2, %%xmm2  \n"
      "vmovq       (%[temp],%[s]), %%xmm3          \n"
      "vpinsrd     $2, 8(%[temp],%[s]), %%xmm3, %%xmm3 \n"
      "lea         (%[temp],%[s],2), %[temp]       \n"
      "vmovq       (%[temp]), %%xmm4               \n"
      "vpinsrd     $2, 8(%[temp]), %%xmm4, %%xmm4  \n"
      "vinserti128 $1, %%xmm4, %%ymm0, %%ymm0      \n"
      "vmovq       (%[temp],%[s]), %%xmm5          \n"
      "vpinsrd     $2, 8(%[temp],%[s]), %%xmm5, %%xmm5 \n"
      "vinserti128 $1, %%xmm5, %%ymm1, %%ymm1      \n"
      "lea         (%[temp],%[s],2), %[temp]       \n"
      "vmovq       (%[temp]), %%xmm4               \n"
      "vpinsrd     $2, 8(%[temp]), %%xmm4, %%xmm4  \n"
      "vinserti128 $1, %%xmm4, %%ymm2, %%ymm2      \n"
      "vmovq       (%[temp],%[s]), %%xmm5          \n"
      "vpinsrd     $2, 8(%[temp],%[s]), %%xmm5, %%xmm5 \n"
      "vinserti128 $1, %%xmm5, %%ymm3, %%ymm3      \n"
      "add         $12, %[src]                     \n"
      "vmovdqa     %[sexp], %%ymm6                 \n"
      "vpshufb     %%ymm6, %%ymm0, %%ymm0          \n"
      "vpshufb     %%ymm6, %%ymm1, %%ymm1          \n"
      "vpshufb     %%ymm6, %%ymm2, %%ymm2          \n"
      "vpshufb     %%ymm6, %%ymm3, %%ymm3          \n"
      "vpunpckldq  %%ymm1, %%ymm0, %%ymm4          \n"
      "vpunpckhdq  %%ymm1, %%ymm0, %%ymm5          \n"
      "vpunpckldq  %%ymm3, %%ymm2, %%ymm6          \n"
      "vpunpckhdq  %%ymm3, %%ymm2, %%ymm7          \n"
      "vpunpcklqdq %%ymm6, %%ymm4, %%ymm0          \n"
      "vpunpckhqdq %%ymm6, %%ymm4, %%ymm1          \n"
      "vpunpcklqdq %%ymm7, %%ymm5, %%ymm2          \n"
      "vpunpckhqdq %%ymm7, %%ymm5, %%ymm3          \n"
      "vmovdqa     %[spack], %%ymm6                \n"
      "vmovdqa     %[pd], %%ymm7                   \n"
      "vpshufb     %%ymm6, %%ymm0, %%ymm0          \n"
      "vpermd      %%ymm0, %%ymm7, %%ymm0          \n"
      "vpshufb     %%ymm6, %%ymm1, %%ymm1          \n"
      "vpermd      %%ymm1, %%ymm7, %%ymm1          \n"
      "vpshufb     %%ymm6, %%ymm2, %%ymm2          \n"
      "vpermd      %%ymm2, %%ymm7, %%ymm2          \n"
      "vpshufb     %%ymm6, %%ymm3, %%ymm3          \n"
      "vpermd      %%ymm3, %%ymm7, %%ymm3          \n"
      "vmovdqu     %%xmm0, (%[dst])                \n"
      "vextracti128 $1, %%ymm0, %%xmm4             \n"
      "vmovq       %%xmm4, 16(%[dst])              \n"
      "vmovdqu     %%xmm1, (%[dst],%[d])           \n"
      "vextracti128 $1, %%ymm1, %%xmm5             \n"
      "vmovq       %%xmm5, 16(%[dst],%[d])         \n"
      "lea         (%[dst],%[d],2), %[dst]         \n"
      "vmovdqu     %%xmm2, (%[dst])                \n"
      "vextracti128 $1, %%ymm2, %%xmm4             \n"
      "vmovq       %%xmm4, 16(%[dst])              \n"
      "vmovdqu     %%xmm3, (%[dst],%[d])           \n"
      "vextracti128 $1, %%ymm3, %%xmm5             \n"
      "vmovq       %%xmm5, 16(%[dst],%[d])         \n"
      "lea         (%[dst],%[d],2), %[dst]         \n"
      "subl        $4, %[cnt]                      \n"
      "jg          1b                              \n"
      "vzeroupper                                  \n"
      : [src] "+r"(src), [dst] "+r"(dst),
#if defined(__i386__)
        [cnt] "+m"(count4),
#else
        [cnt] "+r"(count4),
#endif
        [temp] "=&r"(temp)
      : [s] "r"(s), [d] "r"(d), [sexp] "m"(kShufExp24To32_Lane_AVX2),
        [spack] "m"(kShufPack32To24_AVX2), [pd] "m"(kPermdPack32To24_AVX2)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7");
}

void TransposeWxH_24_AVX2(const uint8_t* src,
                          int src_stride,
                          uint8_t* dst,
                          int dst_stride,
                          int width,
                          int height) {
  const ptrdiff_t s = src_stride;
  const ptrdiff_t d = dst_stride;
  const int w4 = width & ~3;
#if defined(__x86_64__)
  const int w8 = width & ~7;
#endif

  while (height >= 8) {
#if defined(__x86_64__)
    if (w8 > 0) {
      const uint8_t* sp = src;
      uint8_t* dp = dst;
      int cnt = w8;
      const uint8_t* temp;
      asm volatile(
          "vmovdqa     %[sexp], %%ymm12                \n"
          "vmovdqa     %[spack], %%ymm13               \n"
          "vmovdqa     %[pd], %%ymm14                  \n"
          "1:                                          \n"
          "vmovdqu     (%[sp]), %%xmm0                 \n"
          "vinserti128 $1, 8(%[sp]), %%ymm0, %%ymm0    \n"
          "vmovdqu     (%[sp],%[s]), %%xmm1            \n"
          "vinserti128 $1, 8(%[sp],%[s]), %%ymm1, %%ymm1 \n"
          "lea         (%[sp],%[s],2), %[temp]         \n"
          "vmovdqu     (%[temp]), %%xmm2               \n"
          "vinserti128 $1, 8(%[temp]), %%ymm2, %%ymm2  \n"
          "vmovdqu     (%[temp],%[s]), %%xmm3          \n"
          "vinserti128 $1, 8(%[temp],%[s]), %%ymm3, %%ymm3 \n"
          "lea         (%[temp],%[s],2), %[temp]       \n"
          "vmovdqu     (%[temp]), %%xmm4               \n"
          "vinserti128 $1, 8(%[temp]), %%ymm4, %%ymm4  \n"
          "vmovdqu     (%[temp],%[s]), %%xmm5          \n"
          "vinserti128 $1, 8(%[temp],%[s]), %%ymm5, %%ymm5 \n"
          "lea         (%[temp],%[s],2), %[temp]       \n"
          "vmovdqu     (%[temp]), %%xmm6               \n"
          "vinserti128 $1, 8(%[temp]), %%ymm6, %%ymm6  \n"
          "vmovdqu     (%[temp],%[s]), %%xmm7          \n"
          "vinserti128 $1, 8(%[temp],%[s]), %%ymm7, %%ymm7 \n"
          "addq        $24, %[sp]                      \n"
          "vpshufb     %%ymm12, %%ymm0, %%ymm0         \n"
          "vpshufb     %%ymm12, %%ymm1, %%ymm1         \n"
          "vpshufb     %%ymm12, %%ymm2, %%ymm2         \n"
          "vpshufb     %%ymm12, %%ymm3, %%ymm3         \n"
          "vpshufb     %%ymm12, %%ymm4, %%ymm4         \n"
          "vpshufb     %%ymm12, %%ymm5, %%ymm5         \n"
          "vpshufb     %%ymm12, %%ymm6, %%ymm6         \n"
          "vpshufb     %%ymm12, %%ymm7, %%ymm7         \n"
          "vpunpckldq  %%ymm1, %%ymm0, %%ymm8          \n"
          "vpunpckhdq  %%ymm1, %%ymm0, %%ymm9          \n"
          "vpunpckldq  %%ymm3, %%ymm2, %%ymm10         \n"
          "vpunpckhdq  %%ymm3, %%ymm2, %%ymm11         \n"
          "vpunpcklqdq %%ymm10, %%ymm8, %%ymm0         \n"
          "vpunpckhqdq %%ymm10, %%ymm8, %%ymm1         \n"
          "vpunpcklqdq %%ymm11, %%ymm9, %%ymm2         \n"
          "vpunpckhqdq %%ymm11, %%ymm9, %%ymm3         \n"
          "vpunpckldq  %%ymm5, %%ymm4, %%ymm8          \n"
          "vpunpckhdq  %%ymm5, %%ymm4, %%ymm9          \n"
          "vpunpckldq  %%ymm7, %%ymm6, %%ymm10         \n"
          "vpunpckhdq  %%ymm7, %%ymm6, %%ymm11         \n"
          "vpunpcklqdq %%ymm10, %%ymm8, %%ymm4         \n"
          "vpunpckhqdq %%ymm10, %%ymm8, %%ymm5         \n"
          "vpunpcklqdq %%ymm11, %%ymm9, %%ymm6         \n"
          "vpunpckhqdq %%ymm11, %%ymm9, %%ymm7         \n"
          "vperm2i128  $0x20, %%ymm4, %%ymm0, %%ymm8   \n"
          "vperm2i128  $0x31, %%ymm4, %%ymm0, %%ymm9   \n"
          "vperm2i128  $0x20, %%ymm5, %%ymm1, %%ymm10  \n"
          "vperm2i128  $0x31, %%ymm5, %%ymm1, %%ymm11  \n"
          "vperm2i128  $0x20, %%ymm6, %%ymm2, %%ymm0   \n"
          "vperm2i128  $0x31, %%ymm6, %%ymm2, %%ymm1   \n"
          "vperm2i128  $0x20, %%ymm7, %%ymm3, %%ymm2   \n"
          "vperm2i128  $0x31, %%ymm7, %%ymm3, %%ymm3   \n"
          "vpshufb     %%ymm13, %%ymm8, %%ymm8         \n"
          "vpermd      %%ymm8, %%ymm14, %%ymm8         \n"
          "vpshufb     %%ymm13, %%ymm10, %%ymm10       \n"
          "vpermd      %%ymm10, %%ymm14, %%ymm10       \n"
          "vpshufb     %%ymm13, %%ymm0, %%ymm0         \n"
          "vpermd      %%ymm0, %%ymm14, %%ymm0         \n"
          "vpshufb     %%ymm13, %%ymm2, %%ymm2         \n"
          "vpermd      %%ymm2, %%ymm14, %%ymm2         \n"
          "vpshufb     %%ymm13, %%ymm9, %%ymm9         \n"
          "vpermd      %%ymm9, %%ymm14, %%ymm9         \n"
          "vpshufb     %%ymm13, %%ymm11, %%ymm11       \n"
          "vpermd      %%ymm11, %%ymm14, %%ymm11       \n"
          "vpshufb     %%ymm13, %%ymm1, %%ymm1         \n"
          "vpermd      %%ymm1, %%ymm14, %%ymm1         \n"
          "vpshufb     %%ymm13, %%ymm3, %%ymm3         \n"
          "vpermd      %%ymm3, %%ymm14, %%ymm3         \n"
          "vmovdqu     %%xmm8, (%[dp])                 \n"
          "vextracti128 $1, %%ymm8, %%xmm4             \n"
          "vmovq       %%xmm4, 16(%[dp])               \n"
          "vmovdqu     %%xmm10, (%[dp],%[d])           \n"
          "vextracti128 $1, %%ymm10, %%xmm5            \n"
          "vmovq       %%xmm5, 16(%[dp],%[d])          \n"
          "lea         (%[dp],%[d],2), %[dp]           \n"
          "vmovdqu     %%xmm0, (%[dp])                 \n"
          "vextracti128 $1, %%ymm0, %%xmm4             \n"
          "vmovq       %%xmm4, 16(%[dp])               \n"
          "vmovdqu     %%xmm2, (%[dp],%[d])            \n"
          "vextracti128 $1, %%ymm2, %%xmm5             \n"
          "vmovq       %%xmm5, 16(%[dp],%[d])          \n"
          "lea         (%[dp],%[d],2), %[dp]           \n"
          "vmovdqu     %%xmm9, (%[dp])                 \n"
          "vextracti128 $1, %%ymm9, %%xmm4             \n"
          "vmovq       %%xmm4, 16(%[dp])               \n"
          "vmovdqu     %%xmm11, (%[dp],%[d])           \n"
          "vextracti128 $1, %%ymm11, %%xmm5            \n"
          "vmovq       %%xmm5, 16(%[dp],%[d])          \n"
          "lea         (%[dp],%[d],2), %[dp]           \n"
          "vmovdqu     %%xmm1, (%[dp])                 \n"
          "vextracti128 $1, %%ymm1, %%xmm4             \n"
          "vmovq       %%xmm4, 16(%[dp])               \n"
          "vmovdqu     %%xmm3, (%[dp],%[d])            \n"
          "vextracti128 $1, %%ymm3, %%xmm5             \n"
          "vmovq       %%xmm5, 16(%[dp],%[d])          \n"
          "lea         (%[dp],%[d],2), %[dp]           \n"
          "subl        $8, %[cnt]                      \n"
          "jg          1b                              \n"
          "vzeroupper                                  \n"
          : [sp] "+r"(sp), [dp] "+r"(dp), [cnt] "+r"(cnt), [temp] "=&r"(temp)
          : [s] "r"(s), [d] "r"(d), [sexp] "m"(kShufExp24To32_AVX2),
            [spack] "m"(kShufPack32To24_AVX2), [pd] "m"(kPermdPack32To24_AVX2)
          : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5",
            "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13",
            "xmm14");
    }
    if (width & 4) {
      Transpose4x8_24_AVX2(src + (ptrdiff_t)w8 * 3, s, dst + (ptrdiff_t)w8 * d,
                           d, 4);
    }
#else
    if (w4 > 0) {
      Transpose4x8_24_AVX2(src, s, dst, d, w4);
    }
#endif
    for (int x = w4; x < width; ++x) {
      uint8_t* dp = dst + (ptrdiff_t)x * d;
      for (int y = 0; y < 8; ++y) {
        Copy3_GCC(dp + y * 3, src + (ptrdiff_t)y * s + x * 3);
      }
    }
    src += 8 * s;
    dst += 24;
    height -= 8;
  }

  if (height >= 4) {
    if (w4 > 0) {
      Transpose4x4_24_AVX2(src, s, dst, d, w4);
    }
    for (int x = w4; x < width; ++x) {
      uint8_t* dp = dst + (ptrdiff_t)x * d;
      for (int y = 0; y < 4; ++y) {
        Copy3_GCC(dp + y * 3, src + (ptrdiff_t)y * s + x * 3);
      }
    }
    src += 4 * s;
    dst += 12;
    height -= 4;
  }

  if (height > 0) {
    for (int x = 0; x < width; ++x) {
      uint8_t* dp = dst + (ptrdiff_t)x * d;
      for (int y = 0; y < height; ++y) {
        Copy3_GCC(dp + y * 3, src + (ptrdiff_t)y * s + x * 3);
      }
    }
  }
}
#endif  // defined(HAS_TRANSPOSEWXH_24_AVX2)

#if defined(HAS_TRANSPOSEWXH_24_AVX512BW) ||   \
    defined(HAS_TRANSPOSEWXH_24_AVX512VBMI) || \
    defined(HAS_TRANSPOSEWXH_24_ACEV1)
// In-register 16x16 32-bit transpose across zmm0..zmm15 using zmm16..zmm23.
#define TRANSPOSE16X16_32_AVX512                  \
  "vpunpckldq  %%zmm1,%%zmm0,%%zmm16          \n" \
  "vpunpckhdq  %%zmm1,%%zmm0,%%zmm17          \n" \
  "vpunpckldq  %%zmm3,%%zmm2,%%zmm18          \n" \
  "vpunpckhdq  %%zmm3,%%zmm2,%%zmm19          \n" \
  "vpunpckldq  %%zmm5,%%zmm4,%%zmm20          \n" \
  "vpunpckhdq  %%zmm5,%%zmm4,%%zmm21          \n" \
  "vpunpckldq  %%zmm7,%%zmm6,%%zmm22          \n" \
  "vpunpckhdq  %%zmm7,%%zmm6,%%zmm23          \n" \
  "vpunpcklqdq %%zmm18,%%zmm16,%%zmm0         \n" \
  "vpunpckhqdq %%zmm18,%%zmm16,%%zmm1         \n" \
  "vpunpcklqdq %%zmm19,%%zmm17,%%zmm2         \n" \
  "vpunpckhqdq %%zmm19,%%zmm17,%%zmm3         \n" \
  "vpunpcklqdq %%zmm22,%%zmm20,%%zmm4         \n" \
  "vpunpckhqdq %%zmm22,%%zmm20,%%zmm5         \n" \
  "vpunpcklqdq %%zmm23,%%zmm21,%%zmm6         \n" \
  "vpunpckhqdq %%zmm23,%%zmm21,%%zmm7         \n" \
  "vpunpckldq  %%zmm9,%%zmm8,%%zmm16          \n" \
  "vpunpckhdq  %%zmm9,%%zmm8,%%zmm17          \n" \
  "vpunpckldq  %%zmm11,%%zmm10,%%zmm18        \n" \
  "vpunpckhdq  %%zmm11,%%zmm10,%%zmm19        \n" \
  "vpunpckldq  %%zmm13,%%zmm12,%%zmm20        \n" \
  "vpunpckhdq  %%zmm13,%%zmm12,%%zmm21        \n" \
  "vpunpckldq  %%zmm15,%%zmm14,%%zmm22        \n" \
  "vpunpckhdq  %%zmm15,%%zmm14,%%zmm23        \n" \
  "vpunpcklqdq %%zmm18,%%zmm16,%%zmm8         \n" \
  "vpunpckhqdq %%zmm18,%%zmm16,%%zmm9         \n" \
  "vpunpcklqdq %%zmm19,%%zmm17,%%zmm10        \n" \
  "vpunpckhqdq %%zmm19,%%zmm17,%%zmm11        \n" \
  "vpunpcklqdq %%zmm22,%%zmm20,%%zmm12        \n" \
  "vpunpckhqdq %%zmm22,%%zmm20,%%zmm13        \n" \
  "vpunpcklqdq %%zmm23,%%zmm21,%%zmm14        \n" \
  "vpunpckhqdq %%zmm23,%%zmm21,%%zmm15        \n" \
  "vshufi32x4  $0x44,%%zmm4,%%zmm0,%%zmm16    \n" \
  "vshufi32x4  $0xee,%%zmm4,%%zmm0,%%zmm17    \n" \
  "vshufi32x4  $0x44,%%zmm12,%%zmm8,%%zmm18   \n" \
  "vshufi32x4  $0xee,%%zmm12,%%zmm8,%%zmm19   \n" \
  "vshufi32x4  $0x88,%%zmm18,%%zmm16,%%zmm0   \n" \
  "vshufi32x4  $0xdd,%%zmm18,%%zmm16,%%zmm4   \n" \
  "vshufi32x4  $0x88,%%zmm19,%%zmm17,%%zmm8   \n" \
  "vshufi32x4  $0xdd,%%zmm19,%%zmm17,%%zmm12  \n" \
  "vshufi32x4  $0x44,%%zmm5,%%zmm1,%%zmm16    \n" \
  "vshufi32x4  $0xee,%%zmm5,%%zmm1,%%zmm17    \n" \
  "vshufi32x4  $0x44,%%zmm13,%%zmm9,%%zmm18   \n" \
  "vshufi32x4  $0xee,%%zmm13,%%zmm9,%%zmm19   \n" \
  "vshufi32x4  $0x88,%%zmm18,%%zmm16,%%zmm1   \n" \
  "vshufi32x4  $0xdd,%%zmm18,%%zmm16,%%zmm5   \n" \
  "vshufi32x4  $0x88,%%zmm19,%%zmm17,%%zmm9   \n" \
  "vshufi32x4  $0xdd,%%zmm19,%%zmm17,%%zmm13  \n" \
  "vshufi32x4  $0x44,%%zmm6,%%zmm2,%%zmm16    \n" \
  "vshufi32x4  $0xee,%%zmm6,%%zmm2,%%zmm17    \n" \
  "vshufi32x4  $0x44,%%zmm14,%%zmm10,%%zmm18  \n" \
  "vshufi32x4  $0xee,%%zmm14,%%zmm10,%%zmm19  \n" \
  "vshufi32x4  $0x88,%%zmm18,%%zmm16,%%zmm2   \n" \
  "vshufi32x4  $0xdd,%%zmm18,%%zmm16,%%zmm6   \n" \
  "vshufi32x4  $0x88,%%zmm19,%%zmm17,%%zmm10  \n" \
  "vshufi32x4  $0xdd,%%zmm19,%%zmm17,%%zmm14  \n" \
  "vshufi32x4  $0x44,%%zmm7,%%zmm3,%%zmm16    \n" \
  "vshufi32x4  $0xee,%%zmm7,%%zmm3,%%zmm17    \n" \
  "vshufi32x4  $0x44,%%zmm15,%%zmm11,%%zmm18  \n" \
  "vshufi32x4  $0xee,%%zmm15,%%zmm11,%%zmm19  \n" \
  "vshufi32x4  $0x88,%%zmm18,%%zmm16,%%zmm3   \n" \
  "vshufi32x4  $0xdd,%%zmm18,%%zmm16,%%zmm7   \n" \
  "vshufi32x4  $0x88,%%zmm19,%%zmm17,%%zmm11  \n" \
  "vshufi32x4  $0xdd,%%zmm19,%%zmm17,%%zmm15  \n"

// Load bh (1..16) masked rows into zmm0..zmm15, zeroing unused rows.
#define LOAD_PARTIAL_16ROWS_AVX512(LABEL_DONE)       \
  "vpxord    %%zmm0,%%zmm0,%%zmm0                \n" \
  "vpxord    %%zmm1,%%zmm1,%%zmm1                \n" \
  "vpxord    %%zmm2,%%zmm2,%%zmm2                \n" \
  "vpxord    %%zmm3,%%zmm3,%%zmm3                \n" \
  "vpxord    %%zmm4,%%zmm4,%%zmm4                \n" \
  "vpxord    %%zmm5,%%zmm5,%%zmm5                \n" \
  "vpxord    %%zmm6,%%zmm6,%%zmm6                \n" \
  "vpxord    %%zmm7,%%zmm7,%%zmm7                \n" \
  "vpxord    %%zmm8,%%zmm8,%%zmm8                \n" \
  "vpxord    %%zmm9,%%zmm9,%%zmm9                \n" \
  "vpxord    %%zmm10,%%zmm10,%%zmm10             \n" \
  "vpxord    %%zmm11,%%zmm11,%%zmm11             \n" \
  "vpxord    %%zmm12,%%zmm12,%%zmm12             \n" \
  "vpxord    %%zmm13,%%zmm13,%%zmm13             \n" \
  "vpxord    %%zmm14,%%zmm14,%%zmm14             \n" \
  "vpxord    %%zmm15,%%zmm15,%%zmm15             \n" \
  "movq      %[sp],%[t]                          \n" \
  "vmovdqu8  (%[t]),%%zmm0%{%%k1%}%{z%}          \n" \
  "cmpl      $1,%[bh]                            \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "vmovdqu8  (%[t],%[s]),%%zmm1%{%%k1%}%{z%}     \n" \
  "cmpl      $2,%[bh]                            \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "lea       (%[t],%[s],2),%[t]                  \n" \
  "vmovdqu8  (%[t]),%%zmm2%{%%k1%}%{z%}          \n" \
  "cmpl      $3,%[bh]                            \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "vmovdqu8  (%[t],%[s]),%%zmm3%{%%k1%}%{z%}     \n" \
  "cmpl      $4,%[bh]                            \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "lea       (%[t],%[s],2),%[t]                  \n" \
  "vmovdqu8  (%[t]),%%zmm4%{%%k1%}%{z%}          \n" \
  "cmpl      $5,%[bh]                            \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "vmovdqu8  (%[t],%[s]),%%zmm5%{%%k1%}%{z%}     \n" \
  "cmpl      $6,%[bh]                            \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "lea       (%[t],%[s],2),%[t]                  \n" \
  "vmovdqu8  (%[t]),%%zmm6%{%%k1%}%{z%}          \n" \
  "cmpl      $7,%[bh]                            \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "vmovdqu8  (%[t],%[s]),%%zmm7%{%%k1%}%{z%}     \n" \
  "cmpl      $8,%[bh]                            \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "lea       (%[t],%[s],2),%[t]                  \n" \
  "vmovdqu8  (%[t]),%%zmm8%{%%k1%}%{z%}          \n" \
  "cmpl      $9,%[bh]                            \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "vmovdqu8  (%[t],%[s]),%%zmm9%{%%k1%}%{z%}     \n" \
  "cmpl      $10,%[bh]                           \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "lea       (%[t],%[s],2),%[t]                  \n" \
  "vmovdqu8  (%[t]),%%zmm10%{%%k1%}%{z%}         \n" \
  "cmpl      $11,%[bh]                           \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "vmovdqu8  (%[t],%[s]),%%zmm11%{%%k1%}%{z%}    \n" \
  "cmpl      $12,%[bh]                           \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "lea       (%[t],%[s],2),%[t]                  \n" \
  "vmovdqu8  (%[t]),%%zmm12%{%%k1%}%{z%}         \n" \
  "cmpl      $13,%[bh]                           \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "vmovdqu8  (%[t],%[s]),%%zmm13%{%%k1%}%{z%}    \n" \
  "cmpl      $14,%[bh]                           \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "lea       (%[t],%[s],2),%[t]                  \n" \
  "vmovdqu8  (%[t]),%%zmm14%{%%k1%}%{z%}         \n" \
  "cmpl      $15,%[bh]                           \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "vmovdqu8  (%[t],%[s]),%%zmm15%{%%k1%}%{z%}    \n"

// Store bw (1..16) rows from zmm0..zmm15 with k2 byte mask.
#define STORE_PARTIAL_16ROWS_AVX512(LABEL_DONE)      \
  "vmovdqu8  %%zmm0,(%[dp])%{%%k2%}              \n" \
  "cmpl      $1,%[bw]                            \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "vmovdqu8  %%zmm1,(%[dp],%[d])%{%%k2%}         \n" \
  "cmpl      $2,%[bw]                            \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "lea       (%[dp],%[d],2),%[dp]                \n" \
  "vmovdqu8  %%zmm2,(%[dp])%{%%k2%}              \n" \
  "cmpl      $3,%[bw]                            \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "vmovdqu8  %%zmm3,(%[dp],%[d])%{%%k2%}         \n" \
  "cmpl      $4,%[bw]                            \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "lea       (%[dp],%[d],2),%[dp]                \n" \
  "vmovdqu8  %%zmm4,(%[dp])%{%%k2%}              \n" \
  "cmpl      $5,%[bw]                            \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "vmovdqu8  %%zmm5,(%[dp],%[d])%{%%k2%}         \n" \
  "cmpl      $6,%[bw]                            \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "lea       (%[dp],%[d],2),%[dp]                \n" \
  "vmovdqu8  %%zmm6,(%[dp])%{%%k2%}              \n" \
  "cmpl      $7,%[bw]                            \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "vmovdqu8  %%zmm7,(%[dp],%[d])%{%%k2%}         \n" \
  "cmpl      $8,%[bw]                            \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "lea       (%[dp],%[d],2),%[dp]                \n" \
  "vmovdqu8  %%zmm8,(%[dp])%{%%k2%}              \n" \
  "cmpl      $9,%[bw]                            \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "vmovdqu8  %%zmm9,(%[dp],%[d])%{%%k2%}         \n" \
  "cmpl      $10,%[bw]                           \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "lea       (%[dp],%[d],2),%[dp]                \n" \
  "vmovdqu8  %%zmm10,(%[dp])%{%%k2%}             \n" \
  "cmpl      $11,%[bw]                           \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "vmovdqu8  %%zmm11,(%[dp],%[d])%{%%k2%}        \n" \
  "cmpl      $12,%[bw]                           \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "lea       (%[dp],%[d],2),%[dp]                \n" \
  "vmovdqu8  %%zmm12,(%[dp])%{%%k2%}             \n" \
  "cmpl      $13,%[bw]                           \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "vmovdqu8  %%zmm13,(%[dp],%[d])%{%%k2%}        \n" \
  "cmpl      $14,%[bw]                           \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "lea       (%[dp],%[d],2),%[dp]                \n" \
  "vmovdqu8  %%zmm14,(%[dp])%{%%k2%}             \n" \
  "cmpl      $15,%[bw]                           \n" \
  "jle       " LABEL_DONE                            \
  "                      \n"                         \
  "vmovdqu8  %%zmm15,(%[dp],%[d])%{%%k2%}        \n"

// Store 16 full 48-byte rows using unmasked 32B ymm + 16B xmm stores.
#define STORE_16ROWS_48B_SPLIT_AVX512                \
  "vmovdqu       %%ymm0,(%[dp])                  \n" \
  "vextracti32x4 $2,%%zmm0,32(%[dp])             \n" \
  "vmovdqu       %%ymm1,(%[dp],%[d])             \n" \
  "vextracti32x4 $2,%%zmm1,32(%[dp],%[d])        \n" \
  "lea           (%[dp],%[d],2),%[dp]            \n" \
  "vmovdqu       %%ymm2,(%[dp])                  \n" \
  "vextracti32x4 $2,%%zmm2,32(%[dp])             \n" \
  "vmovdqu       %%ymm3,(%[dp],%[d])             \n" \
  "vextracti32x4 $2,%%zmm3,32(%[dp],%[d])        \n" \
  "lea           (%[dp],%[d],2),%[dp]            \n" \
  "vmovdqu       %%ymm4,(%[dp])                  \n" \
  "vextracti32x4 $2,%%zmm4,32(%[dp])             \n" \
  "vmovdqu       %%ymm5,(%[dp],%[d])             \n" \
  "vextracti32x4 $2,%%zmm5,32(%[dp],%[d])        \n" \
  "lea           (%[dp],%[d],2),%[dp]            \n" \
  "vmovdqu       %%ymm6,(%[dp])                  \n" \
  "vextracti32x4 $2,%%zmm6,32(%[dp])             \n" \
  "vmovdqu       %%ymm7,(%[dp],%[d])             \n" \
  "vextracti32x4 $2,%%zmm7,32(%[dp],%[d])        \n" \
  "lea           (%[dp],%[d],2),%[dp]            \n" \
  "vmovdqu       %%ymm8,(%[dp])                  \n" \
  "vextracti32x4 $2,%%zmm8,32(%[dp])             \n" \
  "vmovdqu       %%ymm9,(%[dp],%[d])             \n" \
  "vextracti32x4 $2,%%zmm9,32(%[dp],%[d])        \n" \
  "lea           (%[dp],%[d],2),%[dp]            \n" \
  "vmovdqu       %%ymm10,(%[dp])                 \n" \
  "vextracti32x4 $2,%%zmm10,32(%[dp])            \n" \
  "vmovdqu       %%ymm11,(%[dp],%[d])            \n" \
  "vextracti32x4 $2,%%zmm11,32(%[dp],%[d])       \n" \
  "lea           (%[dp],%[d],2),%[dp]            \n" \
  "vmovdqu       %%ymm12,(%[dp])                 \n" \
  "vextracti32x4 $2,%%zmm12,32(%[dp])            \n" \
  "vmovdqu       %%ymm13,(%[dp],%[d])            \n" \
  "vextracti32x4 $2,%%zmm13,32(%[dp],%[d])       \n" \
  "lea           (%[dp],%[d],2),%[dp]            \n" \
  "vmovdqu       %%ymm14,(%[dp])                 \n" \
  "vextracti32x4 $2,%%zmm14,32(%[dp])            \n" \
  "vmovdqu       %%ymm15,(%[dp],%[d])            \n" \
  "vextracti32x4 $2,%%zmm15,32(%[dp],%[d])       \n" \
  "lea           (%[dp],%[d],2),%[dp]            \n"
#endif

#if defined(HAS_TRANSPOSEWXH_24_AVX512BW)
alignas(64) static const uint64_t kPermqExp24To32_AVX512BW[8] = {0, 1, 1, 2,
                                                                 3, 4, 4, 5};
alignas(64) static const uint8_t kShufExp24To32_AVX512BW[32] = {
    0, 1, 2, 0x80, 3, 4, 5, 0x80, 6,  7,  8,  0x80, 9,  10, 11, 0x80,
    4, 5, 6, 0x80, 7, 8, 9, 0x80, 10, 11, 12, 0x80, 13, 14, 15, 0x80};
alignas(64) static const uint8_t kShufPack32To24_AVX512BW[16] = {
    0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 0x80, 0x80, 0x80, 0x80};
alignas(64) static const uint32_t kPermdPack32To24_AVX512BW[16] = {
    0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 3, 7, 11, 15};

#define EXPAND_16ROWS_AVX512BW                  \
  "vpermq   %%zmm0,%%zmm28,%%zmm0           \n" \
  "vpshufb  %%zmm29,%%zmm0,%%zmm0           \n" \
  "vpermq   %%zmm1,%%zmm28,%%zmm1           \n" \
  "vpshufb  %%zmm29,%%zmm1,%%zmm1           \n" \
  "vpermq   %%zmm2,%%zmm28,%%zmm2           \n" \
  "vpshufb  %%zmm29,%%zmm2,%%zmm2           \n" \
  "vpermq   %%zmm3,%%zmm28,%%zmm3           \n" \
  "vpshufb  %%zmm29,%%zmm3,%%zmm3           \n" \
  "vpermq   %%zmm4,%%zmm28,%%zmm4           \n" \
  "vpshufb  %%zmm29,%%zmm4,%%zmm4           \n" \
  "vpermq   %%zmm5,%%zmm28,%%zmm5           \n" \
  "vpshufb  %%zmm29,%%zmm5,%%zmm5           \n" \
  "vpermq   %%zmm6,%%zmm28,%%zmm6           \n" \
  "vpshufb  %%zmm29,%%zmm6,%%zmm6           \n" \
  "vpermq   %%zmm7,%%zmm28,%%zmm7           \n" \
  "vpshufb  %%zmm29,%%zmm7,%%zmm7           \n" \
  "vpermq   %%zmm8,%%zmm28,%%zmm8           \n" \
  "vpshufb  %%zmm29,%%zmm8,%%zmm8           \n" \
  "vpermq   %%zmm9,%%zmm28,%%zmm9           \n" \
  "vpshufb  %%zmm29,%%zmm9,%%zmm9           \n" \
  "vpermq   %%zmm10,%%zmm28,%%zmm10         \n" \
  "vpshufb  %%zmm29,%%zmm10,%%zmm10         \n" \
  "vpermq   %%zmm11,%%zmm28,%%zmm11         \n" \
  "vpshufb  %%zmm29,%%zmm11,%%zmm11         \n" \
  "vpermq   %%zmm12,%%zmm28,%%zmm12         \n" \
  "vpshufb  %%zmm29,%%zmm12,%%zmm12         \n" \
  "vpermq   %%zmm13,%%zmm28,%%zmm13         \n" \
  "vpshufb  %%zmm29,%%zmm13,%%zmm13         \n" \
  "vpermq   %%zmm14,%%zmm28,%%zmm14         \n" \
  "vpshufb  %%zmm29,%%zmm14,%%zmm14         \n" \
  "vpermq   %%zmm15,%%zmm28,%%zmm15         \n" \
  "vpshufb  %%zmm29,%%zmm15,%%zmm15         \n"

#define PACK_16ROWS_AVX512BW                    \
  "vpshufb  %%zmm30,%%zmm0,%%zmm0           \n" \
  "vpermd   %%zmm0,%%zmm31,%%zmm0           \n" \
  "vpshufb  %%zmm30,%%zmm1,%%zmm1           \n" \
  "vpermd   %%zmm1,%%zmm31,%%zmm1           \n" \
  "vpshufb  %%zmm30,%%zmm2,%%zmm2           \n" \
  "vpermd   %%zmm2,%%zmm31,%%zmm2           \n" \
  "vpshufb  %%zmm30,%%zmm3,%%zmm3           \n" \
  "vpermd   %%zmm3,%%zmm31,%%zmm3           \n" \
  "vpshufb  %%zmm30,%%zmm4,%%zmm4           \n" \
  "vpermd   %%zmm4,%%zmm31,%%zmm4           \n" \
  "vpshufb  %%zmm30,%%zmm5,%%zmm5           \n" \
  "vpermd   %%zmm5,%%zmm31,%%zmm5           \n" \
  "vpshufb  %%zmm30,%%zmm6,%%zmm6           \n" \
  "vpermd   %%zmm6,%%zmm31,%%zmm6           \n" \
  "vpshufb  %%zmm30,%%zmm7,%%zmm7           \n" \
  "vpermd   %%zmm7,%%zmm31,%%zmm7           \n" \
  "vpshufb  %%zmm30,%%zmm8,%%zmm8           \n" \
  "vpermd   %%zmm8,%%zmm31,%%zmm8           \n" \
  "vpshufb  %%zmm30,%%zmm9,%%zmm9           \n" \
  "vpermd   %%zmm9,%%zmm31,%%zmm9           \n" \
  "vpshufb  %%zmm30,%%zmm10,%%zmm10         \n" \
  "vpermd   %%zmm10,%%zmm31,%%zmm10         \n" \
  "vpshufb  %%zmm30,%%zmm11,%%zmm11         \n" \
  "vpermd   %%zmm11,%%zmm31,%%zmm11         \n" \
  "vpshufb  %%zmm30,%%zmm12,%%zmm12         \n" \
  "vpermd   %%zmm12,%%zmm31,%%zmm12         \n" \
  "vpshufb  %%zmm30,%%zmm13,%%zmm13         \n" \
  "vpermd   %%zmm13,%%zmm31,%%zmm13         \n" \
  "vpshufb  %%zmm30,%%zmm14,%%zmm14         \n" \
  "vpermd   %%zmm14,%%zmm31,%%zmm14         \n" \
  "vpshufb  %%zmm30,%%zmm15,%%zmm15         \n" \
  "vpermd   %%zmm15,%%zmm31,%%zmm15         \n"

LIBYUV_TARGET_AVX512BW
static void TransposeTilePartial_24_AVX512BW(const uint8_t* sp,
                                             ptrdiff_t s,
                                             uint8_t* dp,
                                             ptrdiff_t d,
                                             int bw,
                                             int bh) {
  const uint64_t load_mask = (1ULL << (bw * 3)) - 1ULL;
  const uint64_t store_mask = (1ULL << (bh * 3)) - 1ULL;
  const uint8_t* t;
  asm volatile(
      "kmovq           %[lmask], %%k1               \n"
      "kmovq           %[smask], %%k2               \n"
      "vmovdqu64       %[pq], %%zmm28               \n"
      "vbroadcasti64x4 %[sexp], %%zmm29             \n"
      "vbroadcasti32x4 %[spack], %%zmm30            \n"
      "vmovdqu32       %[pd], %%zmm31               \n"
      LOAD_PARTIAL_16ROWS_AVX512("1f")
      "1:                                           \n"
      EXPAND_16ROWS_AVX512BW
      TRANSPOSE16X16_32_AVX512
      PACK_16ROWS_AVX512BW
      STORE_PARTIAL_16ROWS_AVX512("2f")
      "2:                                           \n"
      "vzeroupper                                   \n"
      : [dp] "+r"(dp), [t] "=&r"(t)
      : [sp] "r"(sp), [s] "r"(s), [d] "r"(d), [bw] "r"(bw), [bh] "r"(bh),
        [lmask] "r"(load_mask), [smask] "r"(store_mask),
        [pq] "m"(kPermqExp24To32_AVX512BW),
        [sexp] "m"(kShufExp24To32_AVX512BW),
        [spack] "m"(kShufPack32To24_AVX512BW),
        [pd] "m"(kPermdPack32To24_AVX512BW)
      : "memory", "cc", "k1", "k2",
        "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
        "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
        "xmm16", "xmm17", "xmm18", "xmm19", "xmm20", "xmm21", "xmm22", "xmm23",
        "xmm28", "xmm29", "xmm30", "xmm31");
}

LIBYUV_TARGET_AVX512BW
void TransposeWxH_24_AVX512BW(const uint8_t* src,
                              int src_stride,
                              uint8_t* dst,
                              int dst_stride,
                              int width,
                              int height) {
  const ptrdiff_t s = src_stride;
  const ptrdiff_t d = dst_stride;
  const int w16 = width & ~15;
  const int rem_w = width & 15;

  while (height >= 16) {
    if (w16 > 0) {
      const uint8_t* sp = src;
      uint8_t* dp = dst;
      int cnt = w16;
      const uint8_t* t;
      asm volatile(
          "movl            $0x0fff, %%eax               \n"
          "kmovw           %%eax, %%k1                  \n"
          "vmovdqu64       %[pq], %%zmm28               \n"
          "vbroadcasti64x4 %[sexp], %%zmm29             \n"
          "vbroadcasti32x4 %[spack], %%zmm30            \n"
          "vmovdqu32       %[pd], %%zmm31               \n"
          "1:                                           \n"
          "vmovdqu32 (%[sp]), %%zmm0%{%%k1%}%{z%}       \n"
          "vmovdqu32 (%[sp],%[s]), %%zmm1%{%%k1%}%{z%}  \n"
          "lea       (%[sp],%[s],2), %[t]               \n"
          "vmovdqu32 (%[t]), %%zmm2%{%%k1%}%{z%}        \n"
          "vmovdqu32 (%[t],%[s]), %%zmm3%{%%k1%}%{z%}   \n"
          "lea       (%[t],%[s],2), %[t]                \n"
          "vmovdqu32 (%[t]), %%zmm4%{%%k1%}%{z%}        \n"
          "vmovdqu32 (%[t],%[s]), %%zmm5%{%%k1%}%{z%}   \n"
          "lea       (%[t],%[s],2), %[t]                \n"
          "vmovdqu32 (%[t]), %%zmm6%{%%k1%}%{z%}        \n"
          "vmovdqu32 (%[t],%[s]), %%zmm7%{%%k1%}%{z%}   \n"
          "lea       (%[t],%[s],2), %[t]                \n"
          "vmovdqu32 (%[t]), %%zmm8%{%%k1%}%{z%}        \n"
          "vmovdqu32 (%[t],%[s]), %%zmm9%{%%k1%}%{z%}   \n"
          "lea       (%[t],%[s],2), %[t]                \n"
          "vmovdqu32 (%[t]), %%zmm10%{%%k1%}%{z%}       \n"
          "vmovdqu32 (%[t],%[s]), %%zmm11%{%%k1%}%{z%}  \n"
          "lea       (%[t],%[s],2), %[t]                \n"
          "vmovdqu32 (%[t]), %%zmm12%{%%k1%}%{z%}       \n"
          "vmovdqu32 (%[t],%[s]), %%zmm13%{%%k1%}%{z%}  \n"
          "lea       (%[t],%[s],2), %[t]                \n"
          "vmovdqu32 (%[t]), %%zmm14%{%%k1%}%{z%}       \n"
          "vmovdqu32 (%[t],%[s]), %%zmm15%{%%k1%}%{z%}  \n"
          "addq      $48, %[sp]                         "
          "\n" EXPAND_16ROWS_AVX512BW TRANSPOSE16X16_32_AVX512
              PACK_16ROWS_AVX512BW STORE_16ROWS_48B_SPLIT_AVX512
          "subl      $16, %[cnt]                        \n"
          "jg        1b                                 \n"
          "vzeroupper                                   \n"
          : [sp] "+r"(sp), [dp] "+r"(dp), [cnt] "+r"(cnt), [t] "=&r"(t)
          : [s] "r"(s), [d] "r"(d), [pq] "m"(kPermqExp24To32_AVX512BW),
            [sexp] "m"(kShufExp24To32_AVX512BW),
            [spack] "m"(kShufPack32To24_AVX512BW),
            [pd] "m"(kPermdPack32To24_AVX512BW)
          : "memory", "cc", "rax", "k1", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4",
            "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
            "xmm13", "xmm14", "xmm15", "xmm16", "xmm17", "xmm18", "xmm19",
            "xmm20", "xmm21", "xmm22", "xmm23", "xmm28", "xmm29", "xmm30",
            "xmm31");
    }
    if (rem_w > 0) {
      TransposeTilePartial_24_AVX512BW(src + (ptrdiff_t)w16 * 3, s,
                                       dst + (ptrdiff_t)w16 * d, d, rem_w, 16);
    }
    src += 16 * s;
    dst += 48;
    height -= 16;
  }

  if (height > 0) {
    for (int x = 0; x < width; x += 16) {
      int bw = width - x;
      if (bw > 16) {
        bw = 16;
      }
      TransposeTilePartial_24_AVX512BW(src + (ptrdiff_t)x * 3, s,
                                       dst + (ptrdiff_t)x * d, d, bw, height);
    }
  }
}
#undef EXPAND_16ROWS_AVX512BW
#undef PACK_16ROWS_AVX512BW
#endif  // defined(HAS_TRANSPOSEWXH_24_AVX512BW)

#if defined(HAS_TRANSPOSEWXH_24_AVX512VBMI) || \
    defined(HAS_TRANSPOSEWXH_24_ACEV1)
alignas(64) static const uint8_t kPermExp24To32_AVX512VBMI[64] = {
    0,  1,  2,  0, 3,  4,  5,  0, 6,  7,  8,  0, 9,  10, 11, 0,
    12, 13, 14, 0, 15, 16, 17, 0, 18, 19, 20, 0, 21, 22, 23, 0,
    24, 25, 26, 0, 27, 28, 29, 0, 30, 31, 32, 0, 33, 34, 35, 0,
    36, 37, 38, 0, 39, 40, 41, 0, 42, 43, 44, 0, 45, 46, 47, 0};

alignas(64) static const uint8_t kPermPack32To24_AVX512VBMI[64] = {
    0,  1,  2,  4,  5,  6,  8,  9,  10, 12, 13, 14, 16, 17, 18, 20,
    21, 22, 24, 25, 26, 28, 29, 30, 32, 33, 34, 36, 37, 38, 40, 41,
    42, 44, 45, 46, 48, 49, 50, 52, 53, 54, 56, 57, 58, 60, 61, 62,
    0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0};
#endif

#if defined(HAS_TRANSPOSEWXH_24_AVX512VBMI)
#define VPERMB_16ROWS(IDXREG) \
  "vpermb %%zmm0," IDXREG     \
  ",%%zmm0          \n"       \
  "vpermb %%zmm1," IDXREG     \
  ",%%zmm1          \n"       \
  "vpermb %%zmm2," IDXREG     \
  ",%%zmm2          \n"       \
  "vpermb %%zmm3," IDXREG     \
  ",%%zmm3          \n"       \
  "vpermb %%zmm4," IDXREG     \
  ",%%zmm4          \n"       \
  "vpermb %%zmm5," IDXREG     \
  ",%%zmm5          \n"       \
  "vpermb %%zmm6," IDXREG     \
  ",%%zmm6          \n"       \
  "vpermb %%zmm7," IDXREG     \
  ",%%zmm7          \n"       \
  "vpermb %%zmm8," IDXREG     \
  ",%%zmm8          \n"       \
  "vpermb %%zmm9," IDXREG     \
  ",%%zmm9          \n"       \
  "vpermb %%zmm10," IDXREG    \
  ",%%zmm10        \n"        \
  "vpermb %%zmm11," IDXREG    \
  ",%%zmm11        \n"        \
  "vpermb %%zmm12," IDXREG    \
  ",%%zmm12        \n"        \
  "vpermb %%zmm13," IDXREG    \
  ",%%zmm13        \n"        \
  "vpermb %%zmm14," IDXREG    \
  ",%%zmm14        \n"        \
  "vpermb %%zmm15," IDXREG ",%%zmm15        \n"

LIBYUV_TARGET_AVX512VBMI
static void TransposeTilePartial_24_AVX512VBMI(const uint8_t* sp,
                                               ptrdiff_t s,
                                               uint8_t* dp,
                                               ptrdiff_t d,
                                               int bw,
                                               int bh) {
  const uint64_t load_mask = (1ULL << (bw * 3)) - 1ULL;
  const uint64_t store_mask = (1ULL << (bh * 3)) - 1ULL;
  const uint8_t* t;
  asm volatile(
      "kmovq      %[lmask], %%k1                    \n"
      "kmovq      %[smask], %%k2                    \n"
      "vmovdqu8   %[exp], %%zmm30                   \n"
      "vmovdqu8   %[pack], %%zmm31                  \n"
      LOAD_PARTIAL_16ROWS_AVX512("1f")
      "1:                                           \n"
      VPERMB_16ROWS("%%zmm30")
      TRANSPOSE16X16_32_AVX512
      VPERMB_16ROWS("%%zmm31")
      STORE_PARTIAL_16ROWS_AVX512("2f")
      "2:                                           \n"
      "vzeroupper                                   \n"
      : [dp] "+r"(dp), [t] "=&r"(t)
      : [sp] "r"(sp), [s] "r"(s), [d] "r"(d), [bw] "r"(bw), [bh] "r"(bh),
        [lmask] "r"(load_mask), [smask] "r"(store_mask),
        [exp] "m"(kPermExp24To32_AVX512VBMI),
        [pack] "m"(kPermPack32To24_AVX512VBMI)
      : "memory", "cc", "k1", "k2",
        "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
        "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
        "xmm16", "xmm17", "xmm18", "xmm19", "xmm20", "xmm21", "xmm22", "xmm23",
        "xmm30", "xmm31");
}

LIBYUV_TARGET_AVX512VBMI
void TransposeWxH_24_AVX512VBMI(const uint8_t* src,
                                int src_stride,
                                uint8_t* dst,
                                int dst_stride,
                                int width,
                                int height) {
  const ptrdiff_t s = src_stride;
  const ptrdiff_t d = dst_stride;
  const int w16 = width & ~15;
  const int rem_w = width & 15;

  while (height >= 16) {
    if (w16 > 0) {
      const uint8_t* sp = src;
      uint8_t* dp = dst;
      int cnt = w16;
      const uint8_t* t;
      asm volatile(
          "movl      $0x0fff, %%eax                     \n"
          "kmovw     %%eax, %%k1                        \n"
          "vmovdqu8  %[exp], %%zmm30                    \n"
          "vmovdqu8  %[pack], %%zmm31                   \n"
          "1:                                           \n"
          "vmovdqu32 (%[sp]), %%zmm0%{%%k1%}%{z%}       \n"
          "vmovdqu32 (%[sp],%[s]), %%zmm1%{%%k1%}%{z%}  \n"
          "lea       (%[sp],%[s],2), %[t]               \n"
          "vmovdqu32 (%[t]), %%zmm2%{%%k1%}%{z%}        \n"
          "vmovdqu32 (%[t],%[s]), %%zmm3%{%%k1%}%{z%}   \n"
          "lea       (%[t],%[s],2), %[t]                \n"
          "vmovdqu32 (%[t]), %%zmm4%{%%k1%}%{z%}        \n"
          "vmovdqu32 (%[t],%[s]), %%zmm5%{%%k1%}%{z%}   \n"
          "lea       (%[t],%[s],2), %[t]                \n"
          "vmovdqu32 (%[t]), %%zmm6%{%%k1%}%{z%}        \n"
          "vmovdqu32 (%[t],%[s]), %%zmm7%{%%k1%}%{z%}   \n"
          "lea       (%[t],%[s],2), %[t]                \n"
          "vmovdqu32 (%[t]), %%zmm8%{%%k1%}%{z%}        \n"
          "vmovdqu32 (%[t],%[s]), %%zmm9%{%%k1%}%{z%}   \n"
          "lea       (%[t],%[s],2), %[t]                \n"
          "vmovdqu32 (%[t]), %%zmm10%{%%k1%}%{z%}       \n"
          "vmovdqu32 (%[t],%[s]), %%zmm11%{%%k1%}%{z%}  \n"
          "lea       (%[t],%[s],2), %[t]                \n"
          "vmovdqu32 (%[t]), %%zmm12%{%%k1%}%{z%}       \n"
          "vmovdqu32 (%[t],%[s]), %%zmm13%{%%k1%}%{z%}  \n"
          "lea       (%[t],%[s],2), %[t]                \n"
          "vmovdqu32 (%[t]), %%zmm14%{%%k1%}%{z%}       \n"
          "vmovdqu32 (%[t],%[s]), %%zmm15%{%%k1%}%{z%}  \n"
          "addq      $48, %[sp]                         \n" VPERMB_16ROWS(
              "%%zmm30") TRANSPOSE16X16_32_AVX512 VPERMB_16ROWS("%%zmm31")
              STORE_16ROWS_48B_SPLIT_AVX512
          "subl      $16, %[cnt]                        \n"
          "jg        1b                                 \n"
          "vzeroupper                                   \n"
          : [sp] "+r"(sp), [dp] "+r"(dp), [cnt] "+r"(cnt), [t] "=&r"(t)
          : [s] "r"(s), [d] "r"(d), [exp] "m"(kPermExp24To32_AVX512VBMI),
            [pack] "m"(kPermPack32To24_AVX512VBMI)
          : "memory", "cc", "rax", "k1", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4",
            "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
            "xmm13", "xmm14", "xmm15", "xmm16", "xmm17", "xmm18", "xmm19",
            "xmm20", "xmm21", "xmm22", "xmm23", "xmm30", "xmm31");
    }
    if (rem_w > 0) {
      TransposeTilePartial_24_AVX512VBMI(
          src + (ptrdiff_t)w16 * 3, s, dst + (ptrdiff_t)w16 * d, d, rem_w, 16);
    }
    src += 16 * s;
    dst += 48;
    height -= 16;
  }

  if (height > 0) {
    for (int x = 0; x < width; x += 16) {
      int bw = width - x;
      if (bw > 16) {
        bw = 16;
      }
      TransposeTilePartial_24_AVX512VBMI(src + (ptrdiff_t)x * 3, s,
                                         dst + (ptrdiff_t)x * d, d, bw, height);
    }
  }
}
#undef VPERMB_16ROWS
#endif  // defined(HAS_TRANSPOSEWXH_24_AVX512VBMI)

#if defined(HAS_TRANSPOSEWXH_24_AVX512BW) ||   \
    defined(HAS_TRANSPOSEWXH_24_AVX512VBMI) || \
    defined(HAS_TRANSPOSEWXH_24_ACEV1)
#undef TRANSPOSE16X16_32_AVX512
#undef LOAD_PARTIAL_16ROWS_AVX512
#undef STORE_PARTIAL_16ROWS_AVX512
#undef STORE_16ROWS_48B_SPLIT_AVX512
#endif

#if defined(HAS_TRANSPOSEWXH_24_ACEV1)
// Transpose arbitrary WxH 24-bit RGB plane using ACEv1 Palette 2 16x16 dword
// tile (tmm0) with vpermb 24<->32 conversion (avoiding slow vpcompressb).
LIBYUV_TARGET_ACEV1
void TransposeWxH_24_ACEV1(const uint8_t* src,
                           int src_stride,
                           uint8_t* dst,
                           int dst_stride,
                           int width,
                           int height) {
  if (width <= 0 || height <= 0) {
    return;
  }
  const uint8_t* src2;
  const uint8_t* src3;
  uint8_t* dst2;
  int w;
  int cnt;
  uint64_t mask;
  asm volatile(
      "ldtilecfg %[tilecfg]                             \n"
      "vmovdqu8  %[exp], %%zmm1                         \n"
      "vmovdqu8  %[pack], %%zmm2                        \n"

      // Process up to 16 rows per iteration of the outer loop.
      "1:                                               \n"
      "movl      $16, %k[cnt]                           \n"
      "cmpl      $16, %k[height]                        \n"
      "cmovlel   %k[height], %k[cnt]                    \n"
      "leal      (%k[cnt],%k[cnt],2), %%eax             \n"
      "movq      $-1, %[mask]                           \n"
      "bzhiq     %%rax, %[mask], %[mask]                \n"
      "kmovq     %[mask], %%k2                          \n"
      "movq      %[src], %[src2]                        \n"
      "movq      %[dst], %[dst2]                        \n"
      "movl      %[width], %k[w]                        \n"

      // Process up to 16 columns per iteration of the inner loop.
      "2:                                               \n"
      "movl      $16, %%eax                             \n"
      "cmpl      $16, %k[w]                             \n"
      "cmovlel   %k[w], %%eax                           \n"
      "leal      (%%eax,%%eax,2), %%eax                 \n"
      "movq      $-1, %[mask]                           \n"
      "bzhiq     %%rax, %[mask], %[mask]                \n"
      "kmovq     %[mask], %%k1                          \n"
      "movq      %[src2], %[src3]                       \n"

      // Load H <= 16 rows (up to 48 bytes each), expand 24->32 via vpermb,
      // and insert into TMM0 columns.
      "movl      $16, %k[cnt]                           \n"
      "cmpl      $16, %k[height]                        \n"
      "cmovlel   %k[height], %k[cnt]                    \n"
      "xorl      %%eax, %%eax                           \n"
      "3:                                               \n"
      "vmovdqu8  (%[src3]), %%zmm0%{%%k1%}%{z%}         \n"
      "vpermb    %%zmm0, %%zmm1, %%zmm0                 \n"
      // tilemovcol %eax, %zmm0, %tmm0
      ".byte     0x62, 0xf2, 0xfd, 0x48, 0x4b, 0xc0     \n"
      "addq      %[src_stride], %[src3]                 \n"
      "incl      %%eax                                  \n"
      "cmpl      %k[cnt], %%eax                         \n"
      "jne       3b                                     \n"

      // Extract W <= 16 rows from TMM0, pack 32->24 via vpermb, and store.
      "movl      $16, %k[cnt]                           \n"
      "cmpl      $16, %k[w]                             \n"
      "cmovlel   %k[w], %k[cnt]                         \n"
      "xorl      %%eax, %%eax                           \n"
      "cmpl      $16, %k[height]                        \n"
      "jl        5f                                     \n"

      // Full-height fast path: unmasked 32B ymm + 16B xmm stores (48 bytes).
      "4:                                               \n"
      // tilemovrow %eax, %tmm0, %zmm0
      ".byte     0x62, 0xf2, 0x7d, 0x48, 0x4a, 0xc0     \n"
      "vpermb    %%zmm0, %%zmm2, %%zmm0                 \n"
      "vmovdqu   %%ymm0, (%[dst2])                      \n"
      "vextracti32x4 $2, %%zmm0, 32(%[dst2])            \n"
      "addq      %[dst_stride], %[dst2]                 \n"
      "incl      %%eax                                  \n"
      "cmpl      %k[cnt], %%eax                         \n"
      "jne       4b                                     \n"
      "jmp       6f                                     \n"

      // Tail-height path: byte-masked store with k2 (bh * 3 bytes).
      "5:                                               \n"
      // tilemovrow %eax, %tmm0, %zmm0
      ".byte     0x62, 0xf2, 0x7d, 0x48, 0x4a, 0xc0     \n"
      "vpermb    %%zmm0, %%zmm2, %%zmm0                 \n"
      "vmovdqu8  %%zmm0, (%[dst2])%{%%k2%}              \n"
      "addq      %[dst_stride], %[dst2]                 \n"
      "incl      %%eax                                  \n"
      "cmpl      %k[cnt], %%eax                         \n"
      "jne       5b                                     \n"

      "6:                                               \n"
      "addq      $48, %[src2]                           \n"
      "subl      $16, %k[w]                             \n"
      "jg        2b                                     \n"

      "movq      %[src_stride], %%rax                   \n"
      "salq      $4, %%rax                              \n"
      "addq      %%rax, %[src]                          \n"
      "addq      $48, %[dst]                            \n"
      "subl      $16, %k[height]                        \n"
      "jg        1b                                     \n"

      "tilerelease                                      \n"
      "vzeroupper                                       \n"
      : [src] "+r"(src),                          // %[src]
        [dst] "+r"(dst),                          // %[dst]
        [height] "+r"(height),                    // %[height]
        [src2] "=&r"(src2),                       // %[src2]
        [src3] "=&r"(src3),                       // %[src3]
        [dst2] "=&r"(dst2),                       // %[dst2]
        [w] "=&r"(w),                             // %[w]
        [cnt] "=&r"(cnt),                         // %[cnt]
        [mask] "=&r"(mask)                        // %[mask]
      : [src_stride] "r"((ptrdiff_t)src_stride),  // %[src_stride]
        [dst_stride] "r"((ptrdiff_t)dst_stride),  // %[dst_stride]
        [width] "rm"(width),                      // %[width]
        [tilecfg] "m"(kTileCfgPalette2),          // %[tilecfg]
        [exp] "m"(kPermExp24To32_AVX512VBMI),     // %[exp]
        [pack] "m"(kPermPack32To24_AVX512VBMI)    // %[pack]
      : "memory", "cc", "rax", "k1", "k2", "xmm0", "xmm1", "xmm2"
#if defined(__clang__)
        ,
        "tmm0"
#endif
  );
}
#endif  // defined(HAS_TRANSPOSEWXH_24_ACEV1)

#endif  // !defined(LIBYUV_DISABLE_X86) && (defined(__x86_64__) ||
        // defined(__i386__)) && !defined(LIBYUV_ENABLE_ROWWIN)

#ifdef __cplusplus
}  // extern "C"
}  // namespace libyuv
#endif
