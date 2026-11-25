/*
 *  Copyright 2026 The LibYuv Project Authors. All rights reserved.
 *
 *  Use of this source code is governed by a BSD-style license
 *  that can be found in the LICENSE file in the root of the source
 *  tree. An additional intellectual property rights grant can be found
 *  in the file PATENTS. All contributing project authors may
 *  be found in the AUTHORS file in the root of the source tree.
 */

#include "libyuv/rotate_rgb.h"

#include <assert.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>

#include "libyuv/convert_argb.h"
#include "libyuv/convert_from_argb.h"
#include "libyuv/cpu_id.h"
#include "libyuv/planar_functions.h"
#include "libyuv/rotate.h"
#include "libyuv/rotate_argb.h"
#include "libyuv/rotate_row.h"
#include "libyuv/row.h"

#ifdef __cplusplus
namespace libyuv {
extern "C" {
#endif

#if defined(HAS_RGB24TOARGBROW_SSSE3) && defined(HAS_ARGBTORGB24ROW_SSSE3)
// Portable stack-tiled fallback for CPUs that have SIMD RGB24<->ARGB row
// functions (such as SSSE3) without a dedicated fused 24-bit transpose kernel.
// Uses two 32x32x4 = 4 KB tiles on the stack (zero heap allocation).
static void TransposeWxH_24_Tiled(const uint8_t* src,
                                  int src_stride,
                                  uint8_t* dst,
                                  int dst_stride,
                                  int width,
                                  int height) {
  const int kTile = 32;
  const int kTileStride = kTile * 4;
  SIMD_ALIGNED(uint8_t tile_src[32 * 32 * 4]);
  SIMD_ALIGNED(uint8_t tile_dst[32 * 32 * 4]);
  const ptrdiff_t s = src_stride;
  const ptrdiff_t d = dst_stride;
  int y;
  for (y = 0; y < height; y += kTile) {
    int bh = height - y;
    int x;
    if (bh > kTile) {
      bh = kTile;
    }
    for (x = 0; x < width; x += kTile) {
      int bw = width - x;
      if (bw > kTile) {
        bw = kTile;
      }
      RGB24ToARGB(src + (ptrdiff_t)y * s + x * 3, src_stride, tile_src,
                  kTileStride, bw, bh);
      // ARGBRotate(kRotate90) flips its source vertically before calling
      // ARGBTranspose; pre-flipping tile_src yields an exact ARGB transpose.
      ARGBRotate(tile_src + (ptrdiff_t)(bh - 1) * kTileStride, -kTileStride,
                 tile_dst, kTileStride, bw, bh, kRotate90);
      ARGBToRGB24(tile_dst, kTileStride, dst + (ptrdiff_t)x * d + y * 3,
                  dst_stride, bh, bw);
    }
  }
}
#endif  // defined(HAS_RGB24TOARGBROW_SSSE3) &&
        // defined(HAS_ARGBTORGB24ROW_SSSE3)

static int RGBTranspose(const uint8_t* src_rgb,
                        int src_stride_rgb,
                        uint8_t* dst_rgb,
                        int dst_stride_rgb,
                        int width,
                        int height) {
  void (*TransposeWxH_24)(const uint8_t* src, int src_stride, uint8_t* dst,
                          int dst_stride, int width, int height) =
      TransposeWxH_24_C;
#if defined(HAS_RGB24TOARGBROW_SSSE3) && defined(HAS_ARGBTORGB24ROW_SSSE3)
  if (TestCpuFlag(kCpuHasSSSE3)) {
    TransposeWxH_24 = TransposeWxH_24_Tiled;
  }
#endif
#if defined(HAS_TRANSPOSEWXH_24_AVX2)
  if (TestCpuFlag(kCpuHasAVX2)) {
    TransposeWxH_24 = TransposeWxH_24_AVX2;
  }
#endif
#if defined(HAS_TRANSPOSEWXH_24_AVX512BW)
  if (TestCpuFlag(kCpuHasAVX512BW)) {
    TransposeWxH_24 = TransposeWxH_24_AVX512BW;
  }
#endif
#if defined(HAS_TRANSPOSEWXH_24_AVX512VBMI)
  if (TestCpuFlag(kCpuHasAVX512VBMI)) {
    TransposeWxH_24 = TransposeWxH_24_AVX512VBMI;
  }
#endif
#if defined(HAS_TRANSPOSEWXH_24_ACEV1)
  if (TestCpuFlag(kCpuHasACEV1) && TestCpuFlag(kCpuHasAVX512VBMI)) {
    TransposeWxH_24 = TransposeWxH_24_ACEV1;
  }
#endif
#if defined(HAS_TRANSPOSEWXH_24_NEON)
  if (TestCpuFlag(kCpuHasNEON)) {
    TransposeWxH_24 = TransposeWxH_24_NEON;
  }
#endif
#if defined(HAS_TRANSPOSEWXH_24_SME)
  if (TestCpuFlag(kCpuHasSME)) {
    TransposeWxH_24 = TransposeWxH_24_SME;
  }
#endif
#if defined(HAS_TRANSPOSEWXH_24_RVV)
  if (TestCpuFlag(kCpuHasRVV)) {
    TransposeWxH_24 = TransposeWxH_24_RVV;
  }
#endif
#if defined(HAS_TRANSPOSEWXH_24_HVX)
  if (TestCpuFlag(kCpuHasHVX)) {
    TransposeWxH_24 = TransposeWxH_24_HVX;
  }
#endif
#if defined(HAS_TRANSPOSEWXH_24_LSX)
  if (TestCpuFlag(kCpuHasLSX)) {
    TransposeWxH_24 = TransposeWxH_24_LSX;
  }
#endif
#if defined(HAS_TRANSPOSEWXH_24_LASX)
  if (TestCpuFlag(kCpuHasLASX)) {
    TransposeWxH_24 = TransposeWxH_24_LASX;
  }
#endif
#if defined(HAS_TRANSPOSEWXH_24_WASMSIMD)
  if (TestCpuFlag(kCpuHasWASMSIMD)) {
    TransposeWxH_24 = TransposeWxH_24_WASMSIMD;
  }
#endif

  TransposeWxH_24(src_rgb, src_stride_rgb, dst_rgb, dst_stride_rgb, width,
                  height);
  return 0;
}

static int RGBRotate90(const uint8_t* src_rgb,
                       int src_stride_rgb,
                       uint8_t* dst_rgb,
                       int dst_stride_rgb,
                       int width,
                       int height) {
  // Rotate by 90 is a transpose with the source read from bottom to top.
  src_rgb += (ptrdiff_t)src_stride_rgb * (height - 1);
  src_stride_rgb = -src_stride_rgb;
  return RGBTranspose(src_rgb, src_stride_rgb, dst_rgb, dst_stride_rgb, width,
                      height);
}

static int RGBRotate270(const uint8_t* src_rgb,
                        int src_stride_rgb,
                        uint8_t* dst_rgb,
                        int dst_stride_rgb,
                        int width,
                        int height) {
  // Rotate by 270 is a transpose with the destination written bottom to top.
  dst_rgb += (ptrdiff_t)dst_stride_rgb * (width - 1);
  dst_stride_rgb = -dst_stride_rgb;
  return RGBTranspose(src_rgb, src_stride_rgb, dst_rgb, dst_stride_rgb, width,
                      height);
}

static void (*SelectRGB24MirrorRow(int width))(const uint8_t*, uint8_t*, int) {
  void (*RGB24MirrorRow)(const uint8_t* src, uint8_t* dst, int width) =
      RGB24MirrorRow_C;
#if defined(HAS_RGB24MIRRORROW_NEON)
  if (TestCpuFlag(kCpuHasNEON)) {
    RGB24MirrorRow = RGB24MirrorRow_Any_NEON;
    if (IS_ALIGNED(width, 16)) {
      RGB24MirrorRow = RGB24MirrorRow_NEON;
    }
  }
#endif
#if defined(HAS_RGB24MIRRORROW_SVE2)
  if (TestCpuFlag(kCpuHasSVE2)) {
    RGB24MirrorRow = RGB24MirrorRow_SVE2;
  }
#endif
#if defined(HAS_RGB24MIRRORROW_SME)
  if (TestCpuFlag(kCpuHasSME)) {
    RGB24MirrorRow = RGB24MirrorRow_SME;
  }
#endif
#if defined(HAS_RGB24MIRRORROW_SSSE3)
  if (TestCpuFlag(kCpuHasSSSE3)) {
    RGB24MirrorRow = RGB24MirrorRow_Any_SSSE3;
    if (IS_ALIGNED(width, 16)) {
      RGB24MirrorRow = RGB24MirrorRow_SSSE3;
    }
  }
#endif
#if defined(HAS_RGB24MIRRORROW_AVX2)
  if (TestCpuFlag(kCpuHasAVX2)) {
    RGB24MirrorRow = RGB24MirrorRow_Any_AVX2;
    if (IS_ALIGNED(width, 32)) {
      RGB24MirrorRow = RGB24MirrorRow_AVX2;
    }
  }
#endif
#if defined(HAS_RGB24MIRRORROW_AVX512VBMI)
  if (TestCpuFlag(kCpuHasAVX512VBMI)) {
    RGB24MirrorRow = RGB24MirrorRow_AVX512VBMI;
  }
#endif
#if defined(HAS_RGB24MIRRORROW_WASMSIMD)
  if (TestCpuFlag(kCpuHasWASMSIMD)) {
    RGB24MirrorRow = RGB24MirrorRow_Any_WASMSIMD;
    if (IS_ALIGNED(width, 16)) {
      RGB24MirrorRow = RGB24MirrorRow_WASMSIMD;
    }
  }
#endif
#if defined(HAS_RGB24MIRRORROW_RELAXEDSIMD)
  if (TestCpuFlag(kCpuHasRELAXEDSIMD)) {
    RGB24MirrorRow = RGB24MirrorRow_Any_RELAXEDSIMD;
    if (IS_ALIGNED(width, 16)) {
      RGB24MirrorRow = RGB24MirrorRow_RELAXEDSIMD;
    }
  }
#endif
#if defined(HAS_RGB24MIRRORROW_LSX)
  if (TestCpuFlag(kCpuHasLSX)) {
    RGB24MirrorRow = RGB24MirrorRow_Any_LSX;
    if (IS_ALIGNED(width, 16)) {
      RGB24MirrorRow = RGB24MirrorRow_LSX;
    }
  }
#endif
#if defined(HAS_RGB24MIRRORROW_LASX)
  if (TestCpuFlag(kCpuHasLASX)) {
    RGB24MirrorRow = RGB24MirrorRow_Any_LASX;
    if (IS_ALIGNED(width, 32)) {
      RGB24MirrorRow = RGB24MirrorRow_LASX;
    }
  }
#endif
#if defined(HAS_RGB24MIRRORROW_RVV)
  if (TestCpuFlag(kCpuHasRVV)) {
    RGB24MirrorRow = RGB24MirrorRow_RVV;
  }
#endif
#if defined(HAS_RGB24MIRRORROW_HVX)
  if (TestCpuFlag(kCpuHasHVX)) {
    RGB24MirrorRow = RGB24MirrorRow_HVX;
  }
#endif
  return RGB24MirrorRow;
}

static void (*SelectCopyRow(int width))(const uint8_t*, uint8_t*, int) {
  void (*CopyRow)(const uint8_t* src, uint8_t* dst, int width) = CopyRow_C;
#if defined(HAS_COPYROW_SSE2)
  if (TestCpuFlag(kCpuHasSSE2)) {
    CopyRow = IS_ALIGNED(width, 32) ? CopyRow_SSE2 : CopyRow_Any_SSE2;
  }
#endif
#if defined(HAS_COPYROW_ERMS)
  if (TestCpuFlag(kCpuHasERMS)) {
    CopyRow = CopyRow_ERMS;
  }
#endif
#if defined(HAS_COPYROW_AVX)
  if (TestCpuFlag(kCpuHasAVX)) {
    CopyRow = IS_ALIGNED(width, 64) ? CopyRow_AVX : CopyRow_Any_AVX;
  }
#endif
#if defined(HAS_COPYROW_AVX512BW)
  if (TestCpuFlag(kCpuHasAVX512BW)) {
    CopyRow = CopyRow_AVX512BW;
  }
#endif
#if defined(HAS_COPYROW_NEON)
  if (TestCpuFlag(kCpuHasNEON)) {
    CopyRow = IS_ALIGNED(width, 32) ? CopyRow_NEON : CopyRow_Any_NEON;
  }
#endif
#if defined(HAS_COPYROW_SVE2)
  if (TestCpuFlag(kCpuHasSVE2)) {
    CopyRow = CopyRow_SVE2;
  }
#endif
#if defined(HAS_COPYROW_SME)
  if (TestCpuFlag(kCpuHasSME)) {
    CopyRow = CopyRow_SME;
  }
#endif
#if defined(HAS_COPYROW_RVV)
  if (TestCpuFlag(kCpuHasRVV)) {
    CopyRow = CopyRow_RVV;
  }
#endif
#if defined(HAS_COPYROW_HVX)
  if (TestCpuFlag(kCpuHasHVX)) {
    CopyRow = CopyRow_HVX;
  }
#endif
#if defined(HAS_COPYROW_LSX)
  if (TestCpuFlag(kCpuHasLSX)) {
    CopyRow = IS_ALIGNED(width, 16) ? CopyRow_LSX : CopyRow_Any_LSX;
  }
#endif
#if defined(HAS_COPYROW_LASX)
  if (TestCpuFlag(kCpuHasLASX)) {
    CopyRow = IS_ALIGNED(width, 32) ? CopyRow_LASX : CopyRow_Any_LASX;
  }
#endif
#if defined(HAS_COPYROW_WASMSIMD)
  if (TestCpuFlag(kCpuHasWASMSIMD)) {
    CopyRow = IS_ALIGNED(width, 32) ? CopyRow_WASMSIMD : CopyRow_Any_WASMSIMD;
  }
#endif
  return CopyRow;
}

// Mirror 2 rows at a time through a single temp row buffer so in-place 180
// rotation (src_rgb == dst_rgb) never aliases within a row or across swapped
// top/bottom rows.
static void RGB24Mirror2Rows(const uint8_t* src_top,
                             const uint8_t* src_bot,
                             uint8_t* dst_top,
                             uint8_t* dst_bot,
                             uint8_t* row_buf,
                             int width,
                             void (*RGB24MirrorRow)(const uint8_t*,
                                                    uint8_t*,
                                                    int),
                             void (*CopyRow)(const uint8_t*, uint8_t*, int)) {
  const int row_bytes = width * 3;
  if (src_bot != dst_top) {
    // Distinct top and bottom rows: mirror top into row_buf, mirror bottom
    // directly into dst_top, and copy mirrored top into dst_bot.
    RGB24MirrorRow(src_top, row_buf, width);
    RGB24MirrorRow(src_bot, dst_top, width);
    CopyRow(row_buf, dst_bot, row_bytes);
  } else {
    // Overlapping or same-row fallback.
    CopyRow(src_top, row_buf, row_bytes);
    RGB24MirrorRow(row_buf, dst_top, width);
    if (dst_bot != dst_top) {
      CopyRow(src_bot, row_buf, row_bytes);
      RGB24MirrorRow(row_buf, dst_bot, width);
    }
  }
}

static int RGBRotate180(const uint8_t* src_rgb,
                        int src_stride_rgb,
                        uint8_t* dst_rgb,
                        int dst_stride_rgb,
                        int width,
                        int height,
                        int invert_src) {
  if (!invert_src && src_rgb != dst_rgb) {
    // Out-of-place fast path: vertical flip + horizontal mirror directly.
    return RGB24Mirror(src_rgb, src_stride_rgb, dst_rgb, dst_stride_rgb, width,
                       -height);
  }
  if (invert_src && src_rgb != dst_rgb) {
    // Out-of-place vertical flip + 180 == pure horizontal mirror.
    return RGB24Mirror(src_rgb, src_stride_rgb, dst_rgb, dst_stride_rgb, width,
                       height);
  }
  const int row_bytes = width * 3;
  align_buffer_64(row, row_bytes);
  assert(row);
  if (!row) {
    return -1;
  }
  void (*RGB24MirrorRow)(const uint8_t*, uint8_t*, int) =
      SelectRGB24MirrorRow(width);
  void (*CopyRow)(const uint8_t*, uint8_t*, int) = SelectCopyRow(row_bytes);

  if (invert_src) {
    // In-place vertical flip + 180 == row-by-row horizontal mirror.
    int y;
    for (y = 0; y < height; ++y) {
      CopyRow(src_rgb, row, row_bytes);
      RGB24MirrorRow(row, dst_rgb, width);
      src_rgb += src_stride_rgb;
      dst_rgb += dst_stride_rgb;
    }
  } else {
    // In-place 180: mirror top and bottom rows 2 at a time.
    const uint8_t* src_top = src_rgb;
    const uint8_t* src_bot = src_rgb + (ptrdiff_t)src_stride_rgb * (height - 1);
    uint8_t* dst_top = dst_rgb;
    uint8_t* dst_bot = dst_rgb + (ptrdiff_t)dst_stride_rgb * (height - 1);
    int half_height = height >> 1;
    int y;
    for (y = 0; y < half_height; ++y) {
      RGB24Mirror2Rows(src_top, src_bot, dst_top, dst_bot, row, width,
                       RGB24MirrorRow, CopyRow);
      src_top += src_stride_rgb;
      dst_top += dst_stride_rgb;
      src_bot -= src_stride_rgb;
      dst_bot -= dst_stride_rgb;
    }
    if (height & 1) {
      CopyRow(src_top, row, row_bytes);
      RGB24MirrorRow(row, dst_top, width);
    }
  }
  free_aligned_buffer_64(row);
  return 0;
}

static int RGBRotate0(const uint8_t* src_rgb,
                      int src_stride_rgb,
                      uint8_t* dst_rgb,
                      int dst_stride_rgb,
                      int width,
                      int height,
                      int invert_src) {
  const int row_bytes = width * 3;
  if (!invert_src) {
    if (src_rgb == dst_rgb && src_stride_rgb == dst_stride_rgb) {
      return 0;
    }
    CopyPlane(src_rgb, src_stride_rgb, dst_rgb, dst_stride_rgb, row_bytes,
              height);
    return 0;
  }
  if (src_rgb != dst_rgb) {
    CopyPlane(src_rgb + (ptrdiff_t)src_stride_rgb * (height - 1),
              -src_stride_rgb, dst_rgb, dst_stride_rgb, row_bytes, height);
    return 0;
  }
  // In-place vertical flip: swap top and bottom rows through a row buffer.
  align_buffer_64(row, row_bytes);
  assert(row);
  if (!row) {
    return -1;
  }
  void (*CopyRow)(const uint8_t*, uint8_t*, int) = SelectCopyRow(row_bytes);
  uint8_t* top = dst_rgb;
  uint8_t* bot = dst_rgb + (ptrdiff_t)dst_stride_rgb * (height - 1);
  int half_height = height >> 1;
  int y;
  for (y = 0; y < half_height; ++y) {
    CopyRow(top, row, row_bytes);
    CopyRow(bot, top, row_bytes);
    CopyRow(row, bot, row_bytes);
    top += dst_stride_rgb;
    bot -= dst_stride_rgb;
  }
  free_aligned_buffer_64(row);
  return 0;
}

LIBYUV_API
int RGBRotate(const uint8_t* src_rgb,
              int src_stride_rgb,
              uint8_t* dst_rgb,
              int dst_stride_rgb,
              int width,
              int height,
              enum RotationMode mode) {
  int invert_src = 0;
  if (!src_rgb || !dst_rgb || width <= 0 || width > INT_MAX / 3 ||
      height == 0 || height == INT_MIN) {
    return -1;
  }

  // Negative height means invert the image.
  if (height < 0) {
    height = -height;
    invert_src = 1;
  }
  if (height > INT_MAX / 3) {
    return -1;
  }

  switch (mode) {
    case kRotate0:
      return RGBRotate0(src_rgb, src_stride_rgb, dst_rgb, dst_stride_rgb, width,
                        height, invert_src);
    case kRotate180:
      return RGBRotate180(src_rgb, src_stride_rgb, dst_rgb, dst_stride_rgb,
                          width, height, invert_src);
    case kRotate90:
      if (invert_src) {
        src_rgb += (ptrdiff_t)src_stride_rgb * (height - 1);
        src_stride_rgb = -src_stride_rgb;
      }
      return RGBRotate90(src_rgb, src_stride_rgb, dst_rgb, dst_stride_rgb,
                         width, height);
    case kRotate270:
      if (invert_src) {
        src_rgb += (ptrdiff_t)src_stride_rgb * (height - 1);
        src_stride_rgb = -src_stride_rgb;
      }
      return RGBRotate270(src_rgb, src_stride_rgb, dst_rgb, dst_stride_rgb,
                          width, height);
    default:
      break;
  }
  return -1;
}

#ifdef __cplusplus
}  // extern "C"
}  // namespace libyuv
#endif
