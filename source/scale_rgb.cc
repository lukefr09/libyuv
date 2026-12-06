/*
 *  Copyright 2022 The LibYuv Project Authors. All rights reserved.
 *
 *  Use of this source code is governed by a BSD-style license
 *  that can be found in the LICENSE file in the root of the source
 *  tree. An additional intellectual property rights grant can be found
 *  in the file PATENTS. All contributing project authors may
 *  be found in the AUTHORS file in the root of the source tree.
 */

#include "libyuv/scale.h" /* For FilterMode */

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#if defined(LIBYUV_OPENMP) && defined(_OPENMP)
#include <omp.h>
#endif

#include "libyuv/convert_argb.h"
#include "libyuv/convert_from_argb.h"
#include "libyuv/row.h"
#include "libyuv/scale_argb.h"
#include "libyuv/scale_rgb.h"
#include "libyuv/scale_row.h"

#ifdef __cplusplus
namespace libyuv {
extern "C" {
#endif

// Default OpenMP pixel threshold so small frames avoid thread-pool overhead.
#ifndef LIBYUV_OPENMP_MIN_PIXELS
#define LIBYUV_OPENMP_MIN_PIXELS 65536
#endif

typedef int (*ConvertToARGBPlaneFunc)(const uint8_t* src,
                                      int src_stride,
                                      uint8_t* dst_argb,
                                      int dst_stride_argb,
                                      int width,
                                      int height);

typedef int (*ConvertFromARGBPlaneFunc)(const uint8_t* src_argb,
                                        int src_stride_argb,
                                        uint8_t* dst,
                                        int dst_stride,
                                        int width,
                                        int height);

// Reusable tiled scaler that converts only the needed source sub-rectangle
// per destination tile into a small L1/L2-friendly ARGB tile buffer, scales
// with exact full-frame 16.16 subpixel coordinates via ScaleARGBSubregion,
// and converts the scaled ARGB tile back to the destination format.
// Suitable for RGB24, RAW, AR30, RGB565, and other packed formats.
static int ScaleFormatTiled(const uint8_t* src,
                            int src_stride,
                            int src_width,
                            int src_height,
                            int src_bpp,
                            ConvertToARGBPlaneFunc src_to_argb,
                            uint8_t* dst,
                            int dst_stride,
                            int dst_width,
                            int dst_height,
                            int dst_bpp,
                            ConvertFromARGBPlaneFunc argb_to_dst,
                            enum FilterMode filtering) {
  if (!src || !dst || src_width <= 0 || src_width > 32768 ||
      src_height == 0 || src_height == INT_MIN || dst_width <= 0 ||
      dst_width > 32768 || dst_height <= 0 || dst_height > 32768) {
    return -1;
  }
  int abs_src_height = (src_height < 0) ? -src_height : src_height;
  if (abs_src_height > 32768) {
    return -1;
  }
  if (src_height < 0) {
    src = src + (ptrdiff_t)(abs_src_height - 1) * src_stride;
    src_stride = -src_stride;
  }

  // Compute full-frame filter reduction and 16.16 fixed-point slope once so
  // every tile has bit-exact subpixel coordinates with zero tile-edge seams.
  filtering = ScaleFilterReduce(src_width, abs_src_height, dst_width,
                                dst_height, filtering);
  int x0 = 0;
  int y0 = 0;
  int dx = 0;
  int dy = 0;
  ScaleSlope(src_width, abs_src_height, dst_width, dst_height, filtering, &x0,
             &y0, &dx, &dy);

  // Number of extra source pixels/rows needed past the last sample coordinate.
  int is_even_down = (((dx | dy) & 0xffff) == 0) && dx > 0 && dy > 0 &&
                     !(dx & 0x10000) && !(dy & 0x10000);
  int extra_x = 1;
  int extra_y = 1;
  if (filtering != kFilterNone) {
    extra_x = 2;
    extra_y = 2;
    if (dx == 0x40000 && dy == 0x40000 && filtering == kFilterBox) {
      extra_x = 4;
      extra_y = 4;
    }
  }

  // Adaptive destination tile size (up to 256x16 dst pixels) capped so the
  // per-thread source + destination + row scratch buffers fit in L1-friendly
  // stack memory (~40 KB total) with wide rows for SIMD throughput.
  const int kMaxDstTileW = 256;
  const int kMaxDstTileH = 16;
  const int kTargetSrcTileW = 256;
  const int kTargetSrcTileH = 16;
  const int kMaxStackPixels = 272 * 20 + kMaxDstTileW * kMaxDstTileH + 512;

  int tile_w = kMaxDstTileW;
  int tile_h = kMaxDstTileH;
  if (dx > 0x10000) {
    int max_w = (int)((((int64_t)(kTargetSrcTileW - extra_x) << 16) / dx) + 1);
    tile_w = (max_w < 1) ? 1 : (max_w < kMaxDstTileW ? max_w : kMaxDstTileW);
  }
  if (dy > 0x10000) {
    int max_h = (int)((((int64_t)(kTargetSrcTileH - extra_y) << 16) / dy) + 1);
    tile_h = (max_h < 1) ? 1 : (max_h < kMaxDstTileH ? max_h : kMaxDstTileH);
  }

  // Hoist scratch buffer sizing out of the tile loop (guaranteed upper bound
  // for every tile, including fractional carry and even-downscale alignment).
  int max_sw = (int)(((int64_t)(tile_w - 1) * dx) >> 16) + extra_x + 3;
  if (max_sw > src_width) {
    max_sw = src_width;
  }
  int max_sh = (int)(((int64_t)(tile_h - 1) * dy) >> 16) + extra_y + 3;
  if (max_sh > abs_src_height) {
    max_sh = abs_src_height;
  }
  int max_src_stride = ((max_sw + 15) & ~15) * 4;
  int max_dst_stride = ((tile_w + 15) & ~15) * 4;
  size_t max_src_bytes = (size_t)max_src_stride * (size_t)max_sh;
  size_t max_dst_bytes = (size_t)max_dst_stride * (size_t)tile_h;
  size_t row_buf_bytes = (size_t)max_src_stride;
  size_t row_up_bytes = (size_t)((tile_w * 4 + 31) & ~31) * 2;
  if (row_up_bytes > row_buf_bytes) {
    row_buf_bytes = row_up_bytes;
  }
  if (dx == 0x40000 && dy == 0x40000 && filtering == kFilterBox) {
    size_t row_d4_bytes = (size_t)((tile_w * 2 * 4 + 31) & ~31) * 2;
    if (row_d4_bytes > row_buf_bytes) {
      row_buf_bytes = row_d4_bytes;
    }
  }
  row_buf_bytes = (row_buf_bytes + 63) & ~(size_t)63;
  size_t total_scratch_bytes = max_src_bytes + max_dst_bytes + row_buf_bytes;

  int tiles_x = (dst_width + tile_w - 1) / tile_w;
  int tiles_y = (dst_height + tile_h - 1) / tile_h;
  int num_tiles = tiles_x * tiles_y;
  int err = 0;

#if defined(LIBYUV_OPENMP) && defined(_OPENMP)
#if LIBYUV_OPENMP > 1
#pragma omp parallel num_threads(LIBYUV_OPENMP) \
    if ((int64_t)dst_width * dst_height >= LIBYUV_OPENMP_MIN_PIXELS && \
        num_tiles > 1)
#else
#pragma omp parallel \
    if ((int64_t)dst_width * dst_height >= LIBYUV_OPENMP_MIN_PIXELS && \
        num_tiles > 1)
#endif
#endif
  {
    // Allocate scratch buffer once per thread outside the tile loop.
    SIMD_ALIGNED(uint8_t stack_buf[kMaxStackPixels * 4]);
    uint8_t* heap_buf = NULL;
    uint8_t* base = stack_buf;
    if (total_scratch_bytes > sizeof(stack_buf)) {
      heap_buf = (uint8_t*)malloc(total_scratch_bytes + 64);
      if (!heap_buf) {
        base = NULL;
#if defined(LIBYUV_OPENMP) && defined(_OPENMP)
#pragma omp atomic write
#endif
        err = 1;
      } else {
        base = (uint8_t*)(((uintptr_t)heap_buf + 63) & ~(uintptr_t)63);
      }
    }
    uint8_t* src_tile = base;
    uint8_t* dst_tile = base ? (base + max_src_bytes) : NULL;
    uint8_t* row_buf = base ? (dst_tile + max_dst_bytes) : NULL;

#if defined(LIBYUV_OPENMP) && defined(_OPENMP)
#pragma omp for schedule(static)
#endif
    for (int tile_idx = 0; tile_idx < num_tiles; ++tile_idx) {
      if (!base || err) {
        continue;
      }
      int ty = tile_idx / tiles_x;
      int tx = tile_idx - ty * tiles_x;
      int cx = tx * tile_w;
      int cy = ty * tile_h;
      int cw = (cx + tile_w <= dst_width) ? tile_w : (dst_width - cx);
      int ch = (cy + tile_h <= dst_height) ? tile_h : (dst_height - cy);

      int64_t xf_start = (int64_t)x0 + (int64_t)cx * dx;
      int64_t xf_end = (int64_t)x0 + (int64_t)(cx + cw - 1) * dx;
      int64_t yf_start = (int64_t)y0 + (int64_t)cy * dy;
      int64_t yf_end = (int64_t)y0 + (int64_t)(cy + ch - 1) * dy;

      int sx0 = (int)(xf_start >> 16);
      if (is_even_down) {
        sx0 &= ~1;
      }
      if (sx0 < 0) {
        sx0 = 0;
      } else if (sx0 >= src_width) {
        sx0 = src_width - 1;
      }
      int sx1 = (int)(xf_end >> 16) + extra_x;
      if (is_even_down) {
        sx1 = (sx1 + 1) & ~1;
      }
      if (sx1 <= sx0) {
        sx1 = sx0 + 1;
      }
      if (sx1 > src_width) {
        sx1 = src_width;
      }

      int sy0 = (int)(yf_start >> 16);
      if (is_even_down) {
        sy0 &= ~1;
      }
      if (sy0 < 0) {
        sy0 = 0;
      } else if (sy0 >= abs_src_height) {
        sy0 = abs_src_height - 1;
      }
      int sy1 = (int)(yf_end >> 16) + extra_y;
      if (is_even_down) {
        sy1 = (sy1 + 1) & ~1;
      }
      if (sy1 <= sy0) {
        sy1 = sy0 + 1;
      }
      if (sy1 > abs_src_height) {
        sy1 = abs_src_height;
      }

      int sw = sx1 - sx0;
      int sh = sy1 - sy0;
      int tile_x_fp = (int)(xf_start - ((int64_t)sx0 << 16));
      int tile_y_fp = (int)(yf_start - ((int64_t)sy0 << 16));

      // Align tile strides to 64 bytes (16 ARGB pixels) for SIMD efficiency.
      int aligned_sw = (sw + 15) & ~15;
      int src_tile_stride = aligned_sw * 4;
      int dst_tile_stride = ((cw + 15) & ~15) * 4;

      const uint8_t* tile_src_ptr =
          src + (ptrdiff_t)sy0 * src_stride + (ptrdiff_t)sx0 * src_bpp;
      uint8_t* tile_dst_ptr =
          dst + (ptrdiff_t)cy * dst_stride + (ptrdiff_t)cx * dst_bpp;

      // Pad conversion width up to 16 pixels on interior tiles (where src has
      // enough valid pixels) to avoid _Any_ tail wrappers on non-AVX512 CPUs.
      int convert_sw = (sx0 + aligned_sw <= src_width) ? aligned_sw : sw;
      int r = src_to_argb(tile_src_ptr, src_stride, src_tile, src_tile_stride,
                          convert_sw, sh);
      if (!r) {
        r = ScaleARGBSubregion(src_tile, src_tile_stride, sw, sh, dst_tile,
                               dst_tile_stride, cw, ch, tile_x_fp, dx,
                               tile_y_fp, dy, filtering, row_buf,
                               row_buf_bytes);
        if (!r) {
          r = argb_to_dst(dst_tile, dst_tile_stride, tile_dst_ptr, dst_stride,
                          cw, ch);
        }
      }
      if (r) {
#if defined(LIBYUV_OPENMP) && defined(_OPENMP)
#pragma omp atomic write
#endif
        err = r;
      }
    }
    if (heap_buf) {
      free(heap_buf);
    }
  }
  return err;
}

// Scale a 24 bit image using L1/L2-friendly ARGB tiles (no full-frame malloc).
LIBYUV_API
int RGBScale(const uint8_t* src_rgb,
             int src_stride_rgb,
             int src_width,
             int src_height,
             uint8_t* dst_rgb,
             int dst_stride_rgb,
             int dst_width,
             int dst_height,
             enum FilterMode filtering) {
  return ScaleFormatTiled(src_rgb, src_stride_rgb, src_width, src_height, 3,
                          RGB24ToARGB, dst_rgb, dst_stride_rgb, dst_width,
                          dst_height, 3, ARGBToRGB24, filtering);
}

#ifdef __cplusplus
}  // extern "C"
}  // namespace libyuv
#endif
