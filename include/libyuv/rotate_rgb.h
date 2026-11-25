/*
 *  Copyright 2026 The LibYuv Project Authors. All rights reserved.
 *
 *  Use of this source code is governed by a BSD-style license
 *  that can be found in the LICENSE file in the root of the source
 *  tree. An additional intellectual property rights grant can be found
 *  in the file PATENTS. All contributing project authors may
 *  be found in the AUTHORS file in the root of the source tree.
 */

#ifndef INCLUDE_LIBYUV_ROTATE_RGB_H_
#define INCLUDE_LIBYUV_ROTATE_RGB_H_

#include <stdint.h>

#include "libyuv/basic_types.h"
#include "libyuv/rotate.h"  // For RotationMode.

#ifdef __cplusplus
namespace libyuv {
extern "C" {
#endif

// RGB can be RAW, RGB24 or YUV24.
// Rotate 24 bit RGB frame by 0, 90, 180, or 270 degrees.
// kRotate0 and kRotate180 support in-place operation (src_rgb == dst_rgb).
// kRotate90 and kRotate270 require non-overlapping buffers.
LIBYUV_API
int RGBRotate(const uint8_t* src_rgb,
              int src_stride_rgb,
              uint8_t* dst_rgb,
              int dst_stride_rgb,
              int src_width,
              int src_height,
              enum RotationMode mode);

#ifdef __cplusplus
}  // extern "C"
}  // namespace libyuv
#endif

#endif  // INCLUDE_LIBYUV_ROTATE_RGB_H_
