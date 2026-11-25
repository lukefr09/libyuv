/*
 *  Copyright 2026 The LibYuv Project Authors. All rights reserved.
 *
 *  Use of this source code is governed by a BSD-style license
 *  that can be found in the LICENSE file in the root of the source
 *  tree. An additional intellectual property rights grant can be found
 *  in the file PATENTS. All contributing project authors may
 *  be found in the AUTHORS file in the root of the source tree.
 */

#include <stdlib.h>
#include <string.h>

#include "../unit_test/unit_test.h"
#include "libyuv/cpu_id.h"
#include "libyuv/planar_functions.h"
#include "libyuv/rotate.h"
#include "libyuv/rotate_rgb.h"

namespace libyuv {

static void RGBTestRotate(int src_width,
                          int src_height,
                          int dst_width,
                          int dst_height,
                          libyuv::RotationMode mode,
                          int benchmark_iterations,
                          int disable_cpu_flags,
                          int benchmark_cpu_info) {
  if (src_width < 1) {
    src_width = 1;
  }
  if (src_height == 0) {
    src_height = 1;
  }
  if (dst_width < 1) {
    dst_width = 1;
  }
  if (dst_height < 1) {
    dst_height = 1;
  }
  const int abs_src_height = abs(src_height);
  const int src_stride_rgb = src_width * 3;
  const int src_rgb_plane_size = src_stride_rgb * abs_src_height;
  align_buffer_page_end(src_rgb, src_rgb_plane_size);
  for (int i = 0; i < src_rgb_plane_size; ++i) {
    src_rgb[i] = fastrand() & 0xff;
  }

  const int dst_stride_rgb = dst_width * 3;
  const int dst_rgb_plane_size = dst_stride_rgb * dst_height;
  align_buffer_page_end(dst_rgb_c, dst_rgb_plane_size);
  align_buffer_page_end(dst_rgb_opt, dst_rgb_plane_size);
  memset(dst_rgb_c, 2, dst_rgb_plane_size);
  memset(dst_rgb_opt, 3, dst_rgb_plane_size);

  MaskCpuFlags(disable_cpu_flags);  // Disable all CPU optimization.
  int ret_c = RGBRotate(src_rgb, src_stride_rgb, dst_rgb_c, dst_stride_rgb,
                        src_width, src_height, mode);
  ASSERT_EQ(0, ret_c);

  MaskCpuFlags(benchmark_cpu_info);  // Enable all CPU optimization.
  for (int i = 0; i < benchmark_iterations; ++i) {
    int ret_opt = RGBRotate(src_rgb, src_stride_rgb, dst_rgb_opt,
                            dst_stride_rgb, src_width, src_height, mode);
    ASSERT_EQ(0, ret_opt);
  }

  // Rotation should be exact.
  ASSERT_EQ(0, memcmp(dst_rgb_c, dst_rgb_opt, dst_rgb_plane_size));

  free_aligned_buffer_page_end(dst_rgb_c);
  free_aligned_buffer_page_end(dst_rgb_opt);
  free_aligned_buffer_page_end(src_rgb);
}

TEST_F(LibYUVRotateTest, RGBRotate0_Opt) {
  RGBTestRotate(benchmark_width_, benchmark_height_, benchmark_width_,
                benchmark_height_, kRotate0, benchmark_iterations_,
                disable_cpu_flags_, benchmark_cpu_info_);
}

TEST_F(LibYUVRotateTest, RGBRotate90_Opt) {
  RGBTestRotate(benchmark_width_, benchmark_height_, benchmark_height_,
                benchmark_width_, kRotate90, benchmark_iterations_,
                disable_cpu_flags_, benchmark_cpu_info_);
}

TEST_F(LibYUVRotateTest, RGBRotate180_Opt) {
  RGBTestRotate(benchmark_width_, benchmark_height_, benchmark_width_,
                benchmark_height_, kRotate180, benchmark_iterations_,
                disable_cpu_flags_, benchmark_cpu_info_);
}

TEST_F(LibYUVRotateTest, RGBRotate270_Opt) {
  RGBTestRotate(benchmark_width_, benchmark_height_, benchmark_height_,
                benchmark_width_, kRotate270, benchmark_iterations_,
                disable_cpu_flags_, benchmark_cpu_info_);
}

TEST_F(LibYUVRotateTest, RGBRotate0_Odd) {
  RGBTestRotate(benchmark_width_ + 1, benchmark_height_ + 1,
                benchmark_width_ + 1, benchmark_height_ + 1, kRotate0,
                benchmark_iterations_, disable_cpu_flags_, benchmark_cpu_info_);
}

TEST_F(LibYUVRotateTest, RGBRotate90_Odd) {
  RGBTestRotate(benchmark_width_ + 1, benchmark_height_ + 1,
                benchmark_height_ + 1, benchmark_width_ + 1, kRotate90,
                benchmark_iterations_, disable_cpu_flags_, benchmark_cpu_info_);
}

TEST_F(LibYUVRotateTest, RGBRotate180_Odd) {
  RGBTestRotate(benchmark_width_ + 1, benchmark_height_ + 1,
                benchmark_width_ + 1, benchmark_height_ + 1, kRotate180,
                benchmark_iterations_, disable_cpu_flags_, benchmark_cpu_info_);
}

TEST_F(LibYUVRotateTest, RGBRotate270_Odd) {
  RGBTestRotate(benchmark_width_ + 1, benchmark_height_ + 1,
                benchmark_height_ + 1, benchmark_width_ + 1, kRotate270,
                benchmark_iterations_, disable_cpu_flags_, benchmark_cpu_info_);
}

TEST_F(LibYUVRotateTest, RGBRotate0_Invert) {
  RGBTestRotate(benchmark_width_, -benchmark_height_, benchmark_width_,
                benchmark_height_, kRotate0, benchmark_iterations_,
                disable_cpu_flags_, benchmark_cpu_info_);
}

TEST_F(LibYUVRotateTest, RGBRotate90_Invert) {
  RGBTestRotate(benchmark_width_, -benchmark_height_, benchmark_height_,
                benchmark_width_, kRotate90, benchmark_iterations_,
                disable_cpu_flags_, benchmark_cpu_info_);
}

TEST_F(LibYUVRotateTest, RGBRotate180_Invert) {
  RGBTestRotate(benchmark_width_, -benchmark_height_, benchmark_width_,
                benchmark_height_, kRotate180, benchmark_iterations_,
                disable_cpu_flags_, benchmark_cpu_info_);
}

TEST_F(LibYUVRotateTest, RGBRotate270_Invert) {
  RGBTestRotate(benchmark_width_, -benchmark_height_, benchmark_height_,
                benchmark_width_, kRotate270, benchmark_iterations_,
                disable_cpu_flags_, benchmark_cpu_info_);
}

static void TestRGBRotateInPlace(int width,
                                 int height,
                                 RotationMode mode,
                                 int disable_cpu_flags,
                                 int benchmark_cpu_info) {
  const int abs_h = abs(height);
  const int stride = width * 3 + 5;
  const int size = stride * abs_h;
  align_buffer_page_end(src, size);
  align_buffer_page_end(ref, size);
  align_buffer_page_end(inplace_c, size);
  align_buffer_page_end(inplace_opt, size);

  MemRandomize(src, size);
  memcpy(ref, src, size);
  memcpy(inplace_c, src, size);
  memcpy(inplace_opt, src, size);

  MaskCpuFlags(disable_cpu_flags);
  ASSERT_EQ(0, RGBRotate(src, stride, ref, stride, width, height, mode));
  ASSERT_EQ(
      0, RGBRotate(inplace_c, stride, inplace_c, stride, width, height, mode));
  ASSERT_EQ(0, memcmp(ref, inplace_c, size))
      << "C inplace " << width << "x" << height << " mode=" << mode;

  MaskCpuFlags(benchmark_cpu_info);
  ASSERT_EQ(0, RGBRotate(inplace_opt, stride, inplace_opt, stride, width,
                         height, mode));
  ASSERT_EQ(0, memcmp(ref, inplace_opt, size))
      << "Opt inplace " << width << "x" << height << " mode=" << mode;

  free_aligned_buffer_page_end(inplace_opt);
  free_aligned_buffer_page_end(inplace_c);
  free_aligned_buffer_page_end(ref);
  free_aligned_buffer_page_end(src);
}

TEST_F(LibYUVRotateTest, RGBRotate0_InPlace) {
  const int kWidths[] = {1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64, 65};
  const int kHeights[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17};
  for (int w : kWidths) {
    for (int h : kHeights) {
      TestRGBRotateInPlace(w, h, kRotate0, disable_cpu_flags_,
                           benchmark_cpu_info_);
      TestRGBRotateInPlace(w, -h, kRotate0, disable_cpu_flags_,
                           benchmark_cpu_info_);
    }
  }
  TestRGBRotateInPlace(benchmark_width_, benchmark_height_, kRotate0,
                       disable_cpu_flags_, benchmark_cpu_info_);
  TestRGBRotateInPlace(benchmark_width_ + 1, -(benchmark_height_ + 1), kRotate0,
                       disable_cpu_flags_, benchmark_cpu_info_);
}

TEST_F(LibYUVRotateTest, RGBRotate180_InPlace) {
  const int kWidths[] = {1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64, 65};
  const int kHeights[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17};
  for (int w : kWidths) {
    for (int h : kHeights) {
      TestRGBRotateInPlace(w, h, kRotate180, disable_cpu_flags_,
                           benchmark_cpu_info_);
      TestRGBRotateInPlace(w, -h, kRotate180, disable_cpu_flags_,
                           benchmark_cpu_info_);
    }
  }
  TestRGBRotateInPlace(benchmark_width_, benchmark_height_, kRotate180,
                       disable_cpu_flags_, benchmark_cpu_info_);
  TestRGBRotateInPlace(benchmark_width_ + 1, benchmark_height_ + 1, kRotate180,
                       disable_cpu_flags_, benchmark_cpu_info_);
  TestRGBRotateInPlace(benchmark_width_ + 1, -(benchmark_height_ + 1),
                       kRotate180, disable_cpu_flags_, benchmark_cpu_info_);
}

TEST_F(LibYUVRotateTest, RGBRotate_TestStride) {
  const int width = 37;
  const int height = 29;
  const int kPads[] = {0, 1, 2, 3, 4, 7};
  const RotationMode kModes[] = {kRotate0, kRotate90, kRotate180, kRotate270};

  for (int src_pad : kPads) {
    for (int dst_pad : kPads) {
      const int src_stride = width * 3 + src_pad;
      const int src_size = src_stride * height;
      align_buffer_page_end(src_rgb, src_size);
      MemRandomize(src_rgb, src_size);

      for (RotationMode mode : kModes) {
        const int dst_w =
            (mode == kRotate90 || mode == kRotate270) ? height : width;
        const int dst_h =
            (mode == kRotate90 || mode == kRotate270) ? width : height;
        const int dst_stride = dst_w * 3 + dst_pad;
        const int dst_size = dst_stride * dst_h;
        align_buffer_page_end(dst_c, dst_size);
        align_buffer_page_end(dst_opt, dst_size);
        memset(dst_c, 0xa5, dst_size);
        memset(dst_opt, 0xa5, dst_size);

        MaskCpuFlags(disable_cpu_flags_);
        ASSERT_EQ(0, RGBRotate(src_rgb, src_stride, dst_c, dst_stride, width,
                               height, mode));
        MaskCpuFlags(benchmark_cpu_info_);
        ASSERT_EQ(0, RGBRotate(src_rgb, src_stride, dst_opt, dst_stride, width,
                               height, mode));

        ASSERT_EQ(0, memcmp(dst_c, dst_opt, dst_size))
            << "src_pad=" << src_pad << " dst_pad=" << dst_pad
            << " mode=" << mode;
        for (int y = 0; y < dst_h; ++y) {
          for (int p = dst_w * 3; p < dst_stride; ++p) {
            ASSERT_EQ(0xa5, dst_opt[y * dst_stride + p]);
          }
        }

        free_aligned_buffer_page_end(dst_opt);
        free_aligned_buffer_page_end(dst_c);
      }

      free_aligned_buffer_page_end(src_rgb);
    }
  }

  // Invalid argument checks.
  uint8_t dummy[12] = {0};
  ASSERT_EQ(-1, RGBRotate(nullptr, 12, dummy, 12, 4, 1, kRotate0));
  ASSERT_EQ(-1, RGBRotate(dummy, 12, nullptr, 12, 4, 1, kRotate0));
  ASSERT_EQ(-1, RGBRotate(dummy, 12, dummy, 12, 0, 1, kRotate0));
  ASSERT_EQ(-1, RGBRotate(dummy, 12, dummy, 12, -1, 1, kRotate0));
  ASSERT_EQ(-1, RGBRotate(dummy, 12, dummy, 12, 4, 0, kRotate0));
  ASSERT_EQ(
      -1, RGBRotate(dummy, 12, dummy, 12, 4, 1, static_cast<RotationMode>(45)));
}

static void CrossCheckSplitMergeRGB(int width,
                                    int height,
                                    RotationMode mode,
                                    int benchmark_cpu_info) {
  const int abs_h = abs(height);
  const int dst_w = (mode == kRotate90 || mode == kRotate270) ? abs_h : width;
  const int dst_h = (mode == kRotate90 || mode == kRotate270) ? width : abs_h;
  const int src_stride = width * 3;
  const int dst_stride = dst_w * 3;

  align_buffer_page_end(src_rgb, src_stride * abs_h);
  align_buffer_page_end(dst_rgb, dst_stride * dst_h);
  align_buffer_page_end(dst_ref, dst_stride * dst_h);
  align_buffer_page_end(src_r, width * abs_h);
  align_buffer_page_end(src_g, width * abs_h);
  align_buffer_page_end(src_b, width * abs_h);
  align_buffer_page_end(dst_r, dst_w * dst_h);
  align_buffer_page_end(dst_g, dst_w * dst_h);
  align_buffer_page_end(dst_b, dst_w * dst_h);

  MemRandomize(src_rgb, src_stride * abs_h);
  memset(dst_rgb, 1, dst_stride * dst_h);
  memset(dst_ref, 2, dst_stride * dst_h);

  MaskCpuFlags(benchmark_cpu_info);
  SplitRGBPlane(src_rgb, src_stride, src_r, width, src_g, width, src_b, width,
                width, abs_h);
  ASSERT_EQ(0, RotatePlane(src_r, width, dst_r, dst_w, width, height, mode));
  ASSERT_EQ(0, RotatePlane(src_g, width, dst_g, dst_w, width, height, mode));
  ASSERT_EQ(0, RotatePlane(src_b, width, dst_b, dst_w, width, height, mode));
  MergeRGBPlane(dst_r, dst_w, dst_g, dst_w, dst_b, dst_w, dst_ref, dst_stride,
                dst_w, dst_h);

  ASSERT_EQ(0, RGBRotate(src_rgb, src_stride, dst_rgb, dst_stride, width,
                         height, mode));
  ASSERT_EQ(0, memcmp(dst_ref, dst_rgb, dst_stride * dst_h))
      << width << "x" << height << " mode=" << mode;

  free_aligned_buffer_page_end(dst_b);
  free_aligned_buffer_page_end(dst_g);
  free_aligned_buffer_page_end(dst_r);
  free_aligned_buffer_page_end(src_b);
  free_aligned_buffer_page_end(src_g);
  free_aligned_buffer_page_end(src_r);
  free_aligned_buffer_page_end(dst_ref);
  free_aligned_buffer_page_end(dst_rgb);
  free_aligned_buffer_page_end(src_rgb);
}

TEST_F(LibYUVRotateTest, RGBRotate_SplitMergeRGB) {
  const RotationMode kModes[] = {kRotate0, kRotate90, kRotate180, kRotate270};
  for (RotationMode mode : kModes) {
    CrossCheckSplitMergeRGB(benchmark_width_, benchmark_height_, mode,
                            benchmark_cpu_info_);
    CrossCheckSplitMergeRGB(benchmark_width_ + 1, benchmark_height_ + 1, mode,
                            benchmark_cpu_info_);
    CrossCheckSplitMergeRGB(benchmark_width_ + 1, -(benchmark_height_ + 1),
                            mode, benchmark_cpu_info_);
  }
}

TEST_F(LibYUVRotateTest, RGBRotate_Exhaustive) {
  const int kMaxSmall = 35;
  align_buffer_page_end(src_buf, 129 * 65 * 3);
  align_buffer_page_end(dst_c_buf, 129 * 65 * 3);
  align_buffer_page_end(dst_opt_buf, 129 * 65 * 3);
  MemRandomize(src_buf, 129 * 65 * 3);

  auto check_size = [&](int w, int h) {
    const int src_stride = w * 3;
    const int dst_stride = h * 3;
    const int bytes = w * h * 3;
    const uint8_t* src = src_buf + 129 * 65 * 3 - bytes;
    uint8_t* dst_c = dst_c_buf + 129 * 65 * 3 - bytes;
    uint8_t* dst_opt = dst_opt_buf + 129 * 65 * 3 - bytes;
    const RotationMode kModes[] = {kRotate90, kRotate270};
    for (RotationMode mode : kModes) {
      for (int sign : {1, -1}) {
        memset(dst_c, 1, bytes);
        memset(dst_opt, 2, bytes);
        MaskCpuFlags(disable_cpu_flags_);
        ASSERT_EQ(0, RGBRotate(src, src_stride, dst_c, dst_stride, w, h * sign,
                               mode));
        MaskCpuFlags(benchmark_cpu_info_);
        ASSERT_EQ(0, RGBRotate(src, src_stride, dst_opt, dst_stride, w,
                               h * sign, mode));
        ASSERT_EQ(0, memcmp(dst_c, dst_opt, bytes))
            << w << "x" << (h * sign) << " mode=" << mode;
      }
    }
  };

  for (int h = 1; h <= kMaxSmall; ++h) {
    for (int w = 1; w <= kMaxSmall; ++w) {
      check_size(w, h);
    }
  }

  const int kBoundaryW[] = {47, 48, 49, 63, 64, 65, 127, 128, 129};
  const int kBoundaryH[] = {1,  2,  3,  4,  7,  8,  9,  15, 16,
                            17, 21, 22, 31, 32, 33, 63, 64, 65};
  for (int h : kBoundaryH) {
    for (int w : kBoundaryW) {
      check_size(w, h);
    }
  }

  free_aligned_buffer_page_end(dst_opt_buf);
  free_aligned_buffer_page_end(dst_c_buf);
  free_aligned_buffer_page_end(src_buf);
}

TEST_F(LibYUVRotateTest, RGBRotate_PerISA) {
  const int kSizes[][2] = {
      {1, 1},   {3, 5},   {4, 4},   {7, 9},   {8, 8},   {12, 8},
      {15, 17}, {16, 16}, {17, 15}, {21, 64}, {22, 65}, {31, 33},
      {32, 32}, {33, 35}, {64, 64}, {65, 49}, {96, 37},
  };
  const int kFlagsToMask[] = {
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || \
    defined(_M_IX86)
      kCpuHasX86 | kCpuHasSSE2 | kCpuHasSSSE3,
      kCpuHasX86 | kCpuHasSSE2 | kCpuHasSSSE3 | kCpuHasAVX2,
      kCpuHasX86 | kCpuHasSSE2 | kCpuHasSSSE3 | kCpuHasAVX2 | kCpuHasAVX512BW,
      kCpuHasX86 | kCpuHasSSE2 | kCpuHasSSSE3 | kCpuHasAVX2 | kCpuHasAVX512BW |
          kCpuHasAVX512VBMI,
#elif defined(__aarch64__) || defined(__arm__)
      kCpuHasARM | kCpuHasNEON,
#endif
      -1,
  };
  const int max_bytes = 96 * 65 * 3;
  align_buffer_page_end(src_buf, max_bytes);
  align_buffer_page_end(dst_c_buf, max_bytes);
  align_buffer_page_end(dst_opt_buf, max_bytes);
  MemRandomize(src_buf, max_bytes);

  for (int mask : kFlagsToMask) {
    for (const auto& sz : kSizes) {
      const int w = sz[0];
      const int h = sz[1];
      const int bytes = w * h * 3;
      const uint8_t* src = src_buf + max_bytes - bytes;
      uint8_t* dst_c = dst_c_buf + max_bytes - bytes;
      uint8_t* dst_opt = dst_opt_buf + max_bytes - bytes;

      for (RotationMode mode : {kRotate90, kRotate270}) {
        memset(dst_c, 1, bytes);
        memset(dst_opt, 2, bytes);
        MaskCpuFlags(disable_cpu_flags_);
        ASSERT_EQ(0, RGBRotate(src, w * 3, dst_c, h * 3, w, h, mode));
        MaskCpuFlags(benchmark_cpu_info_ & mask);
        ASSERT_EQ(0, RGBRotate(src, w * 3, dst_opt, h * 3, w, h, mode));
        ASSERT_EQ(0, memcmp(dst_c, dst_opt, bytes))
            << "mask=0x" << std::hex << mask << std::dec << " " << w << "x" << h
            << " mode=" << mode;
      }
    }
  }
  MaskCpuFlags(benchmark_cpu_info_);

  free_aligned_buffer_page_end(dst_opt_buf);
  free_aligned_buffer_page_end(dst_c_buf);
  free_aligned_buffer_page_end(src_buf);
}

}  // namespace libyuv
