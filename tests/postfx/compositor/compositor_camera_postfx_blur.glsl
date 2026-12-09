/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_camera_postfx_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_camera_postfx_blur)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, imageSize(output_img)))) {
    return;
  }
  int2 d = (axis == 0) ? int2(1, 0) : int2(0, 1);
  float4 acc = (texture_load(input_tx, texel - 2 * d) + texture_load(input_tx, texel + 2 * d)) *
                   (1.0f / 16.0f) +
               (texture_load(input_tx, texel - d) + texture_load(input_tx, texel + d)) *
                   (4.0f / 16.0f) +
               texture_load(input_tx, texel) * (6.0f / 16.0f);
  imageStore(output_img, texel, acc);
}
