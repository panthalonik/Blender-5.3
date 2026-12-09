/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_camera_postfx_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_camera_postfx_down)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, imageSize(output_img)))) {
    return;
  }
  int2 p = texel * 2;
  float4 acc = texture_load(input_tx, p) + texture_load(input_tx, p + int2(1, 0)) +
               texture_load(input_tx, p + int2(0, 1)) + texture_load(input_tx, p + int2(1, 1));
  imageStore(output_img, texel, acc * 0.25f);
}
