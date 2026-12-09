/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_camera_postfx_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_camera_postfx_streak_combine)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, imageSize(output_img)))) {
    return;
  }
  float3 p = texture_load_unbound(plus_tx, texel).xyz;
  float3 m = texture_load_unbound(minus_tx, texel).xyz;
  float3 s = texture_load_unbound(src_tx, texel).xyz;
  imageStore(output_img, texel, float4((norm * (p + m) - s) / (2.0f * norm - 1.0f), 0.0f));
}
