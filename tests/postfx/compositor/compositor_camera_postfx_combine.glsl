/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_camera_postfx_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_camera_postfx_combine)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, imageSize(output_img)))) {
    return;
  }
  float4 c = texture_load_unbound(image_tx, texel);
  float3 s = texture_load_unbound(src_tx, texel).xyz;
  float3 rgb = c.xyz;
  if (bloom_frac > 0.0f) {
    rgb += bloom_frac * (texture_load_unbound(bloom_tx, texel).xyz - s);
  }
  if (glare_frac > 0.0f) {
    rgb += glare_frac * (texture_load_unbound(glare_tx, texel).xyz - s);
  }
  imageStore(output_img, texel, float4(max(rgb, float3(0.0f)), c.w));
}
