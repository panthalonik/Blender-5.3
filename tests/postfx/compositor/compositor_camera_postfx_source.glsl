/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_camera_postfx_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_camera_postfx_source)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, imageSize(output_img)))) {
    return;
  }
  float4 c = texture_load_unbound(input_tx, texel);
  /* NaN -> 0, negative -> 0, Inf -> 65504: one bad pixel must not spread over the image. */
  float3 rgb = float3((c.x > 0.0f) ? min(c.x, 65504.0f) : 0.0f,
                      (c.y > 0.0f) ? min(c.y, 65504.0f) : 0.0f,
                      (c.z > 0.0f) ? min(c.z, 65504.0f) : 0.0f);
  float lum = dot(rgb, float3(0.2126f, 0.7152f, 0.0722f));
  float scale = max(lum - cutoff, 0.0f) / max(lum, 1e-6f);
  imageStore(output_img, texel, float4(rgb * scale, 0.0f));
}
