/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_camera_postfx_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_camera_postfx_upadd)

#include "gpu_shader_compositor_texture_utilities.glsl"

/* Bilinear interpolation at a position in pixel space (pixel centers at integer coordinates),
 * with zero or clamped values outside the image. Must match the CPU path and the reference. */
float4 pfx_upadd_fetch(sampler2D t, int2 p, bool zero_outside)
{
  if (zero_outside) {
    return texture_load(t, p, float4(0.0f));
  }
  return texture_load(t, p);
}

float4 pfx_upadd_bilinear(sampler2D t, float2 pos, bool zero_outside)
{
  float2 f = floor(pos);
  float2 w = pos - f;
  int2 p = int2(f);
  float4 a = pfx_upadd_fetch(t, p, zero_outside);
  float4 b = pfx_upadd_fetch(t, p + int2(1, 0), zero_outside);
  float4 c = pfx_upadd_fetch(t, p + int2(0, 1), zero_outside);
  float4 d = pfx_upadd_fetch(t, p + int2(1, 1), zero_outside);
  return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, imageSize(output_img)))) {
    return;
  }
  float2 pos = (float2(texel) + 0.5f) * 0.5f - 0.5f;
  float4 up = pfx_upadd_bilinear(coarse_tx, pos, false);
  if (has_fine != 0) {
    up += weight * texture_load_unbound(fine_tx, texel);
  }
  imageStore(output_img, texel, up);
}
