/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_camera_postfx_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_camera_postfx_streak)

#include "gpu_shader_compositor_texture_utilities.glsl"

/* Bilinear interpolation at a position in pixel space (pixel centers at integer coordinates),
 * with zero or clamped values outside the image. Must match the CPU path and the reference. */
float4 pfx_streak_fetch(sampler2D t, int2 p, bool zero_outside)
{
  if (zero_outside) {
    return texture_load(t, p, float4(0.0f));
  }
  return texture_load(t, p);
}

float4 pfx_streak_bilinear(sampler2D t, float2 pos, bool zero_outside)
{
  float2 f = floor(pos);
  float2 w = pos - f;
  int2 p = int2(f);
  float4 a = pfx_streak_fetch(t, p, zero_outside);
  float4 b = pfx_streak_fetch(t, p + int2(1, 0), zero_outside);
  float4 c = pfx_streak_fetch(t, p + int2(0, 1), zero_outside);
  float4 d = pfx_streak_fetch(t, p + int2(1, 1), zero_outside);
  return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, imageSize(output_img)))) {
    return;
  }
  float3 acc = float3(0.0f);
  float3 norm = float3(0.0f);
  for (int j = 0; j <= 3; j++) {
    float3 wt = exp(-float(j) * step_len * inv_len);
    float4 v = pfx_streak_bilinear(input_tx, float2(texel) + float(j) * step_len * dir, true);
    acc += v.xyz * wt;
    norm += wt;
  }
  imageStore(output_img, texel, float4(acc / norm, 0.0f));
}
