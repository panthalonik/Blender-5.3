// Camera bloom / glare post effect, compute shaders. Sections start with "//@ name"; "//@ common"
// is prepended to every other section. Resources (declared by the create info of each shader):
// samplers in_tx / *_tx (texelFetch only), image out_img (RGBA32F, write), push constants as named.
// Pixel centres are at integer coordinates. Must match postfx_ref.py.

//@ common
vec4 pfx_fetch(sampler2D t, ivec2 p, bool zero_outside)
{
  ivec2 sz = textureSize(t, 0);
  if (zero_outside && (p.x < 0 || p.y < 0 || p.x >= sz.x || p.y >= sz.y)) {
    return vec4(0.0);
  }
  return texelFetch(t, clamp(p, ivec2(0), sz - ivec2(1)), 0);
}

vec4 pfx_bilinear(sampler2D t, vec2 pos, bool zero_outside)
{
  vec2 f = floor(pos);
  vec2 w = pos - f;
  ivec2 p = ivec2(f);
  vec4 a = pfx_fetch(t, p, zero_outside);
  vec4 b = pfx_fetch(t, p + ivec2(1, 0), zero_outside);
  vec4 c = pfx_fetch(t, p + ivec2(0, 1), zero_outside);
  vec4 d = pfx_fetch(t, p + ivec2(1, 1), zero_outside);
  return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}

#define PFX_MAX 65504.0

#define PFX_TEXEL \
  ivec2 texel = ivec2(gl_GlobalInvocationID.xy); \
  if (texel.x >= imageSize(out_img).x || texel.y >= imageSize(out_img).y) { \
    return; \
  }

//@ source
// push: float cutoff
void main()
{
  PFX_TEXEL
  vec4 c = texelFetch(in_tx, texel, 0);
  /* NaN -> 0, negative -> 0, Inf (half float overflow, fireflies) -> PFX_MAX: one bad pixel must
   * not spread over the whole image through the blur pyramid. */
  vec3 rgb = vec3((c.r > 0.0) ? min(c.r, PFX_MAX) : 0.0,
                  (c.g > 0.0) ? min(c.g, PFX_MAX) : 0.0,
                  (c.b > 0.0) ? min(c.b, PFX_MAX) : 0.0);
  float lum = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
  float scale = max(lum - cutoff, 0.0) / max(lum, 1e-6);
  imageStore(out_img, texel, vec4(rgb * scale, 0.0));
}

//@ down
void main()
{
  PFX_TEXEL
  ivec2 p = texel * 2;
  vec4 acc = pfx_fetch(in_tx, p, false) + pfx_fetch(in_tx, p + ivec2(1, 0), false) +
             pfx_fetch(in_tx, p + ivec2(0, 1), false) + pfx_fetch(in_tx, p + ivec2(1, 1), false);
  imageStore(out_img, texel, acc * 0.25);
}

//@ blur
// push: int axis
void main()
{
  PFX_TEXEL
  ivec2 d = (axis == 0) ? ivec2(1, 0) : ivec2(0, 1);
  vec4 acc = (pfx_fetch(in_tx, texel - 2 * d, false) + pfx_fetch(in_tx, texel + 2 * d, false)) *
                 (1.0 / 16.0) +
             (pfx_fetch(in_tx, texel - d, false) + pfx_fetch(in_tx, texel + d, false)) *
                 (4.0 / 16.0) +
             pfx_fetch(in_tx, texel, false) * (6.0 / 16.0);
  imageStore(out_img, texel, acc);
}

//@ upadd
// samplers: coarse_tx, fine_tx; push: float weight, int has_fine
void main()
{
  PFX_TEXEL
  vec2 pos = (vec2(texel) + 0.5) * 0.5 - 0.5;
  vec4 up = pfx_bilinear(coarse_tx, pos, false);
  if (has_fine != 0) {
    up += weight * texelFetch(fine_tx, texel, 0);
  }
  imageStore(out_img, texel, up);
}

//@ streak
// push: vec2 dir, float step_len, vec3 inv_len
void main()
{
  PFX_TEXEL
  vec3 acc = vec3(0.0);
  vec3 norm = vec3(0.0);
  for (int j = 0; j <= 3; j++) {
    vec3 wt = exp(-float(j) * step_len * inv_len);
    vec4 v = pfx_bilinear(in_tx, vec2(texel) + float(j) * step_len * dir, true);
    acc += v.rgb * wt;
    norm += wt;
  }
  imageStore(out_img, texel, vec4(acc / norm, 0.0));
}

//@ streak_combine
// samplers: plus_tx, minus_tx, src_tx; push: vec3 norm
void main()
{
  PFX_TEXEL
  vec3 p = texelFetch(plus_tx, texel, 0).rgb;
  vec3 m = texelFetch(minus_tx, texel, 0).rgb;
  vec3 s = texelFetch(src_tx, texel, 0).rgb;
  imageStore(out_img, texel, vec4((norm * (p + m) - s) / (2.0 * norm - 1.0), 0.0));
}

//@ perp
// push: vec2 dir, float spacing
void main()
{
  PFX_TEXEL
  vec4 acc = vec4(0.0);
  float norm = 0.0;
  for (int j = -4; j <= 4; j++) {
    float wt = exp(-0.5 * (float(j) * 0.5) * (float(j) * 0.5));
    acc += wt * pfx_bilinear(in_tx, vec2(texel) + float(j) * spacing * dir, true);
    norm += wt;
  }
  imageStore(out_img, texel, acc / norm);
}

//@ accum
// samplers: acc_tx, in_tx; push: float weight, int first
void main()
{
  PFX_TEXEL
  vec4 acc = (first != 0) ? vec4(0.0) : texelFetch(acc_tx, texel, 0);
  imageStore(out_img, texel, acc + weight * texelFetch(in_tx, texel, 0));
}

//@ combine
// samplers: img_tx, src_tx, bloom_tx, glare_tx; push: float bloom_frac, float glare_frac
void main()
{
  PFX_TEXEL
  vec4 c = texelFetch(img_tx, texel, 0);
  vec3 s = texelFetch(src_tx, texel, 0).rgb;
  vec3 rgb = c.rgb;
  if (bloom_frac > 0.0) {
    rgb += bloom_frac * (texelFetch(bloom_tx, texel, 0).rgb - s);
  }
  if (glare_frac > 0.0) {
    rgb += glare_frac * (texelFetch(glare_tx, texel, 0).rgb - s);
  }
  imageStore(out_img, texel, vec4(max(rgb, vec3(0.0)), c.a));
}
