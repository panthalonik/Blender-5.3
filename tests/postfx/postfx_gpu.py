"""GPU driver for the post effect shaders via Blender's Python gpu module (prototype of the C++ code).

Runs the shaders of postfx_shaders.glsl in the same order as postfx_ref.apply().
"""
import math
import os

import gpu
import numpy as np

import postfx_ref as R

HERE = os.path.dirname(os.path.abspath(__file__))

# shader name -> (samplers, push constants (type, name))
LAYOUT = {
    "source": (["in_tx"], [("FLOAT", "cutoff")]),
    "down": (["in_tx"], []),
    "blur": (["in_tx"], [("INT", "axis")]),
    "upadd": (["coarse_tx", "fine_tx"], [("FLOAT", "weight"), ("INT", "has_fine")]),
    "streak": (["in_tx"], [("VEC2", "dir"), ("FLOAT", "step_len"), ("VEC3", "inv_len")]),
    "streak_combine": (["plus_tx", "minus_tx", "src_tx"], [("VEC3", "norm")]),
    "perp": (["in_tx"], [("VEC2", "dir"), ("FLOAT", "spacing")]),
    "accum": (["acc_tx", "in_tx"], [("FLOAT", "weight"), ("INT", "first")]),
    "combine": (["img_tx", "src_tx", "bloom_tx", "glare_tx"],
                [("FLOAT", "bloom_frac"), ("FLOAT", "glare_frac")]),
}


def load_sources():
    text = open(os.path.join(HERE, "postfx_shaders.glsl")).read()
    sections = {}
    name = None
    for line in text.splitlines(keepends=True):
        if line.startswith("//@ "):
            name = line[4:].strip()
            sections[name] = ""
        elif name:
            sections[name] += line
    common = sections.pop("common")
    return {k: common + v for k, v in sections.items()}


class Shaders:
    def __init__(self):
        if hasattr(gpu, "init"):
            try:
                gpu.init()   # background mode: create the GPU context
            except Exception as exc:
                print("gpu.init:", exc)
        src = load_sources()
        self.sh = {}
        for name, (samplers, pushes) in LAYOUT.items():
            info = gpu.types.GPUShaderCreateInfo()
            info.local_group_size(16, 16)
            for i, s in enumerate(samplers):
                info.sampler(i, 'FLOAT_2D', s)
            info.image(0, 'RGBA32F', 'FLOAT_2D', "out_img", qualifiers={'WRITE'})
            for t, n in pushes:
                info.push_constant(t, n)
            info.compute_source(src[name])
            self.sh[name] = gpu.shader.create_from_info(info)

    def run(self, name, out, samplers=(), **push):
        sh = self.sh[name]
        sh.bind()
        names = LAYOUT[name][0]
        for n, tex in zip(names, samplers):
            sh.uniform_sampler(n, tex)
        sh.image("out_img", out)
        for t, n in LAYOUT[name][1]:
            v = push[n]
            if t == "INT":
                sh.uniform_int(n, int(v))
            else:
                sh.uniform_float(n, v)
        w, h = out.width, out.height
        gpu.compute.dispatch(sh, (w + 15) // 16, (h + 15) // 16, 1)


def tex(w, h, data=None):
    if data is None:
        return gpu.types.GPUTexture((w, h), format='RGBA32F')
    buf = gpu.types.Buffer('FLOAT', w * h * 4, np.ascontiguousarray(data, np.float32).ravel())
    return gpu.types.GPUTexture((w, h), format='RGBA32F', data=buf)


def read(t):
    buf = t.read()
    buf.dimensions = t.width * t.height * 4
    return np.array(buf, dtype=np.float32).reshape(t.height, t.width, 4)


def apply(sh, img, film, p):
    h, w = img.shape[:2]
    fb, fg = R.fractions(p)
    src_img = tex(w, h, img)
    if fb <= 0 and fg <= 0:
        return img.copy()
    s = tex(w, h)
    sh.run("source", s, [src_img], cutoff=p.cutoff)

    bloom = None
    if fb > 0:
        k0, k1 = R.bloom_levels(w, h, film, p)
        weight = 1.0 / (k1 - k0 + 1)
        levels = [s]
        for _ in range(k1):
            lw, lh = (levels[-1].width + 1) // 2, (levels[-1].height + 1) // 2
            nxt = tex(lw, lh)
            sh.run("down", nxt, [levels[-1]])
            levels.append(nxt)
        blurred = {}
        for k in range(k0, k1 + 1):
            lw, lh = levels[k].width, levels[k].height
            tmp = tex(lw, lh)
            sh.run("blur", tmp, [levels[k]], axis=0)
            b = tex(lw, lh)
            sh.run("blur", b, [tmp], axis=1)
            blurred[k] = b
        # acc at k1 = weight * blurred[k1]: accum with first=1
        acc = tex(levels[k1].width, levels[k1].height)
        sh.run("accum", acc, [blurred[k1], blurred[k1]], weight=weight, first=1)
        for k in range(k1 - 1, -1, -1):
            nxt = tex(levels[k].width, levels[k].height)
            fine = blurred.get(k)
            sh.run("upadd", nxt, [acc, fine if fine is not None else acc], weight=weight,
                   has_fine=fine is not None)
            acc = nxt
        bloom = acc

    glare = None
    if fg > 0:
        length = max(R.GLARE_LENGTH * p.spread_end * film, 0.5)
        lens = R.spectral_lengths(length, p)
        inv_len = [1.0 / L for L in lens]
        passes = R.streak_passes(max(lens))
        norm = [float(v) for v in R.streak_norm(passes, inv_len)]
        sigma = p.glare_blur * film
        dirs = R.ray_dirs(p)
        pa, pb, line, tmp = tex(w, h), tex(w, h), tex(w, h), tex(w, h)
        ga, gb = tex(w, h), tex(w, h)
        first = True
        for d in dirs:
            results = []
            for sign in (1.0, -1.0):
                cur = s
                for i in range(passes):
                    out = pa if cur is not pa else pb
                    sh.run("streak", out, [cur], dir=(sign * d[0], sign * d[1]),
                           step_len=float(4 ** i), inv_len=inv_len)
                    cur = out
                # keep the result of this side
                keep = tex(w, h)
                sh.run("accum", keep, [cur, cur], weight=1.0, first=1)
                results.append(keep)
            sh.run("streak_combine", line, [results[0], results[1], s], norm=norm)
            cur = line
            if sigma > 0.3:
                sh.run("perp", tmp, [line], dir=(d[1], -d[0]), spacing=sigma * 0.5)
                cur = tmp
            sh.run("accum", gb, [ga, cur], weight=1.0 / len(dirs), first=first)
            ga, gb = gb, ga
            first = False
        glare = ga

    out = tex(w, h)
    sh.run("combine", out, [src_img, s, bloom if bloom is not None else s,
                            glare if glare is not None else s], bloom_frac=fb, glare_frac=fg)
    return read(out)
