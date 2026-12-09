"""Replace `blender+0x...` offsets in a debugger stack dump with functions from the linker map.

usage: python symbolize_rva.py dump.txt blender.map
"""
import bisect, re, sys

pref = 0x140000000
syms = []
for line in open(sys.argv[2], errors="replace"):
    if line.startswith(" Preferred load address is"):
        pref = int(line.split()[-1], 16)
    p = line.split()
    if len(p) >= 4 and re.fullmatch(r"[0-9a-fA-F]{4}:[0-9a-fA-F]{8}", p[0]) and re.fullmatch(r"[0-9a-fA-F]{16}", p[2]):
        syms.append((int(p[2], 16), p[1], p[-1]))
syms.sort()
keys = [s[0] for s in syms]


def sym(m):
    rva = int(m.group(1), 16)
    i = bisect.bisect_right(keys, pref + rva) - 1
    if i < 0:
        return m.group(0)
    s = syms[i]
    return f"{s[1]}+0x{pref + rva - s[0]:x} [{s[2]}]"


for line in open(sys.argv[1], errors="replace"):
    print(re.sub(r"blender(?:_[0-9a-f]+)?\+0x([0-9a-fA-F]+)", sym, line.rstrip()))
