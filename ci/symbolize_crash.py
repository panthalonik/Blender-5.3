"""Functions of blender.exe addresses from a Blender crash log, with the linker map of that build.

usage: python symbolize_crash.py crash.txt blender.map
       python symbolize_crash.py --rva 0xE84769,0x123 blender.map
"""
import bisect, re, sys

args = sys.argv[1:]
rvas = []
if args[0] == "--rva":
    rvas = [int(x, 16) for x in args[1].split(",") if x]
    map_path = args[2]
else:
    text = open(args[0], errors="replace").read()
    base = re.search(r"(0x[0-9A-Fa-f]+)\s+\S+\s+blender\.exe", text)
    base = int(base.group(1), 16) if base else None
    for m in re.finditer(r"blender\.exe\s*:(0x[0-9A-Fa-f]+)", text):
        if base:
            rvas.append(int(m.group(1), 16) - base)
    map_path = args[1]

pref = 0x140000000
syms = []
for line in open(map_path, errors="replace"):
    if line.startswith(" Preferred load address is"):
        pref = int(line.split()[-1], 16)
    p = line.split()
    if len(p) >= 4 and re.fullmatch(r"[0-9a-fA-F]{4}:[0-9a-fA-F]{8}", p[0]) and re.fullmatch(r"[0-9a-fA-F]{16}", p[2]):
        syms.append((int(p[2], 16), p[1], p[-1]))
syms.sort()
keys = [s[0] for s in syms]
for rva in rvas:
    i = bisect.bisect_right(keys, pref + rva) - 1
    if i < 0:
        print(f"RVA 0x{rva:x}: ?")
        continue
    s = syms[i]
    print(f"RVA 0x{rva:x}: {s[1]}+0x{pref + rva - s[0]:x} [{s[2]}]")
