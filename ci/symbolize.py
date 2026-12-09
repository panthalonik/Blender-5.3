"""Map the blender.exe addresses of a crash log to functions with the linker map file.

usage: python symbolize.py blender.crash.txt blender.map
"""
import bisect, re, sys

crash = open(sys.argv[1], errors="replace").read()
m = re.search(r"^0x([0-9A-Fa-f]+)\s+\S+\s+blender\.exe", crash, re.M)
if not m:
    sys.exit("no blender.exe base in the crash log")
base = int(m.group(1), 16)
addrs = [int(a, 16) for a in re.findall(r"blender\.exe\s+:0x([0-9A-Fa-f]+)", crash)]
exc = re.search(r"Exception Address\s*:\s*0x([0-9A-Fa-f]+)", crash)
if exc:
    addrs.insert(0, int(exc.group(1), 16))

pref = 0x140000000
syms = []
for line in open(sys.argv[2], errors="replace"):
    if line.startswith(" Preferred load address is"):
        pref = int(line.split()[-1], 16)
    p = line.split()
    if len(p) >= 4 and re.fullmatch(r"[0-9a-fA-F]{4}:[0-9a-fA-F]{8}", p[0]) and re.fullmatch(r"[0-9a-fA-F]{16}", p[2]):
        syms.append((int(p[2], 16), p[1], " ".join(p[3:])))
syms.sort()
keys = [s[0] for s in syms]
for a in addrs:
    va = a - base + pref
    i = bisect.bisect_right(keys, va) - 1
    if i >= 0:
        s = syms[i]
        print(f"0x{a:x} rva 0x{a - base:x}: {s[1]} +0x{va - s[0]:x}  [{s[2]}]")
    else:
        print(f"0x{a:x}: ?")
