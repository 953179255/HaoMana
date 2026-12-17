"""Extract native device ELF(s) and .ze_info metadata from a SYCL offload image.

The SYCL AOT image may contain one ELF per kernel. The output container is:
    u32 count, then for each ELF: u64 length, ELF bytes.
"""
import re
import struct
import sys

img_path, bin_path, yaml_path = sys.argv[1], sys.argv[2], sys.argv[3]
d = open(img_path, "rb").read()
offs = [m.start() for m in re.finditer(b"\x7fELF", d)]
if not offs:
    raise SystemExit("no ELF found in device image")

blobs = []
yamls = []
for o in offs:
    e = d[o:]
    shoff = struct.unpack_from("<Q", e, 40)[0]
    shentsize = struct.unpack_from("<H", e, 58)[0]
    shnum = struct.unpack_from("<H", e, 60)[0]
    shstrndx = struct.unpack_from("<H", e, 62)[0]
    secs = []
    for i in range(shnum):
        off = shoff + i * shentsize
        vals = struct.unpack_from("<IIQQQQIIQQ", e, off)
        secs.append(vals)
    end = shoff + shnum * shentsize
    for s in secs:
        if s[1] != 8:  # SHT_NOBITS
            end = max(end, s[4] + s[5])
    shstr = secs[shstrndx]
    strtab = e[shstr[4]:shstr[4] + shstr[5]]
    ze = b""
    for s in secs:
        end_name = strtab.find(b"\0", s[0])
        name = strtab[s[0]:end_name].decode()
        if name == ".ze_info":
            ze = e[s[4]:s[4] + s[5]]
            break
    if not ze:
        raise SystemExit("no .ze_info section")
    blobs.append(e[:end])
    yamls.append(ze.decode("utf-8", "replace"))

with open(bin_path, "wb") as f:
    f.write(struct.pack("<I", len(blobs)))
    for b in blobs:
        f.write(struct.pack("<Q", len(b)))
        f.write(b)

yaml = "\n".join(yamls)
open(yaml_path, "w", encoding="utf-8").write(yaml)
print(f"[xmx_extract] {len(blobs)} ELF(s), total {sum(len(b) for b in blobs)} bytes")
for line in yaml.splitlines():
    st = line.strip()
    if st.startswith("- name:") or "arg_index:" in st or "type_name:" in st or "index:" in st:
        print(st)
