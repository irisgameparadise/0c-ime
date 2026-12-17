"""Bit reference for binary16 → binary32, and the check of qsel_f16_to_f32.

Recomputes all 65536 patterns. Finite values, both zeros and both infinities
must match bit for bit. Quiet NaNs must match bit for bit (payload in the high
10 bits, low 13 bits clear). A signaling NaN may either keep that payload or
be quieted by setting binary32 bit 22 and no other bit. The scalar path keeps
the payload. F16C and AArch64 vcvt_f32_f16 quiet it. A mix of the two, or any
other difference, fails.

How this was meant to be run
- x86 or any host without NEON: build qsel_f16_test.c as plain C (no -mavx2)
  and pass that executable here. The converter is the static inline in qsel_f16.h.
- Same x86 host, optional: build qsel_f16_f16c_test.c with AVX2+F16C and pass
  it as --f16c. That compares the scalar with _mm256_cvtph_ps. It does not
  execute the NEON body.
- AArch64: build the same qsel_f16_test. The library body then uses
  vcvt_f32_f16. This script still accepts only the signaling-NaN quieting
  described above. A cross compile to assembly is not that run.

Cross compile (assembly only, not execution), from this directory:

  clang --target=aarch64-linux-gnu -O2 -std=c11 -S -o qsel_f16.s qsel_f16_neon.c

where qsel_f16_neon.c only includes qsel_f16.h and calls qsel_f16_to_f32.
qsel_f16.s must contain fcvtl. Pass it as --neon-asm. Do not read a successful
cross compile as an AArch64 execution.
"""

import argparse
import struct
import subprocess
import sys


def ref_bits(h):
    sign = (h & 0x8000) << 16
    exp = (h >> 10) & 31
    man = h & 1023
    if exp == 0:
        if man == 0:
            return sign
        biased = 113
        while (man & 0x400) == 0:
            man <<= 1
            biased -= 1
        man &= 1023
        return sign | (biased << 23) | (man << 13)
    if exp == 31:
        return sign | 0x7F800000 | (man << 13)
    return sign | ((exp + 112) << 23) | (man << 13)


def signaling(h):
    exp = (h >> 10) & 31
    man = h & 1023
    return exp == 31 and man != 0 and (man & 0x200) == 0


KNOWN = {
    0x0000: 0x00000000,
    0x8000: 0x80000000,
    0x3C00: 0x3F800000,
    0xBC00: 0xBF800000,
    0x4000: 0x40000000,
    0x7C00: 0x7F800000,
    0xFC00: 0xFF800000,
    0x0001: 0x33800000,
    0x0400: 0x38800000,
    0x7BFF: 0x477FE000,
    0x7E00: 0x7FC00000,
    0x7C01: 0x7F802000,
}


def self_check():
    bad = 0
    for h, want in KNOWN.items():
        got = ref_bits(h)
        if got != want:
            print(f"reference half 0x{h:04x} -> 0x{got:08x}, wanted 0x{want:08x}", file=sys.stderr)
            bad += 1
    # 65504 is the largest finite binary16, and 2^-24 is the smallest positive one.
    if struct.unpack("<f", struct.pack("<I", ref_bits(0x7BFF)))[0] != 65504.0:
        print("reference did not produce 65504", file=sys.stderr)
        bad += 1
    if struct.unpack("<f", struct.pack("<I", ref_bits(0x0001)))[0] != 2.0**-24:
        print("reference did not produce 2^-24", file=sys.stderr)
        bad += 1
    return bad


def compare_dump(path):
    data = open(path, "rb").read()
    if len(data) != 65536 * 4:
        print(f"{path}: expected {65536 * 4} bytes, got {len(data)}", file=sys.stderr)
        return 1
    got = struct.unpack("<65536I", data)
    mismatch = 0
    snan = 0
    snan_kept = 0
    snan_quiet = 0
    for h, bits in enumerate(got):
        want = ref_bits(h)
        if not signaling(h):
            if bits != want:
                mismatch += 1
                if mismatch <= 8:
                    print(f"half 0x{h:04x} dump 0x{bits:08x} reference 0x{want:08x}", file=sys.stderr)
        else:
            snan += 1
            if bits == want:
                snan_kept += 1
            elif bits == (want | 0x00400000):
                snan_quiet += 1
            else:
                mismatch += 1
                if mismatch <= 8:
                    print(f"snan 0x{h:04x} dump 0x{bits:08x} reference 0x{want:08x}", file=sys.stderr)
    if snan_kept and snan_quiet:
        print("signaling NaNs were neither all kept nor all quieted", file=sys.stderr)
        return 1
    if mismatch or snan != 1022:
        print(f"mismatch={mismatch} snan={snan} kept={snan_kept} quiet={snan_quiet}", file=sys.stderr)
        return 1
    mode = "scalar payload kept" if snan_kept else "hardware quieted signaling NaN"
    print(f"f16 bits: 65536 patterns, {mode}, signaling NaN {snan}")
    return 0


def check_f16c(exe):
    proc = subprocess.run([exe], check=False, capture_output=True, text=True)
    sys.stdout.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    if proc.returncode != 0:
        print(f"f16c check exit {proc.returncode}", file=sys.stderr)
        return 1
    fields = {}
    for line in proc.stdout.splitlines():
        if line.startswith("f16c ") and "=" in line:
            key, value = line.split("=", 1)
            fields[key] = int(value)
    need = ("f16c non_nan_mismatch", "f16c qnan_mismatch", "f16c snan", "f16c snan_quiet_bit", "f16c snan_other")
    if any(name not in fields for name in need):
        print("f16c check did not report every counter", file=sys.stderr)
        return 1
    if fields["f16c non_nan_mismatch"] or fields["f16c qnan_mismatch"] or fields["f16c snan_other"]:
        return 1
    if fields["f16c snan"] != 1022 or fields["f16c snan_quiet_bit"] != 1022:
        print("f16c signaling-NaN count was not 1022 quieted", file=sys.stderr)
        return 1
    print("f16c: scalar matches _mm256_cvtph_ps except 1022 quieted signaling NaNs")
    return 0


def check_neon_asm(path):
    text = open(path, "r", encoding="utf-8", errors="replace").read().lower()
    if "fcvtl" not in text and "\nfcvt " not in text and "\tfcvt " not in text and " fcvt " not in text:
        print(f"{path}: no fcvt/fcvtl instruction; this is not the NEON convert", file=sys.stderr)
        return 1
    print(f"neon asm: {path} contains an fcvt instruction (not executed)")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", help="qsel_f16_test executable; it writes the dump given as its argument")
    parser.add_argument("--dump", help="existing little-endian dump of 65536 binary32 patterns")
    parser.add_argument("--f16c", help="qsel_f16_f16c_test executable (x86 F16C cross-check)")
    parser.add_argument("--neon-asm", help="AArch64 assembly of a caller of qsel_f16_to_f32; checked for fcvt, not executed")
    args = parser.parse_args()
    bad = self_check()
    dump = args.dump
    if args.exe:
        if not dump:
            print("--exe needs --dump", file=sys.stderr)
            return 2
        proc = subprocess.run([args.exe, dump], check=False)
        if proc.returncode != 0:
            print(f"{args.exe} exit {proc.returncode}", file=sys.stderr)
            return proc.returncode or 1
    if dump:
        bad |= compare_dump(dump)
    elif not args.f16c and not args.neon_asm:
        print("reference self-check only (no dump)")
    if args.f16c:
        bad |= check_f16c(args.f16c)
    if args.neon_asm:
        bad |= check_neon_asm(args.neon_asm)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
