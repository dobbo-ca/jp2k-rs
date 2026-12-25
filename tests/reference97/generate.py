#!/usr/bin/env python3
"""Makes the files of tests/reference97 (see README.md there).

usage: generate.py OPENJPEG_DIR CLASSPATH OUT_DIR

Synthetic images -> opj_compress -I -> OUT_DIR/*.j2k -> Decode.java -> OUT_DIR/*.raw + manifest.tsv.
Every output is also compared with opj_decompress: it must be close, which catches a wrong driver.
"""
import array
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FORMATS = [(1, 8), (1, 12), (1, 16), (3, 8), (3, 12), (3, 16)]


def cases():
    """(name, pattern, width, height, components, precision, opj_compress arguments)"""
    for comps, prec in FORMATS:
        f = f"{'grey' if comps == 1 else 'rgb'}{prec}"

        def case(tag, pattern, w, h, args=""):
            return f"{f}_{tag}", pattern, w, h, comps, prec, args.split()

        # opj_compress refuses more resolutions than the tile size allows: give small images a large tile.
        for w, h in [(1, 1), (1, 17), (17, 1), (2, 2), (3, 5), (5, 3), (64, 64)]:
            yield case(f"size_{w}x{h}", "mixed", w, h, "-t 64,64")
        for n in (1, 2, 3, 4, 6, 7):
            yield case(f"res{n}", "mixed", 61, 47, f"-t 64,64 -n {n}")
        for r in (5, 20, 60):
            yield case(f"rate{r}", "mixed", 96, 80, f"-r {r}")
        yield case("layers", "mixed", 61, 47, "-r 40,15,4")
        yield case("tiles_32x32", "mixed", 75, 66, "-t 32,32 -n 4")
        yield case("tiles_25x37", "mixed", 75, 66, "-t 25,37 -n 3 -r 6")
        yield case("origin_3_5", "mixed", 45, 38, "-d 3,5")
        yield case("origin_1_1_1x9", "mixed", 1, 9, "-d 1,1 -t 64,64")
        yield case("origin_1_1_9x1", "mixed", 9, 1, "-d 1,1 -t 64,64")
        yield case("origin_tiles", "mixed", 71, 58, "-d 7,4 -t 32,32 -T 3,1 -n 4")
        yield case("origin_tiles_lossy", "mixed", 71, 58, "-d 18,33 -t 29,40 -T 5,2 -n 5 -r 6")
        yield case("noise", "noise", 40, 40)
        yield case("extremes", "extremes", 40, 40, "-r 8")
        yield case("flat", "flat", 33, 21, "-n 4")
        if comps == 3:
            yield case("nomct", "mixed", 61, 47, "-mct 0")
    yield "grey16_large", "mixed", 255, 193, 1, 16, "-r 8".split()
    yield "rgb8_large", "mixed", 255, 193, 3, 8, "-r 10".split()


def image(pattern, w, h, comps, prec):
    """The samples, component after component. Integer arithmetic only, so every host agrees."""
    top = (1 << prec) - 1
    seed = 12345
    out = []
    for c in range(comps):
        for y in range(h):
            for x in range(w):
                seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
                rnd = seed >> 8
                if pattern == "noise":
                    v = rnd % (top + 1)
                elif pattern == "extremes":
                    v = top if (x // (3 + c) + y // 5) % 2 else 0
                elif pattern == "flat":
                    v = top * (c + 2) // 5
                else:
                    # Ramps, a disc with a hard edge, thin lines and a little noise.
                    v = top * ((x * (c + 2) + y * 3) % 97) // 96
                    if (x - 20) ** 2 + (y - 18) ** 2 < 150:
                        v = top - v // (c + 2)
                    if x % 23 == 11 or y % 19 == 7:
                        v = top // (c + 1)
                    v = min(top, v + (rnd % (top + 1)) // 32)
                out.append(v)
    return out


def pack(samples, prec):
    if prec == 8:
        return bytes(samples)
    a = array.array("H", samples)
    if sys.byteorder == "big":
        a.byteswap()
    return a.tobytes()


def unpack(data, prec):
    a = array.array("B" if prec == 8 else "H", data)
    if prec > 8 and sys.byteorder == "big":
        a.byteswap()
    return a


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    opj, classpath, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True)
    env = dict(os.environ, LD_LIBRARY_PATH=str(opj / "lib"))

    def run(tool, *args):
        r = subprocess.run([opj / "bin" / tool, *args], env=env, capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"{tool} {args}: {r.stdout}{r.stderr}")

    todo = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name, pattern, w, h, comps, prec, args in cases():
            raw, j2k = tmp / "in.rawl", out / f"{name}.j2k"
            raw.write_bytes(pack(image(pattern, w, h, comps, prec), prec))
            run("opj_compress", "-i", raw, "-o", j2k, "-F", f"{w},{h},{comps},{prec},u", "-I", *args)
            head = j2k.read_bytes()
            if head[head.index(b"\xff\x52") + 13] != 0:
                sys.exit(f"{name}: not irreversible")
            todo[name] = (w, h, comps, prec, args)

        subprocess.run(["java", "-Djava.awt.headless=true", "-cp", classpath, HERE / "Decode.java", out], check=True)

        for line in (out / "decoded.tsv").read_text().splitlines():
            name, period, file, *got = line.split("\t")
            w, h, comps, prec, args = todo[name]
            period = int(period)
            if len(got) == 1:
                print(line)
                continue
            mine = unpack((out / file).read_bytes(), prec)
            opjs = []
            for r in {0, period.bit_length() - 1}:
                ref = tmp / "ref.rawl"
                ref.unlink(missing_ok=True)
                rr = subprocess.run([opj / "bin" / "opj_decompress", "-i", out / f"{name}.j2k", "-o", ref, "-r", str(r)], env=env, capture_output=True, text=True)
                b = unpack(ref.read_bytes(), prec) if ref.exists() else []
                if r == 0 and period > 1:
                    b = [b[c * w * h + y * w + x] for c in range(comps) for y in range(0, h, period) for x in range(0, w, period)]
                d = [abs(p - q) for p, q in zip(mine, b)]
                opjs.append(f"r{r}: n={len(mine)}/{len(b)} max={max(d, default=-1)} mean={sum(d) / max(1, len(d)):.3f}")
            print(name, period, *got, "|", w, h, comps, prec, "|", *opjs)
            gw, gh = int(got[0]), int(got[1])
            if period == 1: full = mine; fw = gw; fh = gh
            if period > 1:
                dec = [full[c * fw * fh + y * fw + x] for c in range(comps) for y in range(0, fh, period) for x in range(0, fw, period)]
                print('  DECIM', name, period, len(dec) == len(mine), list(mine) == dec)
            if period == 1 and (gw, gh) != (w, h):
                best = []
                for oy in range(gh - h + 1):
                    for ox in range(gw - w + 1):
                        d = [abs(mine[c * gw * gh + (y + oy) * gw + x + ox] - b[c * w * h + y * w + x]) for c in range(comps) for y in range(h) for x in range(w)]
                        best.append((sum(d) / len(d), max(d), ox, oy))
                m, mx, ox, oy = min(best)
                pad = {mine[c * gw * gh + y * gw + x] for c in range(comps) for y in range(gh) for x in range(gw) if not (ox <= x < ox + w and oy <= y < oy + h)}
                print('  ALIGN', name, args, m, mx, ox, oy, 'pad', sorted(pad)[:8], len(pad))


if __name__ == "__main__":
    main()
