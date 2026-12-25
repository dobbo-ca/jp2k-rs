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
COLUMNS = ("name", "width", "height", "components", "precision", "signedness", "samples", "j2k_sha256", "raw_sha256", "opj_compress")


def cases():
    """(name, pattern, width, height, components, precision, u or s, opj_compress arguments)"""
    for comps, prec in FORMATS:
        f = f"{'grey' if comps == 1 else 'rgb'}{prec}"

        def case(tag, pattern, w, h, args="", sign="u"):
            return f"{f}_{tag}", pattern, w, h, comps, prec, sign, args.split()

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
        yield case("signed", "mixed", 61, 47, sign="s")
        if comps == 3:
            yield case("nomct", "mixed", 61, 47, "-mct 0")
    yield "grey16_large", "mixed", 255, 193, 1, 16, "u", "-r 8".split()
    yield "rgb8_large", "mixed", 255, 193, 3, 8, "u", "-r 10".split()
    yield "rgba8", "mixed", 61, 47, 4, 8, "u", []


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


def unpack(data, kind):
    a = array.array({"u8": "B", "s8": "b", "u16le": "H", "s16le": "h"}[kind], data)
    if a.itemsize == 2 and sys.byteorder == "big":
        a.byteswap()
    return a


def pack(samples, kind):
    a = array.array({"u8": "B", "s8": "b", "u16le": "H", "s16le": "h"}[kind], samples)
    if a.itemsize == 2 and sys.byteorder == "big":
        a.byteswap()
    return a.tobytes()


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

    rows = ["\t".join(COLUMNS)]
    identical = 0
    with tempfile.TemporaryDirectory() as tmp:
        raw, listing = Path(tmp) / "image.rawl", Path(tmp) / "decoded.tsv"
        todo = {}
        for name, pattern, w, h, comps, prec, sign, args in cases():
            j2k = out / f"{name}.j2k"
            kind = f"{sign}8" if prec == 8 else f"{sign}16le"
            low = 1 << (prec - 1) if sign == "s" else 0
            raw.write_bytes(pack([v - low for v in image(pattern, w, h, comps, prec)], kind))
            run("opj_compress", "-i", raw, "-o", j2k, "-F", f"{w},{h},{comps},{prec},{sign}", "-I", *args)
            data = j2k.read_bytes()
            if data[data.index(b"\xff\x52") + 13] != 0:  # COD: the wavelet transform
                sys.exit(f"{name}: not the irreversible transform")
            todo[name] = (w, h, comps, prec, sign, kind, args)

        subprocess.run(["java", "-Djava.awt.headless=true", "-cp", classpath, HERE / "Decode.java", out, listing], check=True)

        for line in listing.read_text().splitlines():
            name, rw, rh, bands, got = line.split("\t")
            rw, rh = int(rw), int(rh)
            w, h, comps, prec, sign, kind, args = todo.pop(name)
            j2k, file = out / f"{name}.j2k", out / f"{name}.raw"
            # The raster starts at the origin of the reference grid. Keep the image area; the rest is 0.
            x0, y0 = map(int, args[args.index("-d") + 1].split(",")) if "-d" in args else (0, 0)
            if (rw, rh, int(bands)) != (x0 + w, y0 + h, comps):
                sys.exit(f"{name}: raster {rw}x{rh}x{bands}")
            if (sign, got) == ("s", "u8"):
                got = "s8"  # a byte raster has no sign: the bytes are two's complement
            raster = unpack(file.read_bytes(), got)
            mine = [raster[(c * rh + y) * rw + x] for c in range(comps) for y in range(y0, rh) for x in range(x0, rw)]
            if sum(map(abs, mine)) != sum(map(abs, raster)):
                sys.exit(f"{name}: samples outside the image area")
            file.write_bytes(pack(mine, got))

            run("opj_decompress", "-i", j2k, "-o", raw)
            ref = unpack(raw.read_bytes(), kind)
            if sign == "s":  # opj_decompress leaves the bits above the precision 0
                ref = [v - (1 << prec) if v >= 1 << (prec - 1) else v for v in ref]
            diff = [abs(a - b) for a, b in zip(mine, ref, strict=True)]
            print(f"{name}: {got}, against opj_decompress: max {max(diff)}, mean {sum(diff) / len(diff):.3f}")
            if max(diff) > 8 or sum(diff) / len(diff) > 1.5:
                sys.exit(f"{name}: not close to opj_decompress")
            identical += max(diff) == 0
            rows.append("\t".join(map(str, (
                name, w, h, comps, prec, {"u": "unsigned", "s": "signed"}[sign], got, sha256(j2k), sha256(file), " ".join(["-I", *args])))))
    if todo or identical == len(rows) - 1:
        sys.exit(f"not decoded: {list(todo)}, or every output is opj_decompress's")
    (out / "manifest.tsv").write_text("\n".join(rows) + "\n")
    print(f"{len(rows) - 1} images, {identical} equal to opj_decompress")


if __name__ == "__main__":
    main()
