//! `Options::jj2000` against `tests/reference97`: the samples of every image equal, byte for
//! byte, what the reference decoder returned for it.

use jp2k::{Limits, Options, Plane, Rect};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

struct Image {
    name: String,
    comps: Vec<usize>,
    /// What an unsigned plane adds to a signed sample.
    bias: i32,
    kind: String,
    j2k: Vec<u8>,
    raw: Vec<u8>,
}

fn images() -> Vec<Image> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/reference97/data");
    let list = std::fs::read_to_string(dir.join("manifest.tsv")).unwrap();
    let images: Vec<Image> = list
        .lines()
        .skip(1)
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            Image {
                name: f[0].into(),
                comps: (0..f[3].parse().unwrap()).collect(),
                bias: match f[5] {
                    "signed" => 1 << (f[4].parse::<u32>().unwrap() - 1),
                    _ => 0,
                },
                kind: f[6].into(),
                j2k: std::fs::read(dir.join(format!("{}.j2k", f[0]))).unwrap(),
                raw: std::fs::read(dir.join(format!("{}.raw", f[0]))).unwrap(),
            }
        })
        .collect();
    assert_eq!(images.len(), 174);
    images
}

fn opts(jj2000: bool, max_threads: usize) -> Options {
    Options {
        jj2000,
        limits: Limits {
            max_threads,
            ..Limits::default()
        },
        ..Options::default()
    }
}

fn planes(i: &Image, o: &Options) -> Vec<Plane> {
    jp2k::decode_components(&i.j2k, &i.comps, o, &AtomicBool::new(false))
        .unwrap_or_else(|e| panic!("{}: {e}", i.name))
}

/// The planes in the format of the `.raw` files.
fn raw(i: &Image, planes: &[Plane]) -> Vec<u8> {
    let samples = planes.iter().flat_map(|p| &p.pix);
    let le = samples.flat_map(|&v| (v as i32 - i.bias).to_le_bytes()[..2].to_vec());
    match i.kind.as_str() {
        "u8" | "s8" => le.step_by(2).collect(),
        _ => le.collect(),
    }
}

#[test]
fn equals_the_reference_decoder() {
    let mut default_differs = 0;
    for i in images() {
        for threads in [1, 4] {
            let got = raw(&i, &planes(&i, &opts(true, threads)));
            assert!(got == i.raw, "{} on {threads} threads", i.name);
        }
        default_differs += (raw(&i, &planes(&i, &opts(false, 1))) != i.raw) as usize;
    }
    assert!(default_differs > 100, "{default_differs}");
}

/// A region is computed on windows, whose origins need not have the parity of the resolution's.
#[test]
fn region_is_a_crop_of_the_whole() {
    let (o, cancel) = (opts(true, 1), AtomicBool::new(false));
    let mut compared = 0;
    for i in images() {
        for reduce in [0, 1] {
            let region = |x0, y0, w, h| {
                let r = Rect {
                    x0,
                    y0,
                    x1: x0 + w,
                    y1: y0 + h,
                };
                jp2k::decode_region_components(&i.j2k, r, reduce, &i.comps, &o, &cancel)
            };
            let Ok(full) = region(0, 0, 1 << 20, 1 << 20) else {
                assert_eq!(reduce, 1, "{}", i.name); // no such resolution
                continue;
            };
            for (x, y) in [(15, 16), (16, 15), (21, 22), (30, 31), (38, 39)] {
                // Outside a small image: an error.
                let Ok(part) = region(x, y, 9, 10) else {
                    continue;
                };
                for (p, f) in part.iter().zip(&full) {
                    let (r, b) = (p.bounds, f.bounds);
                    for (n, row) in p.pix.chunks((r.x1 - r.x0) as usize).enumerate() {
                        let y = (r.y0 - b.y0) as usize + n;
                        let at = y * (b.x1 - b.x0) as usize + (r.x0 - b.x0) as usize;
                        assert_eq!(row, &f.pix[at..at + row.len()], "{} {r:?} {n}", i.name);
                        compared += row.len();
                    }
                }
            }
        }
    }
    assert!(compared > 100_000, "{compared}");
}
