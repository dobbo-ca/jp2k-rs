# Reference decodes of irreversible 9/7 images

Test data only: 174 small JPEG 2000 codestreams that use the irreversible 9/7 transform, and for each
one the exact samples that the original JJ2000 decoder returns. A decoder that claims the same output
must match them byte for byte; `tests/jj2000.rs` holds `Options::jj2000` to that.

## Files

- `data/NAME.j2k`: the codestream. The images are synthetic, drawn by `generate.py`.
- `data/NAME.raw`: the decoded samples of the image area, with no header: component after component,
  rows top to bottom.
- `data/manifest.tsv`: one line for each image, tab-separated, with a header line: name, width, height,
  components, precision, signedness, sample format of the `.raw` file (`u8`, `s8`, `u16le`, `s16le`;
  `le` is little-endian), sha256 of the `.j2k` file, sha256 of the `.raw` file, and the `opj_compress`
  arguments.

They cover 8, 12 and 16 bits, grey and RGB (with and without the component transform), one RGBA, signed samples,
sizes from 1x1 to 255x193, 1 to 7 resolutions (`-n`), tiles, image and tile origins off zero, several
rates and layers.

## How they were made

The `reference97` workflow (run by hand) runs `generate.py`, compares the result with `data/` and
uploads it. It downloads these tools, pinned by sha256; none of them is in this repository:

- encoder: `opj_compress -I` of the OpenJPEG 2.5.4 release (Linux x86_64);
- decoder: `com.github.jai-imageio:jai-imageio-jpeg2000:1.4.0` from Maven Central, with
  `jai-imageio-core:1.4.0`, on Java 21. It is run as a black box: `Decode.java` uses only the standard
  `javax.imageio` API and copies the raster of `ImageReader.readRaster`, with no colour conversion.

The outputs come from the jai-imageio packaging of the decoder; `org.openmicroscopy:ome-jai:0.1.5`, with its
reader registered by a provider file on the class path, gives the same bytes for all 173 images.

When the image origin is not zero, the raster also covers the area left of and above the image, and is 0
there. `generate.py` checks that and stores the image area only. An 8-bit signed image comes back in a
byte raster; its bytes are two's complement (`s8`).

`generate.py` also decodes every codestream with `opj_decompress` and fails unless the two decodes are
close. They are not meant to be equal.

## Not covered

Reduced-resolution decodes. The standard API has no way to ask this reader for one: it reports one image
and no thumbnails, it cannot set a render size, and source subsampling picks samples from the
full-resolution decode.
