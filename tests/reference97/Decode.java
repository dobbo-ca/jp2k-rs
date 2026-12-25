import java.awt.image.DataBuffer;
import java.awt.image.Raster;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.PrintStream;
import java.nio.file.Files;
import java.util.Arrays;
import javax.imageio.ImageIO;
import javax.imageio.ImageReadParam;
import javax.imageio.ImageReader;
import javax.imageio.stream.ImageInputStream;

/**
 * Decodes every DIR/*.j2k through the javax.imageio reader on the class path and writes the raw raster
 * samples, with no colour conversion: component after component, rows top to bottom, one byte per
 * sample for a byte raster, else two bytes, little-endian. The source subsampling period 1 gives
 * NAME.raw, a period N above 1 gives NAME.sN.raw. DIR/decoded.tsv lists the outputs.
 */
public class Decode {
    static final int[] PERIODS = {1, 2, 4};

    public static void main(String[] args) throws Exception {
        File dir = new File(args[0]);
        File[] files = dir.listFiles((d, n) -> n.endsWith(".j2k"));
        Arrays.sort(files);
        ImageIO.setUseCache(false);
        try (PrintStream list = new PrintStream(new File(dir, "decoded.tsv"), "UTF-8")) {
            for (File f : files) {
                String name = f.getName().substring(0, f.getName().length() - 4);
                for (int period : PERIODS) {
                    String out = name + (period == 1 ? "" : ".s" + period) + ".raw";
                    String row = name + "\t" + period + "\t" + out + "\t";
                    try {
                        list.println(row + decode(f, period, new File(dir, out)));
                    } catch (Exception | Error e) {
                        list.println(row + "failed: " + e.getClass().getName());
                    }
                }
            }
        }
    }

    static String decode(File in, int period, File out) throws Exception {
        ImageReader reader = ImageIO.getImageReadersByFormatName("jpeg2000").next();
        Raster r;
        try (ImageInputStream stream = ImageIO.createImageInputStream(in)) {
            reader.setInput(stream);
            if (period == 1) System.out.println(in.getName() + " images " + reader.getNumImages(true) + " size " + reader.getWidth(0) + "x" + reader.getHeight(0) + " thumbs " + reader.getNumThumbnails(0) + " rendersize " + reader.getDefaultReadParam().canSetSourceRenderSize() + " raster " + reader.canReadRaster() + " tile " + reader.getTileWidth(0) + "x" + reader.getTileHeight(0));
            ImageReadParam param = reader.getDefaultReadParam();
            param.setSourceSubsampling(period, period, 0, 0);
            r = reader.canReadRaster() ? reader.readRaster(0, param) : reader.read(0, param).getRaster();
        } finally {
            reader.dispose();
        }
        int type = r.getSampleModel().getDataType();
        if (type != DataBuffer.TYPE_BYTE && type != DataBuffer.TYPE_USHORT && type != DataBuffer.TYPE_SHORT) {
            throw new IllegalStateException("raster data type " + type);
        }
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        for (int b = 0; b < r.getNumBands(); b++) {
            for (int v : r.getSamples(r.getMinX(), r.getMinY(), r.getWidth(), r.getHeight(), b, (int[]) null)) {
                bytes.write(v);
                if (type != DataBuffer.TYPE_BYTE) {
                    bytes.write(v >> 8);
                }
            }
        }
        Files.write(out.toPath(), bytes.toByteArray());
        String kind = type == DataBuffer.TYPE_BYTE ? "u8" : type == DataBuffer.TYPE_USHORT ? "u16le" : "s16le";
        return r.getWidth() + "\t" + r.getHeight() + "\t" + r.getNumBands() + "\t" + kind;
    }
}
