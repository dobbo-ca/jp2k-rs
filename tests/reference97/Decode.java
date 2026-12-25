import java.awt.image.DataBuffer;
import java.awt.image.Raster;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.PrintStream;
import java.nio.file.Files;
import java.util.Arrays;
import javax.imageio.ImageIO;
import javax.imageio.ImageReader;
import javax.imageio.stream.ImageInputStream;

/**
 * Decodes every DIR/*.j2k through the javax.imageio reader on the class path and writes the whole raw
 * raster, with no colour conversion, to NAME.raw: component after component, rows top to bottom, one
 * byte per sample for a byte raster, else two bytes, little-endian. Writes one line for each file to LIST:
 * name, raster width, height, bands, sample type (tab-separated).
 */
public class Decode {
    public static void main(String[] args) throws Exception {
        File[] files = new File(args[0]).listFiles((d, n) -> n.endsWith(".j2k"));
        Arrays.sort(files);
        ImageIO.setUseCache(false);
        try (PrintStream list = new PrintStream(new File(args[1]), "UTF-8")) {
            for (File f : files) {
                String name = f.getName().substring(0, f.getName().length() - 4);
                list.println(name + "\t" + decode(f, new File(f.getParentFile(), name + ".raw")));
            }
        }
    }

    static String decode(File in, File out) throws Exception {
        ImageReader reader = ImageIO.getImageReadersByFormatName("jpeg2000").next();
        Raster r;
        try (ImageInputStream stream = ImageIO.createImageInputStream(in)) {
            reader.setInput(stream);
            r = reader.readRaster(0, null);
        } finally {
            reader.dispose();
        }
        int type = r.getSampleModel().getDataType();
        String kind = type == DataBuffer.TYPE_BYTE ? "u8"
                : type == DataBuffer.TYPE_USHORT ? "u16le"
                : type == DataBuffer.TYPE_SHORT ? "s16le" : null;
        if (kind == null) {
            throw new IllegalStateException(in + ": raster data type " + type);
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
        return r.getWidth() + "\t" + r.getHeight() + "\t" + r.getNumBands() + "\t" + kind;
    }
}
