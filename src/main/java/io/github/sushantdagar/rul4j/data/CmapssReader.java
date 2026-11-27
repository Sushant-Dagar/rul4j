package io.github.sushantdagar.rul4j.data;

import java.io.BufferedReader;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Parses NASA C-MAPSS text files.
 *
 * <p>Each line is one engine in one flight cycle: unit, cycle, 3 operational settings and
 * 21 sensor readings, separated by spaces.
 */
public final class CmapssReader {

    public static final int OPS = 3;
    public static final int SENSORS = 21;
    public static final int VALUES = OPS + SENSORS;

    /** One raw row: {@code values} holds op1..op3 followed by s1..s21. */
    public record Row(int unit, int cycle, double[] values) {}

    private CmapssReader() {}

    public static List<Row> read(Path file) throws IOException {
        List<Row> rows = new ArrayList<>();
        try (BufferedReader in = Files.newBufferedReader(file)) {
            String line;
            int lineNo = 0;
            while ((line = in.readLine()) != null) {
                lineNo++;
                line = line.strip();
                if (line.isEmpty()) continue;
                rows.add(parse(line, file + ":" + lineNo));
            }
        }
        return rows;
    }

    static Row parse(String line, String where) {
        String[] parts = line.split("\\s+");
        if (parts.length != 2 + VALUES) {
            throw new IllegalArgumentException(
                    where + ": expected " + (2 + VALUES) + " columns, got " + parts.length);
        }
        double[] values = new double[VALUES];
        for (int i = 0; i < VALUES; i++) values[i] = Double.parseDouble(parts[i + 2]);
        return new Row(Integer.parseInt(parts[0]), Integer.parseInt(parts[1]), values);
    }

    /** RUL_FD00x.txt: one integer per line, the true RUL at each test unit's last cycle. */
    public static int[] readRulAtEnd(Path file) throws IOException {
        return Files.readAllLines(file).stream()
                .map(String::strip)
                .filter(s -> !s.isEmpty())
                .mapToInt(Integer::parseInt)
                .toArray();
    }
}
