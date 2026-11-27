package io.github.sushantdagar.rul4j;

import io.github.sushantdagar.rul4j.data.CmapssReader;
import io.github.sushantdagar.rul4j.features.ConditionScaler;
import io.github.sushantdagar.rul4j.features.WindowFeatures;
import io.github.sushantdagar.rul4j.ml.KMeans;
import io.github.sushantdagar.rul4j.ml.Regressor;
import java.io.IOException;
import java.io.InputStream;
import java.io.ObjectInputFilter;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.io.OutputStream;
import java.io.Serializable;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

/**
 * Everything needed to go from raw engine readings to a RUL prediction: the flight-condition
 * clusterer, the per-condition scaler, the window length and the trained regressor.
 */
public final class RulModel implements Serializable {

    private static final long serialVersionUID = 1L;

    private final KMeans conditions;
    private final ConditionScaler scaler;
    private final int window;
    private final int cap;
    private final Regressor regressor;

    public RulModel(KMeans conditions, ConditionScaler scaler, int window, int cap, Regressor regressor) {
        this.conditions = conditions;
        this.scaler = scaler;
        this.window = window;
        this.cap = cap;
        this.regressor = regressor;
    }

    /** A prediction plus the flight condition the latest reading was assigned to. */
    public record Prediction(double rul, int condition, int cyclesUsed) {}

    /**
     * @param readings one row per flight cycle, oldest first; each row is op1..op3 then s1..s21
     */
    public Prediction predict(double[][] readings) {
        if (readings.length == 0) throw new IllegalArgumentException("need at least one reading");
        double[][] series = new double[readings.length][];
        int lastCondition = -1;
        for (int i = 0; i < readings.length; i++) {
            double[] r = readings[i];
            if (r.length != CmapssReader.VALUES) {
                throw new IllegalArgumentException("row " + (i + 1) + ": expected " + CmapssReader.VALUES
                        + " values (3 settings + 21 sensors), got " + r.length);
            }
            int c = conditions.predict(Arrays.copyOfRange(r, 0, CmapssReader.OPS));
            series[i] = scaler.transform(c, Arrays.copyOfRange(r, CmapssReader.OPS, CmapssReader.VALUES));
            lastCondition = c;
        }
        double[] features = WindowFeatures.at(series, series.length - 1, window);
        double rul = Math.max(0, Math.min(cap, regressor.predict(features)));
        return new Prediction(rul, lastCondition, Math.min(window, readings.length));
    }

    public String modelName() { return regressor.name(); }

    public int window() { return window; }

    public void save(Path file) throws IOException {
        if (file.getParent() != null) Files.createDirectories(file.getParent());
        try (OutputStream os = Files.newOutputStream(file); ObjectOutputStream out = new ObjectOutputStream(os)) {
            out.writeObject(this);
        }
    }

    public static RulModel load(Path file) throws IOException {
        try (InputStream is = Files.newInputStream(file); ObjectInputStream in = new ObjectInputStream(is)) {
            // only rul4j classes and JDK types may be deserialised
            in.setObjectInputFilter(ObjectInputFilter.Config.createFilter("io.github.sushantdagar.rul4j.**;java.base/*;!*"));
            return (RulModel) in.readObject();
        } catch (ClassNotFoundException e) {
            throw new IOException("not a rul4j model: " + file, e);
        }
    }
}
