package io.github.sushantdagar.rul4j.features;

import java.util.ArrayList;
import java.util.List;

/**
 * Turns a sequence of scaled sensor readings into fixed-length feature vectors.
 *
 * <p>The window ending at cycle t covers cycles t-w+1..t. Engines (or requests) with fewer
 * than w cycles are padded at the front by repeating their first row. Each window is
 * summarised per sensor by its last value, its mean and its least-squares slope, so
 * {@code features = 3 x sensors}.
 */
public final class WindowFeatures {

    private WindowFeatures() {}

    /** One feature vector per cycle of the series (row i = window ending at cycle i). */
    public static double[][] all(double[][] series, int window) {
        double[][] out = new double[series.length][];
        for (int t = 0; t < series.length; t++) out[t] = at(series, t, window);
        return out;
    }

    /** Feature vector for the window ending at index t. */
    public static double[] at(double[][] series, int t, int window) {
        if (window < 2) throw new IllegalArgumentException("window must be >= 2");
        int s = series[0].length;
        double[] f = new double[3 * s];
        // centred time index: sum(tc) = 0, so slope = sum(tc * x) / sum(tc^2)
        double half = (window - 1) / 2.0;
        double denom = 0;
        for (int k = 0; k < window; k++) denom += (k - half) * (k - half);
        for (int j = 0; j < s; j++) {
            double sum = 0;
            double cov = 0;
            for (int k = 0; k < window; k++) {
                int idx = Math.max(0, t - window + 1 + k); // front padding with row 0
                double v = series[idx][j];
                sum += v;
                cov += (k - half) * v;
            }
            f[j] = series[t][j];
            f[s + j] = sum / window;
            f[2 * s + j] = cov / denom;
        }
        return f;
    }

    public static List<String> names(List<String> sensors) {
        List<String> names = new ArrayList<>();
        for (String p : List.of("last", "mean", "slope")) for (String s : sensors) names.add(p + "_" + s);
        return names;
    }
}
