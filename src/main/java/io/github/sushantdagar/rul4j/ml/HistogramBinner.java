package io.github.sushantdagar.rul4j.ml;

import java.io.Serializable;
import java.util.Arrays;
import java.util.SplittableRandom;

/**
 * Discretises each feature into at most {@code maxBins} quantile bins.
 *
 * <p>Tree learners then find splits by scanning a histogram of bins (O(bins) per feature)
 * instead of sorting raw values at every node (O(n log n)). This is the trick behind
 * LightGBM and scikit-learn's HistGradientBoosting.
 *
 * <p>Bin b holds values in (edges[b-1], edges[b]]; the last bin holds values above every
 * edge. So "bin <= b" is exactly "x <= edges[b]", and a split learned on bins can be
 * applied to raw values.
 */
public final class HistogramBinner implements Serializable {

    private static final long serialVersionUID = 1L;
    private static final int SAMPLE = 50_000;

    private final double[][] edges;

    private HistogramBinner(double[][] edges) { this.edges = edges; }

    public static HistogramBinner fit(double[][] x, int maxBins, long seed) {
        if (maxBins < 2 || maxBins > 256) throw new IllegalArgumentException("maxBins must be in [2, 256]");
        int n = x.length;
        int d = x[0].length;
        int m = Math.min(n, SAMPLE);
        int[] rows = new int[m];
        SplittableRandom rng = new SplittableRandom(seed);
        for (int i = 0; i < m; i++) rows[i] = n <= SAMPLE ? i : rng.nextInt(n);
        double[][] edges = new double[d][];
        double[] col = new double[m];
        for (int j = 0; j < d; j++) {
            for (int i = 0; i < m; i++) col[i] = x[rows[i]][j];
            Arrays.sort(col);
            double[] e = new double[maxBins - 1];
            int count = 0;
            for (int q = 1; q < maxBins; q++) {
                double v = col[Math.min(m - 1, (int) ((long) q * m / maxBins))];
                if (count == 0 || v > e[count - 1]) e[count++] = v;
            }
            // the top edge equal to the maximum would leave the last bin empty
            if (count > 0 && e[count - 1] >= col[m - 1]) count--;
            edges[j] = Arrays.copyOf(e, count);
        }
        return new HistogramBinner(edges);
    }

    public int bin(int feature, double v) {
        double[] e = edges[feature];
        int lo = 0;
        int hi = e.length; // first index with v <= e[idx], or e.length
        while (lo < hi) {
            int mid = (lo + hi) >>> 1;
            if (v <= e[mid]) hi = mid;
            else lo = mid + 1;
        }
        return lo;
    }

    /** Column-major codes: codes[feature][row], stored as unsigned bytes. */
    public byte[][] transform(double[][] x) {
        int n = x.length;
        int d = edges.length;
        byte[][] codes = new byte[d][n];
        for (int j = 0; j < d; j++) for (int i = 0; i < n; i++) codes[j][i] = (byte) bin(j, x[i][j]);
        return codes;
    }

    public int bins(int feature) { return edges[feature].length + 1; }

    /** Upper edge of a bin: the raw-value threshold for "go left". */
    public double edge(int feature, int bin) { return edges[feature][bin]; }

    public int features() { return edges.length; }
}
