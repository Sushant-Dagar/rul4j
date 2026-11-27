package io.github.sushantdagar.rul4j.ml;

import java.io.Serializable;
import java.util.SplittableRandom;

/**
 * K-means clustering with k-means++ seeding and several restarts (Lloyd's algorithm).
 *
 * <p>Inputs are z-scored internally, so features on different scales (altitude in
 * thousands of feet vs Mach number) count equally.
 */
public final class KMeans implements Serializable {

    private static final long serialVersionUID = 1L;

    private final int k;
    private double[][] centroids; // in scaled space
    private double[] mean;
    private double[] scale;
    private double inertia;

    public KMeans(int k) {
        if (k < 1) throw new IllegalArgumentException("k must be >= 1");
        this.k = k;
    }

    public KMeans fit(double[][] x, int restarts, int maxIter, long seed) {
        int n = x.length;
        if (n < k) throw new IllegalArgumentException("need at least k points");
        int d = x[0].length;
        mean = new double[d];
        scale = new double[d];
        for (double[] row : x) for (int j = 0; j < d; j++) mean[j] += row[j] / n;
        for (double[] row : x) for (int j = 0; j < d; j++) scale[j] += sq(row[j] - mean[j]) / n;
        for (int j = 0; j < d; j++) scale[j] = scale[j] > 0 ? Math.sqrt(scale[j]) : 1.0;
        double[][] z = new double[n][];
        for (int i = 0; i < n; i++) z[i] = scaled(x[i]);

        SplittableRandom rng = new SplittableRandom(seed);
        double best = Double.POSITIVE_INFINITY;
        for (int r = 0; r < restarts; r++) {
            double[][] c = seedPlusPlus(z, rng);
            double cost = lloyd(z, c, maxIter);
            if (cost < best) {
                best = cost;
                centroids = c;
            }
        }
        inertia = best;
        sortCentroids();
        return this;
    }

    /** k-means++: each new centre is drawn with probability proportional to squared distance. */
    private double[][] seedPlusPlus(double[][] z, SplittableRandom rng) {
        int n = z.length;
        double[][] c = new double[k][];
        c[0] = z[rng.nextInt(n)].clone();
        double[] dist = new double[n];
        for (int i = 0; i < n; i++) dist[i] = dist2(z[i], c[0]);
        for (int m = 1; m < k; m++) {
            double total = 0;
            for (double v : dist) total += v;
            int pick = rng.nextInt(n);
            if (total > 0) {
                double target = rng.nextDouble() * total;
                double acc = 0;
                for (int i = 0; i < n; i++) {
                    acc += dist[i];
                    if (acc >= target) {
                        pick = i;
                        break;
                    }
                }
            }
            c[m] = z[pick].clone();
            for (int i = 0; i < n; i++) dist[i] = Math.min(dist[i], dist2(z[i], c[m]));
        }
        return c;
    }

    private double lloyd(double[][] z, double[][] c, int maxIter) {
        int n = z.length;
        int d = z[0].length;
        int[] assign = new int[n];
        double cost = 0;
        for (int it = 0; it < maxIter; it++) {
            boolean changed = it == 0;
            cost = 0;
            for (int i = 0; i < n; i++) {
                int a = nearest(c, z[i]);
                if (a != assign[i]) changed = true;
                assign[i] = a;
                cost += dist2(z[i], c[a]);
            }
            if (!changed) break;
            double[][] sum = new double[k][d];
            int[] count = new int[k];
            for (int i = 0; i < n; i++) {
                count[assign[i]]++;
                for (int j = 0; j < d; j++) sum[assign[i]][j] += z[i][j];
            }
            for (int m = 0; m < k; m++) {
                if (count[m] == 0) continue; // keep an empty cluster's centre where it is
                for (int j = 0; j < d; j++) c[m][j] = sum[m][j] / count[m];
            }
        }
        return cost;
    }

    /** Stable cluster ids across runs: order centroids lexicographically. */
    private void sortCentroids() {
        java.util.Arrays.sort(centroids, (a, b) -> {
            for (int j = 0; j < a.length; j++) {
                int cmp = Double.compare(a[j], b[j]);
                if (cmp != 0) return cmp;
            }
            return 0;
        });
    }

    public int predict(double[] x) { return nearest(centroids, scaled(x)); }

    public int[] predict(double[][] x) {
        int[] out = new int[x.length];
        for (int i = 0; i < x.length; i++) out[i] = predict(x[i]);
        return out;
    }

    /** Centroids mapped back to the original units. */
    public double[][] centroids() {
        double[][] out = new double[k][];
        for (int m = 0; m < k; m++) {
            out[m] = new double[mean.length];
            for (int j = 0; j < mean.length; j++) out[m][j] = centroids[m][j] * scale[j] + mean[j];
        }
        return out;
    }

    public double inertia() { return inertia; }

    public int k() { return k; }

    private double[] scaled(double[] x) {
        double[] z = new double[x.length];
        for (int j = 0; j < x.length; j++) z[j] = (x[j] - mean[j]) / scale[j];
        return z;
    }

    private static int nearest(double[][] c, double[] p) {
        int best = 0;
        double bd = Double.POSITIVE_INFINITY;
        for (int m = 0; m < c.length; m++) {
            double dd = dist2(p, c[m]);
            if (dd < bd) {
                bd = dd;
                best = m;
            }
        }
        return best;
    }

    private static double dist2(double[] a, double[] b) {
        double s = 0;
        for (int j = 0; j < a.length; j++) s += sq(a[j] - b[j]);
        return s;
    }

    private static double sq(double v) { return v * v; }
}
