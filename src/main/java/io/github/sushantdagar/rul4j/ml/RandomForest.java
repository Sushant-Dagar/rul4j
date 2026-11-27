package io.github.sushantdagar.rul4j.ml;

import java.util.List;
import java.util.SplittableRandom;
import java.util.stream.IntStream;

/**
 * Random forest regressor: bagged histogram trees with a random feature subset per split.
 *
 * <p>Trees are independent, so they are grown in parallel on the common fork-join pool.
 * Each tree gets its own seeded random stream, which keeps results reproducible no matter
 * how many cores run them.
 */
public final class RandomForest implements Regressor {

    private static final long serialVersionUID = 1L;

    private final RegressionTree[] trees;
    private final double[] importance;

    /**
     * @param trees       number of trees
     * @param sampleFrac  bootstrap sample size per tree, as a fraction of the rows
     * @param maxBins     histogram bins per feature (at most 256)
     */
    public record Config(int trees, RegressionTree.Params tree, double sampleFrac, int maxBins, long seed) {
        public Config {
            if (trees < 1 || sampleFrac <= 0 || sampleFrac > 1) throw new IllegalArgumentException("bad config");
        }
    }

    private RandomForest(RegressionTree[] trees, double[] importance) {
        this.trees = trees;
        this.importance = importance;
    }

    public static RandomForest fit(double[][] x, double[] y, Config cfg) {
        int n = x.length;
        int d = x[0].length;
        HistogramBinner binner = HistogramBinner.fit(x, cfg.maxBins(), cfg.seed());
        byte[][] codes = binner.transform(x);
        int sample = Math.max(1, (int) Math.round(n * cfg.sampleFrac()));
        double[][] gains = new double[cfg.trees()][d];
        List<RegressionTree> trees = IntStream.range(0, cfg.trees()).parallel().mapToObj(t -> {
            SplittableRandom rng = new SplittableRandom(cfg.seed() * 1_000_003L + t);
            int[] rows = new int[sample];
            for (int i = 0; i < sample; i++) rows[i] = rng.nextInt(n); // sampling with replacement
            return RegressionTree.grow(binner, codes, y, rows, cfg.tree(), rng, gains[t]);
        }).toList();
        double[] importance = new double[d];
        double total = 0;
        for (double[] g : gains) for (int j = 0; j < d; j++) {
            importance[j] += g[j];
            total += g[j];
        }
        if (total > 0) for (int j = 0; j < d; j++) importance[j] /= total;
        return new RandomForest(trees.toArray(new RegressionTree[0]), importance);
    }

    @Override
    public double predict(double[] x) {
        double s = 0;
        for (RegressionTree t : trees) s += t.predict(x);
        return s / trees.length;
    }

    /** Share of the total squared-error reduction contributed by each feature (sums to 1). */
    public double[] featureImportance() { return importance.clone(); }

    public int treeCount() { return trees.length; }

    public long nodeCount() { return java.util.Arrays.stream(trees).mapToLong(RegressionTree::nodeCount).sum(); }

    @Override public String name() { return "Random forest"; }
}
