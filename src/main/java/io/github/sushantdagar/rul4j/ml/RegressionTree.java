package io.github.sushantdagar.rul4j.ml;

import java.util.ArrayDeque;
import java.util.Arrays;
import java.util.Deque;
import java.util.SplittableRandom;

/**
 * CART regression tree grown on histogram-binned features.
 *
 * <p>Nodes live in flat parallel arrays (no node objects), and the tree is grown with an
 * explicit stack over in-place partitions of one row-index array, so building a node
 * costs O(rows in node x features tried) with no extra allocation per node.
 *
 * <p>A split is chosen to maximise the drop in squared error, which for a node with sum S
 * and count N is S_L^2/N_L + S_R^2/N_R - S^2/N.
 */
public final class RegressionTree implements Regressor {

    private static final long serialVersionUID = 1L;
    private static final int LEAF = -1;

    private int[] feature;
    private double[] threshold;
    private int[] left;
    private int[] right;
    private double[] value;
    private int size;

    /** Growth limits shared by a tree and the forest that owns it. */
    public record Params(int maxDepth, int minLeaf, int featuresPerSplit) {
        public Params {
            if (maxDepth < 1 || minLeaf < 1 || featuresPerSplit < 1) throw new IllegalArgumentException("bad params");
        }
    }

    private RegressionTree(int capacity) {
        feature = new int[capacity];
        threshold = new double[capacity];
        left = new int[capacity];
        right = new int[capacity];
        value = new double[capacity];
    }

    /**
     * @param codes   binned features, codes[feature][row]
     * @param y       targets, one per row
     * @param rows    the rows this tree trains on (may repeat, for bootstrap samples); reordered in place
     * @param gainOut per-feature accumulator for split gain (feature importance); may be null
     */
    public static RegressionTree grow(HistogramBinner binner, byte[][] codes, double[] y, int[] rows,
                                      Params p, SplittableRandom rng, double[] gainOut) {
        int d = codes.length;
        RegressionTree t = new RegressionTree(64);
        int maxBins = 0;
        for (int j = 0; j < d; j++) maxBins = Math.max(maxBins, binner.bins(j));
        double[] histSum = new double[maxBins];
        int[] histCnt = new int[maxBins];
        int[] candidates = new int[d];
        for (int j = 0; j < d; j++) candidates[j] = j;

        // stack entries: node id, lo, hi, depth
        Deque<int[]> stack = new ArrayDeque<>();
        stack.push(new int[] {t.newNode(), 0, rows.length, 0});
        while (!stack.isEmpty()) {
            int[] task = stack.pop();
            int node = task[0], lo = task[1], hi = task[2], depth = task[3];
            int n = hi - lo;
            double sum = 0;
            for (int i = lo; i < hi; i++) sum += y[rows[i]];
            t.value[node] = sum / n;
            t.feature[node] = LEAF;
            if (depth >= p.maxDepth() || n < 2 * p.minLeaf()) continue;

            double parentScore = sum * sum / n;
            double bestGain = 1e-9;
            int bestFeature = -1;
            int bestBin = -1;
            // partial Fisher-Yates: the first k entries become a random feature subset
            int k = Math.min(p.featuresPerSplit(), d);
            for (int c = 0; c < k; c++) {
                int swap = c + rng.nextInt(d - c);
                int tmp = candidates[c];
                candidates[c] = candidates[swap];
                candidates[swap] = tmp;
            }
            for (int c = 0; c < k; c++) {
                int f = candidates[c];
                int bins = binner.bins(f);
                if (bins < 2) continue;
                Arrays.fill(histSum, 0, bins, 0);
                Arrays.fill(histCnt, 0, bins, 0);
                byte[] col = codes[f];
                for (int i = lo; i < hi; i++) {
                    int r = rows[i];
                    int b = col[r] & 0xFF;
                    histSum[b] += y[r];
                    histCnt[b]++;
                }
                double sl = 0;
                int nl = 0;
                for (int b = 0; b < bins - 1; b++) {
                    sl += histSum[b];
                    nl += histCnt[b];
                    int nr = n - nl;
                    if (nl < p.minLeaf()) continue;
                    if (nr < p.minLeaf()) break;
                    double sr = sum - sl;
                    double gain = sl * sl / nl + sr * sr / nr - parentScore;
                    if (gain > bestGain) {
                        bestGain = gain;
                        bestFeature = f;
                        bestBin = b;
                    }
                }
            }
            if (bestFeature < 0) continue;

            // partition rows[lo, hi) so that rows going left come first
            byte[] col = codes[bestFeature];
            int i = lo;
            int j = hi - 1;
            while (i <= j) {
                if ((col[rows[i]] & 0xFF) <= bestBin) {
                    i++;
                } else {
                    int tmp = rows[i];
                    rows[i] = rows[j];
                    rows[j] = tmp;
                    j--;
                }
            }
            int mid = i;
            if (gainOut != null) gainOut[bestFeature] += bestGain;
            t.feature[node] = bestFeature;
            t.threshold[node] = binner.edge(bestFeature, bestBin);
            int l = t.newNode();
            int r = t.newNode();
            t.left[node] = l;
            t.right[node] = r;
            stack.push(new int[] {r, mid, hi, depth + 1});
            stack.push(new int[] {l, lo, mid, depth + 1});
        }
        t.trim();
        return t;
    }

    private int newNode() {
        if (size == feature.length) {
            int cap = size * 2;
            feature = Arrays.copyOf(feature, cap);
            threshold = Arrays.copyOf(threshold, cap);
            left = Arrays.copyOf(left, cap);
            right = Arrays.copyOf(right, cap);
            value = Arrays.copyOf(value, cap);
        }
        feature[size] = LEAF;
        return size++;
    }

    private void trim() {
        feature = Arrays.copyOf(feature, size);
        threshold = Arrays.copyOf(threshold, size);
        left = Arrays.copyOf(left, size);
        right = Arrays.copyOf(right, size);
        value = Arrays.copyOf(value, size);
    }

    @Override
    public double predict(double[] x) {
        int node = 0;
        while (feature[node] != LEAF) node = x[feature[node]] <= threshold[node] ? left[node] : right[node];
        return value[node];
    }

    public int nodeCount() { return size; }

    public int depth() {
        int[] depth = new int[size];
        int max = 0;
        for (int node = 0; node < size; node++) {
            if (feature[node] == LEAF) continue;
            depth[left[node]] = depth[node] + 1;
            depth[right[node]] = depth[node] + 1;
            max = Math.max(max, depth[node] + 1);
        }
        return max;
    }

    @Override public String name() { return "Regression tree"; }
}
