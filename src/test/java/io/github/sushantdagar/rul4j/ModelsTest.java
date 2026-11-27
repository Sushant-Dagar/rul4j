package io.github.sushantdagar.rul4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.sushantdagar.rul4j.eval.Metrics;
import io.github.sushantdagar.rul4j.ml.HistogramBinner;
import io.github.sushantdagar.rul4j.ml.KMeans;
import io.github.sushantdagar.rul4j.ml.Linalg;
import io.github.sushantdagar.rul4j.ml.MeanBaseline;
import io.github.sushantdagar.rul4j.ml.RandomForest;
import io.github.sushantdagar.rul4j.ml.RegressionTree;
import io.github.sushantdagar.rul4j.ml.RidgeRegression;
import java.util.SplittableRandom;
import org.junit.jupiter.api.Test;

class ModelsTest {

    @Test
    void choleskySolvesASymmetricPositiveDefiniteSystem() {
        double[][] a = {{4, 2, 0.6}, {2, 5, 1}, {0.6, 1, 3}};
        double[] x = {1, -2, 0.5};
        double[] b = new double[3];
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) b[i] += a[i][j] * x[j];
        assertArrayEquals(x, Linalg.choleskySolve(a, b), 1e-10);
    }

    @Test
    void choleskyRejectsAnIndefiniteMatrix() {
        assertThrows(ArithmeticException.class, () -> Linalg.choleskySolve(new double[][] {{1, 2}, {2, 1}}, new double[] {1, 1}));
    }

    @Test
    void ridgeRecoversLinearCoefficients() {
        SplittableRandom rng = new SplittableRandom(1);
        int n = 2000;
        double[][] x = new double[n][3];
        double[] y = new double[n];
        for (int i = 0; i < n; i++) {
            x[i][0] = rng.nextDouble() * 10;
            x[i][1] = rng.nextDouble() * 100 - 50;
            x[i][2] = rng.nextDouble();
            y[i] = 3 + 2 * x[i][0] - 0.5 * x[i][1] + 7 * x[i][2] + (rng.nextDouble() - 0.5) * 0.01;
        }
        RidgeRegression m = new RidgeRegression(1e-6).fit(x, y);
        assertEquals(3 + 2 * 4 - 0.5 * 10 + 7 * 0.25, m.predict(new double[] {4, 10, 0.25}), 1e-2);
    }

    @Test
    void kMeansFindsSeparatedClustersOnDifferentScales() {
        SplittableRandom rng = new SplittableRandom(7);
        double[][] centres = {{0, 0, 100}, {20, 0.7, 100}, {42, 0.84, 60}};
        double[][] x = new double[900][];
        for (int i = 0; i < x.length; i++) {
            double[] c = centres[i % 3];
            x[i] = new double[] {c[0] + rng.nextDouble() * 0.01, c[1] + rng.nextDouble() * 0.001, c[2]};
        }
        KMeans km = new KMeans(3).fit(x, 3, 50, 42);
        int[] labels = km.predict(x);
        for (int i = 3; i < x.length; i++) assertEquals(labels[i % 3], labels[i], "point " + i);
        assertTrue(labels[0] != labels[1] && labels[1] != labels[2] && labels[0] != labels[2]);
        // centroids come back in original units, sorted
        assertEquals(0, km.centroids()[0][0], 0.05);
        assertEquals(42, km.centroids()[2][0], 0.05);
    }

    @Test
    void binnerSplitsMatchRawValueThresholds() {
        SplittableRandom rng = new SplittableRandom(3);
        double[][] x = new double[5000][1];
        for (double[] r : x) r[0] = rng.nextDouble() * 100;
        HistogramBinner b = HistogramBinner.fit(x, 32, 1);
        assertTrue(b.bins(0) <= 32 && b.bins(0) >= 30);
        for (double[] r : x) {
            int bin = b.bin(0, r[0]);
            if (bin < b.bins(0) - 1) assertTrue(r[0] <= b.edge(0, bin));
            if (bin > 0) assertTrue(r[0] > b.edge(0, bin - 1));
        }
    }

    @Test
    void constantFeatureGetsOneBin() {
        double[][] x = new double[100][1];
        assertEquals(1, HistogramBinner.fit(x, 16, 1).bins(0));
    }

    @Test
    void treeLearnsAStepFunction() {
        int n = 1000;
        double[][] x = new double[n][2];
        double[] y = new double[n];
        SplittableRandom rng = new SplittableRandom(5);
        for (int i = 0; i < n; i++) {
            x[i][0] = rng.nextInt(10) / 10.0; // discrete, so the step sits exactly on a bin edge
            x[i][1] = rng.nextDouble();       // noise feature
            y[i] = x[i][0] > 0.6 ? 10 : -10;
        }
        HistogramBinner binner = HistogramBinner.fit(x, 64, 1);
        int[] rows = new int[n];
        for (int i = 0; i < n; i++) rows[i] = i;
        double[] gain = new double[2];
        RegressionTree t = RegressionTree.grow(binner, binner.transform(x), y, rows,
                new RegressionTree.Params(3, 1, 2), new SplittableRandom(1), gain);
        assertEquals(10, t.predict(new double[] {0.9, 0.5}), 1e-9);
        assertEquals(-10, t.predict(new double[] {0.1, 0.5}), 1e-9);
        assertTrue(gain[0] > 0 && gain[1] == 0, "only the informative feature should be used");
        assertTrue(t.depth() <= 3);
    }

    @Test
    void forestBeatsTheMeanOnANonlinearTarget() {
        int n = 4000;
        SplittableRandom rng = new SplittableRandom(11);
        double[][] x = new double[n][4];
        double[] y = new double[n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < 4; j++) x[i][j] = rng.nextDouble() * 2 - 1;
            y[i] = Math.sin(3 * x[i][0]) * 20 + x[i][1] * x[i][1] * 10;
        }
        double[][] xt = java.util.Arrays.copyOfRange(x, 3000, n);
        double[] yt = java.util.Arrays.copyOfRange(y, 3000, n);
        double[][] xtr = java.util.Arrays.copyOfRange(x, 0, 3000);
        double[] ytr = java.util.Arrays.copyOfRange(y, 0, 3000);
        RandomForest rf = RandomForest.fit(xtr, ytr, new RandomForest.Config(30,
                new RegressionTree.Params(10, 3, 2), 0.8, 64, 42));
        double rfRmse = Metrics.rmse(yt, rf.predict(xt));
        double baseRmse = Metrics.rmse(yt, new MeanBaseline(ytr).predict(xt));
        assertTrue(rfRmse < baseRmse / 3, "forest " + rfRmse + " vs baseline " + baseRmse);
        double[] imp = rf.featureImportance();
        assertEquals(1.0, imp[0] + imp[1] + imp[2] + imp[3], 1e-9);
        assertTrue(imp[0] > imp[2] && imp[1] > imp[3], "signal features should matter more than noise");
    }

    @Test
    void forestIsReproducibleForAFixedSeed() {
        double[][] x = new double[500][2];
        double[] y = new double[500];
        SplittableRandom rng = new SplittableRandom(2);
        for (int i = 0; i < 500; i++) {
            x[i][0] = rng.nextDouble();
            x[i][1] = rng.nextDouble();
            y[i] = x[i][0] * 5 + x[i][1];
        }
        RandomForest.Config c = new RandomForest.Config(10, new RegressionTree.Params(6, 2, 1), 0.7, 32, 9);
        double[] probe = {0.3, 0.8};
        assertEquals(RandomForest.fit(x, y, c).predict(probe), RandomForest.fit(x, y, c).predict(probe), 0.0);
    }
}
