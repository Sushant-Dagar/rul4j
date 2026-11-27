package io.github.sushantdagar.rul4j.eval;

/** Error metrics for remaining-useful-life predictions. */
public final class Metrics {

    private Metrics() {}

    public static double rmse(double[] truth, double[] pred) {
        check(truth, pred);
        double s = 0;
        for (int i = 0; i < truth.length; i++) s += (pred[i] - truth[i]) * (pred[i] - truth[i]);
        return Math.sqrt(s / truth.length);
    }

    public static double mae(double[] truth, double[] pred) {
        check(truth, pred);
        double s = 0;
        for (int i = 0; i < truth.length; i++) s += Math.abs(pred[i] - truth[i]);
        return s / truth.length;
    }

    /**
     * PHM08 challenge score (lower is better). Asymmetric on purpose: predicting failure too
     * late (pred > truth) is penalised more than too early, because a late prediction means
     * an engine keeps flying past its safe point.
     */
    public static double phm08(double[] truth, double[] pred) {
        check(truth, pred);
        double s = 0;
        for (int i = 0; i < truth.length; i++) {
            double d = pred[i] - truth[i];
            s += d < 0 ? Math.exp(-d / 13.0) - 1 : Math.exp(d / 10.0) - 1;
        }
        return s;
    }

    /** Share of predictions that are late (predicted RUL above the true RUL). */
    public static double lateShare(double[] truth, double[] pred) {
        check(truth, pred);
        int late = 0;
        for (int i = 0; i < truth.length; i++) if (pred[i] > truth[i]) late++;
        return (double) late / truth.length;
    }

    private static void check(double[] a, double[] b) {
        if (a.length != b.length || a.length == 0) throw new IllegalArgumentException("length mismatch or empty");
    }
}
