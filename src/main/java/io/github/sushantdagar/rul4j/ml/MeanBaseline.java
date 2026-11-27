package io.github.sushantdagar.rul4j.ml;

/** Always predicts the training mean: the floor every real model has to beat. */
public final class MeanBaseline implements Regressor {

    private static final long serialVersionUID = 1L;
    private final double mean;

    public MeanBaseline(double[] y) {
        double s = 0;
        for (double v : y) s += v;
        this.mean = s / y.length;
    }

    @Override public double predict(double[] x) { return mean; }

    @Override public String name() { return "Mean baseline"; }
}
