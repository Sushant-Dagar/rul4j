package io.github.sushantdagar.rul4j.ml;

/**
 * Linear regression with an L2 penalty, solved in closed form.
 *
 * <p>Features are standardised, then the normal equations (X'X + lambda*I) w = X'y are
 * solved with a Cholesky decomposition (the matrix is symmetric positive definite for
 * lambda > 0). The intercept is the target mean and is not penalised.
 */
public final class RidgeRegression implements Regressor {

    private static final long serialVersionUID = 1L;

    private final double lambda;
    private double[] mean;
    private double[] scale;
    private double[] weights;
    private double intercept;

    public RidgeRegression(double lambda) {
        if (lambda < 0) throw new IllegalArgumentException("lambda must be >= 0");
        this.lambda = lambda;
    }

    public RidgeRegression fit(double[][] x, double[] y) {
        int n = x.length;
        int d = x[0].length;
        mean = new double[d];
        scale = new double[d];
        for (double[] row : x) for (int j = 0; j < d; j++) mean[j] += row[j];
        for (int j = 0; j < d; j++) mean[j] /= n;
        for (double[] row : x) for (int j = 0; j < d; j++) scale[j] += (row[j] - mean[j]) * (row[j] - mean[j]);
        for (int j = 0; j < d; j++) scale[j] = scale[j] > 0 ? Math.sqrt(scale[j] / n) : 1.0;
        double ym = 0;
        for (double v : y) ym += v;
        ym /= n;
        intercept = ym;

        double[][] a = new double[d][d];
        double[] b = new double[d];
        double[] z = new double[d];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < d; j++) z[j] = (x[i][j] - mean[j]) / scale[j];
            double t = y[i] - ym;
            for (int j = 0; j < d; j++) {
                b[j] += z[j] * t;
                for (int l = 0; l <= j; l++) a[j][l] += z[j] * z[l];
            }
        }
        for (int j = 0; j < d; j++) {
            a[j][j] += lambda;
            for (int l = 0; l < j; l++) a[l][j] = a[j][l];
        }
        weights = Linalg.choleskySolve(a, b);
        return this;
    }

    @Override
    public double predict(double[] x) {
        double s = intercept;
        for (int j = 0; j < weights.length; j++) s += weights[j] * (x[j] - mean[j]) / scale[j];
        return s;
    }

    /** Coefficients on the standardised features (comparable in size across features). */
    public double[] standardisedWeights() { return weights.clone(); }

    @Override public String name() { return "Ridge regression"; }
}
