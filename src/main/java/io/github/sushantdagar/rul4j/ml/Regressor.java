package io.github.sushantdagar.rul4j.ml;

import java.io.Serializable;

/** A trained model that maps one feature vector to a number. */
public interface Regressor extends Serializable {

    double predict(double[] x);

    default double[] predict(double[][] x) {
        double[] out = new double[x.length];
        for (int i = 0; i < x.length; i++) out[i] = predict(x[i]);
        return out;
    }

    String name();
}
