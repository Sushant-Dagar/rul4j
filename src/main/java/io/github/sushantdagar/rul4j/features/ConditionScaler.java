package io.github.sushantdagar.rul4j.features;

import io.github.sushantdagar.rul4j.data.SensorStore.ConditionStats;
import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;

/**
 * Z-scores each sensor within its flight condition, using training statistics only.
 *
 * <p>Raw readings jump whenever an aircraft changes flight condition; normalising within a
 * condition removes that jump, so the slow wear trend becomes visible and one model can
 * serve all six conditions.
 */
public final class ConditionScaler implements Serializable {

    private static final long serialVersionUID = 1L;

    private final int[] sensors; // indexes into s1..s21 (0-based)
    private final double[][] mean;
    private final double[][] std;

    public ConditionScaler(ConditionStats stats, int[] sensors) {
        this.sensors = sensors.clone();
        int conds = stats.mean().length;
        mean = new double[conds][sensors.length];
        std = new double[conds][sensors.length];
        for (int c = 0; c < conds; c++) {
            for (int k = 0; k < sensors.length; k++) {
                mean[c][k] = stats.mean()[c][sensors[k]];
                double s = stats.std()[c][sensors[k]];
                std[c][k] = s > 1e-12 ? s : 1.0;
            }
        }
    }

    /**
     * Sensors whose standard deviation inside a flight condition, averaged over conditions,
     * is at least {@code threshold}. The rest never change, so they carry no wear signal.
     */
    public static int[] informativeSensors(ConditionStats stats, double threshold) {
        List<Integer> keep = new ArrayList<>();
        int conds = 0;
        for (long r : stats.rows()) if (r > 0) conds++;
        for (int s = 0; s < stats.std()[0].length; s++) {
            double avg = 0;
            for (int c = 0; c < stats.std().length; c++) if (stats.rows()[c] > 0) avg += stats.std()[c][s];
            if (avg / conds >= threshold) keep.add(s);
        }
        return keep.stream().mapToInt(Integer::intValue).toArray();
    }

    /** raw21: all 21 sensor readings; returns the selected sensors, scaled. */
    public double[] transform(int condition, double[] raw21) {
        double[] out = new double[sensors.length];
        for (int k = 0; k < sensors.length; k++) out[k] = (raw21[sensors[k]] - mean[condition][k]) / std[condition][k];
        return out;
    }

    public double[][] transform(int[] conditions, double[][] raw) {
        double[][] out = new double[raw.length][];
        for (int i = 0; i < raw.length; i++) out[i] = transform(conditions[i], raw[i]);
        return out;
    }

    public int[] sensors() { return sensors.clone(); }

    /** Sensor names, e.g. "s2". */
    public List<String> sensorNames() {
        List<String> names = new ArrayList<>();
        for (int s : sensors) names.add("s" + (s + 1));
        return names;
    }
}
