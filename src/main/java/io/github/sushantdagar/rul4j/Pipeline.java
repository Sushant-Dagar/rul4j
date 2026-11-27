package io.github.sushantdagar.rul4j;

import io.github.sushantdagar.rul4j.data.CmapssReader;
import io.github.sushantdagar.rul4j.data.SensorStore;
import io.github.sushantdagar.rul4j.data.SensorStore.EngineSeries;
import io.github.sushantdagar.rul4j.eval.Json;
import io.github.sushantdagar.rul4j.eval.Metrics;
import io.github.sushantdagar.rul4j.features.ConditionScaler;
import io.github.sushantdagar.rul4j.features.WindowFeatures;
import io.github.sushantdagar.rul4j.ml.KMeans;
import io.github.sushantdagar.rul4j.ml.MeanBaseline;
import io.github.sushantdagar.rul4j.ml.RandomForest;
import io.github.sushantdagar.rul4j.ml.RegressionTree;
import io.github.sushantdagar.rul4j.ml.Regressor;
import io.github.sushantdagar.rul4j.ml.RidgeRegression;
import java.io.IOException;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;

/**
 * End-to-end training run: load the raw files into SQL, label, split by engine, cluster flight
 * conditions, normalise, window, train three models, and score them on NASA's test engines.
 */
public final class Pipeline {

    /** Run settings. {@code quick} trains a small forest for a fast smoke test. */
    public record Config(Path dataDir, Path outDir, String jdbcUrl, int window, int rulCap,
                         double valFraction, long seed, int conditions, int trees, int maxDepth,
                         int minLeaf, double sampleFrac, boolean quick) {
        public static Config defaults(Path dataDir, Path outDir) {
            return new Config(dataDir, outDir, "jdbc:sqlite:" + outDir.resolve("cmapss.db"), 30, 125,
                    0.2, 42, 6, 150, 16, 5, 0.5, false);
        }

        public Config quickMode() {
            return new Config(dataDir, outDir, jdbcUrl, window, rulCap, valFraction, seed, conditions,
                    20, 12, minLeaf, 0.3, true);
        }
    }

    private record Windows(double[][] x, double[] y, int[] engine, String[] subset) {}

    private final Config cfg;
    private final Map<String, Object> report = new LinkedHashMap<>();
    private final long started = System.nanoTime();

    public Pipeline(Config cfg) { this.cfg = cfg; }

    public Map<String, Object> run() throws Exception {
        Files.createDirectories(cfg.outDir());
        Files.deleteIfExists(cfg.outDir().resolve("cmapss.db"));
        try (SensorStore store = SensorStore.open(cfg.jdbcUrl())) {
            // 1. raw text files -> SQL
            for (int fd = 1; fd <= 4; fd++) {
                store.insert(SensorStore.TRAIN, fd, CmapssReader.read(cfg.dataDir().resolve("train_FD00" + fd + ".txt")));
                store.insert(SensorStore.TEST, fd, CmapssReader.read(cfg.dataDir().resolve("test_FD00" + fd + ".txt")));
                store.insertRulAtEnd(fd, CmapssReader.readRulAtEnd(cfg.dataDir().resolve("RUL_FD00" + fd + ".txt")));
            }
            store.createIndexes();
            store.labelRul(cfg.rulCap());
            long trainRows = store.count(SensorStore.TRAIN);
            long testRows = store.count(SensorStore.TEST);
            Map<String, Object> data = new LinkedHashMap<>();
            data.put("train_rows", trainRows);
            data.put("test_rows", testRows);
            data.put("train_engines_by_subset", store.summary(SensorStore.TRAIN));
            log("loaded %,d training rows and %,d test rows into SQLite", trainRows, testRows);

            // 2. hold out whole engines, per subset
            List<Integer> val = new ArrayList<>();
            Random rng = new Random(cfg.seed());
            for (List<Integer> engines : store.enginesBySubset(SensorStore.TRAIN).values()) {
                List<Integer> shuffled = new ArrayList<>(engines);
                Collections.shuffle(shuffled, rng);
                int nVal = Math.max(1, (int) Math.round(engines.size() * cfg.valFraction()));
                val.addAll(shuffled.subList(0, nVal));
            }
            store.markValidation(val);
            data.put("validation_engines", val.size());

            // 3. flight conditions: k-means on the 3 operational settings
            List<Long> ids = new ArrayList<>();
            double[][] ops = store.operatingSettings(ids);
            KMeans km = new KMeans(cfg.conditions()).fit(sample(ops, 20_000, cfg.seed()), 5, 100, cfg.seed());
            int[] cond = km.predict(ops);
            store.setConditions(ids, cond);
            report.put("flight_conditions", conditionReport(km, cond));
            log("clustered %,d rows into %d flight conditions", ops.length, cfg.conditions());

            // 4. per-condition statistics in SQL -> sensor selection and scaler
            SensorStore.ConditionStats stats = store.conditionStats(SensorStore.TRAIN, cfg.conditions());
            int[] sensors = ConditionScaler.informativeSensors(stats, 1e-3);
            ConditionScaler scaler = new ConditionScaler(stats, sensors);
            List<String> featureNames = WindowFeatures.names(scaler.sensorNames());

            // 5. windows -> features
            Windows train = windows(store.engines(SensorStore.TRAIN), scaler, false);
            Windows valW = windows(store.engines(SensorStore.VAL), scaler, false);
            Windows test = windows(store.engines(SensorStore.TEST), scaler, true);
            data.put("sensors_used", scaler.sensorNames());
            data.put("features", featureNames.size());
            data.put("train_windows", train.x().length);
            data.put("val_windows", valW.x().length);
            data.put("test_engines", test.x().length);
            report.put("data", data);
            log("built %,d training and %,d validation windows of %d features",
                    train.x().length, valW.x().length, featureNames.size());

            // 6. models
            Map<String, Object> timing = new LinkedHashMap<>();
            List<Regressor> models = new ArrayList<>();
            long t0 = System.nanoTime();
            models.add(new MeanBaseline(train.y()));
            models.add(new RidgeRegression(1.0).fit(train.x(), train.y()));
            timing.put("ridge_seconds", secondsSince(t0));
            t0 = System.nanoTime();
            RandomForest.Config fc = new RandomForest.Config(cfg.trees(),
                    new RegressionTree.Params(cfg.maxDepth(), cfg.minLeaf(), Math.max(1, featureNames.size() / 3)),
                    cfg.sampleFrac(), 64, cfg.seed());
            RandomForest rf = RandomForest.fit(train.x(), train.y(), fc);
            models.add(rf);
            timing.put("forest_seconds", secondsSince(t0));
            timing.put("cores", Runtime.getRuntime().availableProcessors());
            log("trained random forest: %d trees, %,d nodes in %.1fs", rf.treeCount(), rf.nodeCount(),
                    (double) timing.get("forest_seconds"));

            Map<String, Object> config = new LinkedHashMap<>();
            config.put("window", cfg.window());
            config.put("rul_cap", cfg.rulCap());
            config.put("seed", cfg.seed());
            config.put("forest", Map.of("trees", cfg.trees(), "max_depth", cfg.maxDepth(), "min_leaf", cfg.minLeaf(),
                    "features_per_split", fc.tree().featuresPerSplit(), "sample_fraction", cfg.sampleFrac(), "bins", 64));
            config.put("ridge_lambda", 1.0);
            config.put("quick", cfg.quick());
            report.put("config", config);

            // 7. evaluation
            Map<String, Object> valRmse = new LinkedHashMap<>();
            Map<String, Object> testReport = new LinkedHashMap<>();
            Map<String, Object> byDistance = new LinkedHashMap<>();
            Map<String, double[]> testPreds = new LinkedHashMap<>();
            for (Regressor m : models) {
                valRmse.put(m.name(), round(Metrics.rmse(valW.y(), m.predict(valW.x())), 2));
                double[] p = clip(m.predict(test.x()));
                testPreds.put(m.name(), p);
                testReport.put(m.name(), bySubset(test, p));
                if (!(m instanceof MeanBaseline)) byDistance.put(m.name(), byDistance(test.y(), p));
            }
            report.put("validation_rmse", valRmse);
            report.put("test", testReport);
            report.put("test_error_by_distance_to_failure", byDistance);
            report.put("top_features", topFeatures(rf.featureImportance(), featureNames, 10));
            timing.put("total_seconds", secondsSince(started));
            report.put("timing", timing);

            Path reports = cfg.outDir().resolve("reports");
            Files.createDirectories(reports);
            Files.writeString(reports.resolve("metrics.json"), Json.write(report));
            writePredictions(reports.resolve("test_predictions.csv"), test, testPreds);
            new RulModel(km, scaler, cfg.window(), cfg.rulCap(), rf).save(cfg.outDir().resolve("models/rul4j-forest.bin"));
            log("done in %.1fs; wrote reports/metrics.json, reports/test_predictions.csv, models/rul4j-forest.bin",
                    secondsSince(started));
        }
        return report;
    }

    private Windows windows(List<EngineSeries> engines, ConditionScaler scaler, boolean lastOnly) {
        List<double[]> xs = new ArrayList<>();
        List<Double> ys = new ArrayList<>();
        List<Integer> es = new ArrayList<>();
        List<String> ss = new ArrayList<>();
        for (EngineSeries e : engines) {
            double[][] scaled = scaler.transform(e.conditions(), e.sensors());
            int from = lastOnly ? e.length() - 1 : 0;
            for (int t = from; t < e.length(); t++) {
                xs.add(WindowFeatures.at(scaled, t, cfg.window()));
                ys.add(e.rul()[t]);
                es.add(e.engine());
                ss.add(e.subset());
            }
        }
        return new Windows(xs.toArray(new double[0][]), ys.stream().mapToDouble(Double::doubleValue).toArray(),
                es.stream().mapToInt(Integer::intValue).toArray(), ss.toArray(new String[0]));
    }

    private Map<String, Object> bySubset(Windows w, double[] pred) {
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("ALL", scores(w.y(), pred));
        for (String s : new String[] {"FD001", "FD002", "FD003", "FD004"}) {
            List<Integer> idx = new ArrayList<>();
            for (int i = 0; i < w.subset().length; i++) if (w.subset()[i].equals(s)) idx.add(i);
            out.put(s, scores(pick(w.y(), idx), pick(pred, idx)));
        }
        return out;
    }

    private static List<Map<String, Object>> byDistance(double[] truth, double[] pred) {
        int[][] bands = {{0, 29}, {30, 79}, {80, Integer.MAX_VALUE}};
        List<Map<String, Object>> out = new ArrayList<>();
        for (int[] b : bands) {
            List<Integer> idx = new ArrayList<>();
            for (int i = 0; i < truth.length; i++) if (truth[i] >= b[0] && truth[i] <= b[1]) idx.add(i);
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("cycles_left", b[1] == Integer.MAX_VALUE ? b[0] + "+" : b[0] + "-" + b[1]);
            m.put("engines", idx.size());
            double[] t = pick(truth, idx);
            double[] p = pick(pred, idx);
            m.put("rmse", round(Metrics.rmse(t, p), 2));
            m.put("late_share", round(Metrics.lateShare(t, p), 3));
            out.add(m);
        }
        return out;
    }

    private static Map<String, Object> scores(double[] t, double[] p) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("rmse", round(Metrics.rmse(t, p), 2));
        m.put("mae", round(Metrics.mae(t, p), 2));
        m.put("phm08_score", round(Metrics.phm08(t, p), 1));
        m.put("n", t.length);
        return m;
    }

    private static List<Map<String, Object>> conditionReport(KMeans km, int[] cond) {
        long[] counts = new long[km.k()];
        for (int c : cond) counts[c]++;
        double[][] centres = km.centroids();
        List<Map<String, Object>> out = new ArrayList<>();
        for (int c = 0; c < km.k(); c++) {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("condition", c);
            m.put("altitude_kft", round(centres[c][0], 2));
            m.put("mach", round(centres[c][1], 3));
            m.put("throttle_resolver_angle", round(centres[c][2], 1));
            m.put("rows", counts[c]);
            out.add(m);
        }
        return out;
    }

    private static List<Map<String, Object>> topFeatures(double[] imp, List<String> names, int k) {
        Integer[] order = new Integer[imp.length];
        for (int i = 0; i < order.length; i++) order[i] = i;
        Arrays.sort(order, Comparator.comparingDouble(i -> -imp[i]));
        List<Map<String, Object>> out = new ArrayList<>();
        for (int i = 0; i < Math.min(k, order.length); i++) {
            out.add(Map.of("feature", names.get(order[i]), "importance", round(imp[order[i]], 4)));
        }
        return out;
    }

    private void writePredictions(Path file, Windows test, Map<String, double[]> preds) throws IOException {
        try (PrintWriter out = new PrintWriter(Files.newBufferedWriter(file))) {
            out.print("subset,engine,true_rul");
            for (String name : preds.keySet()) out.print("," + name.toLowerCase(Locale.ROOT).replace(' ', '_'));
            out.println();
            for (int i = 0; i < test.y().length; i++) {
                out.print(test.subset()[i] + "," + test.engine()[i] + "," + (int) test.y()[i]);
                for (double[] p : preds.values()) out.printf(Locale.ROOT, ",%.2f", p[i]);
                out.println();
            }
        }
    }

    private double[] clip(double[] p) {
        double[] out = new double[p.length];
        for (int i = 0; i < p.length; i++) out[i] = Math.max(0, Math.min(cfg.rulCap(), p[i]));
        return out;
    }

    private static double[][] sample(double[][] x, int n, long seed) {
        if (x.length <= n) return x;
        Random r = new Random(seed);
        double[][] out = new double[n][];
        for (int i = 0; i < n; i++) out[i] = x[r.nextInt(x.length)];
        return out;
    }

    private static double[] pick(double[] a, List<Integer> idx) {
        double[] out = new double[idx.size()];
        for (int i = 0; i < out.length; i++) out[i] = a[idx.get(i)];
        return out;
    }

    private static double round(double v, int digits) {
        double f = Math.pow(10, digits);
        return Math.round(v * f) / f;
    }

    private static double secondsSince(long t0) { return round((System.nanoTime() - t0) / 1e9, 1); }

    private void log(String fmt, Object... args) {
        System.out.printf(Locale.ROOT, "[%6.1fs] %s%n", secondsSince(started), String.format(Locale.ROOT, fmt, args));
    }
}
