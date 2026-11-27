package io.github.sushantdagar.rul4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.sushantdagar.rul4j.data.CmapssReader;
import io.github.sushantdagar.rul4j.data.SensorStore;
import io.github.sushantdagar.rul4j.eval.Json;
import io.github.sushantdagar.rul4j.eval.Metrics;
import io.github.sushantdagar.rul4j.features.ConditionScaler;
import io.github.sushantdagar.rul4j.features.WindowFeatures;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class PipelinePartsTest {

    private static List<CmapssReader.Row> engine(int unit, int cycles, double drift) {
        List<CmapssReader.Row> rows = new ArrayList<>();
        for (int c = 1; c <= cycles; c++) {
            double[] v = new double[CmapssReader.VALUES];
            v[2] = 100; // op3
            for (int s = 0; s < CmapssReader.SENSORS; s++) v[3 + s] = 500 + s + (s == 1 ? drift * c : 0);
            rows.add(new CmapssReader.Row(unit, c, v));
        }
        return rows;
    }

    @Test
    void sqlLabelsTrainingAndTestRulWithACap() throws Exception {
        try (SensorStore store = SensorStore.open("jdbc:sqlite::memory:")) {
            store.insert(SensorStore.TRAIN, 1, engine(1, 200, 0.1));
            store.insert(SensorStore.TEST, 1, engine(1, 50, 0.1));
            store.insertRulAtEnd(1, new int[] {40});
            store.labelRul(125);
            List<SensorStore.EngineSeries> train = store.engines(SensorStore.TRAIN);
            assertEquals(1, train.size());
            assertEquals(1001, train.get(0).engine());
            double[] rul = train.get(0).rul();
            assertEquals(125, rul[0], 0.0);   // 199 cycles left, capped
            assertEquals(125, rul[74], 0.0);  // exactly 125 left
            assertEquals(124, rul[75], 0.0);
            assertEquals(0, rul[199], 0.0);   // failure cycle
            double[] testRul = store.engines(SensorStore.TEST).get(0).rul();
            assertEquals(40, testRul[49], 0.0);       // given by RUL_FD001.txt
            assertEquals(40 + 49, testRul[0], 0.0);   // 49 cycles earlier
        }
    }

    @Test
    void validationSplitMovesWholeEngines() throws Exception {
        try (SensorStore store = SensorStore.open("jdbc:sqlite::memory:")) {
            store.insert(SensorStore.TRAIN, 1, engine(1, 30, 0));
            store.insert(SensorStore.TRAIN, 1, engine(2, 40, 0));
            store.markValidation(List.of(1002));
            assertEquals(30, store.count(SensorStore.TRAIN));
            assertEquals(40, store.count(SensorStore.VAL));
            assertEquals(List.of(1001), store.enginesBySubset(SensorStore.TRAIN).get("FD001"));
        }
    }

    @Test
    void conditionStatsAndSensorSelection() throws Exception {
        try (SensorStore store = SensorStore.open("jdbc:sqlite::memory:")) {
            store.insert(SensorStore.TRAIN, 1, engine(1, 101, 1.0));
            List<Long> ids = new ArrayList<>();
            double[][] ops = store.operatingSettings(ids);
            store.setConditions(ids, new int[ops.length]); // everything in condition 0
            SensorStore.ConditionStats stats = store.conditionStats(SensorStore.TRAIN, 1);
            assertEquals(101, stats.rows()[0]);
            assertEquals(501 + 51, stats.mean()[0][1], 1e-9); // s2 = 501 + cycle, mean cycle 51
            // only s2 changes, so it is the only informative sensor
            assertArrayEquals(new int[] {1}, ConditionScaler.informativeSensors(stats, 1e-3));
            ConditionScaler scaler = new ConditionScaler(stats, new int[] {1});
            double[] raw = new double[21];
            raw[1] = 501 + 51;
            assertEquals(0, scaler.transform(0, raw)[0], 1e-9);
        }
    }

    @Test
    void readerRejectsMalformedLines() {
        assertThrows(IllegalArgumentException.class, () -> CmapssReader.read(
                java.nio.file.Files.writeString(java.nio.file.Files.createTempFile("bad", ".txt"), "1 2 3\n")));
    }

    @Test
    void windowFeaturesGiveLastMeanAndSlope() {
        double[][] ramp = new double[40][1];
        for (int i = 0; i < 40; i++) ramp[i][0] = 2.0 * i;
        double[] f = WindowFeatures.at(ramp, 39, 30);
        assertEquals(78, f[0], 1e-9);              // last
        assertEquals(2.0 * (10 + 39) / 2, f[1], 1e-9); // mean of cycles 10..39
        assertEquals(2.0, f[2], 1e-9);             // slope per cycle
    }

    @Test
    void shortSeriesArePaddedWithTheFirstRow() {
        double[][] s = {{5}, {5}, {8}};
        double[] f = WindowFeatures.at(s, 2, 30);
        assertEquals(8, f[0], 1e-9);
        assertEquals((29 * 5 + 8) / 30.0, f[1], 1e-9);
        assertTrue(f[2] > 0);
        assertEquals(List.of("last_s2", "mean_s2", "slope_s2"), WindowFeatures.names(List.of("s2")));
    }

    @Test
    void phmScorePenalisesLatePredictionsMore() {
        double[] truth = {50};
        double early = Metrics.phm08(truth, new double[] {40});
        double late = Metrics.phm08(truth, new double[] {60});
        assertEquals(Math.exp(10 / 13.0) - 1, early, 1e-12);
        assertEquals(Math.exp(1) - 1, late, 1e-12);
        assertTrue(late > early);
        assertEquals(10, Metrics.rmse(new double[] {0, 0}, new double[] {10, -10}), 1e-12);
        assertEquals(0.5, Metrics.lateShare(new double[] {0, 0}, new double[] {10, -10}), 1e-12);
    }

    @Test
    void jsonEscapesAndNests() {
        String s = Json.write(Map.of("a", List.of(1, 2.5), "b", "x\"y"));
        assertTrue(s.contains("[1, 2.5]") && s.contains("\"x\\\"y\""), s);
    }
}
