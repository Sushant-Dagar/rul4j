package io.github.sushantdagar.rul4j;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.sushantdagar.rul4j.data.SensorStore.ConditionStats;
import io.github.sushantdagar.rul4j.features.ConditionScaler;
import io.github.sushantdagar.rul4j.ml.KMeans;
import io.github.sushantdagar.rul4j.ml.MeanBaseline;
import io.github.sushantdagar.rul4j.serve.PredictionServer;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;

class ServerTest {

    private static RulModel tinyModel() {
        double[][] ops = {{0, 0, 100}, {0.001, 0, 100}, {42, 0.84, 100}, {42.001, 0.84, 100}};
        KMeans km = new KMeans(2).fit(ops, 2, 20, 1);
        double[][] mean = new double[2][21];
        double[][] std = new double[2][21];
        for (double[] r : std) java.util.Arrays.fill(r, 1);
        ConditionScaler scaler = new ConditionScaler(new ConditionStats(mean, std, new long[] {2, 2}), new int[] {0, 1});
        return new RulModel(km, scaler, 30, 125, new MeanBaseline(new double[] {80, 100}));
    }

    @Test
    void modelSurvivesSaveAndLoad() throws Exception {
        Path f = Files.createTempFile("rul4j", ".bin");
        tinyModel().save(f);
        RulModel back = RulModel.load(f);
        RulModel.Prediction p = back.predict(new double[][] {new double[24]});
        assertEquals(90, p.rul(), 1e-9);
        assertEquals(1, p.cyclesUsed());
    }

    @Test
    void predictEndpointAcceptsRawCmapssRows() throws Exception {
        PredictionServer server = new PredictionServer(tinyModel(), 0);
        server.start();
        try {
            HttpClient client = HttpClient.newHttpClient();
            String base = "http://localhost:" + server.port();
            StringBuilder body = new StringBuilder();
            for (int c = 1; c <= 3; c++) {
                body.append("1 ").append(c).append(" 42.0 0.84 100");
                for (int s = 0; s < 21; s++) body.append(" 1.0");
                body.append('\n');
            }
            HttpResponse<String> ok = client.send(HttpRequest.newBuilder(URI.create(base + "/predict"))
                    .POST(HttpRequest.BodyPublishers.ofString(body.toString())).build(), HttpResponse.BodyHandlers.ofString());
            assertEquals(200, ok.statusCode());
            assertTrue(ok.body().contains("\"rul\": 90") && ok.body().contains("\"cycles_used\": 3"), ok.body());

            HttpResponse<String> bad = client.send(HttpRequest.newBuilder(URI.create(base + "/predict"))
                    .POST(HttpRequest.BodyPublishers.ofString("1 2 3")).build(), HttpResponse.BodyHandlers.ofString());
            assertEquals(400, bad.statusCode());

            HttpResponse<String> wrongMethod = client.send(HttpRequest.newBuilder(URI.create(base + "/predict")).GET().build(),
                    HttpResponse.BodyHandlers.ofString());
            assertEquals(405, wrongMethod.statusCode());
        } finally {
            server.stop();
        }
    }
}
