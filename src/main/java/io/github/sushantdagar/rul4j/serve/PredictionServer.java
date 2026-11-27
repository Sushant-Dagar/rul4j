package io.github.sushantdagar.rul4j.serve;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import io.github.sushantdagar.rul4j.RulModel;
import io.github.sushantdagar.rul4j.eval.Json;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Executors;

/**
 * Small REST API on the JDK's built-in HTTP server.
 *
 * <pre>
 * GET  /health    -> {"status": "ok", ...}
 * POST /predict   body: one reading per line, 24 numbers (op1..op3, s1..s21), oldest first;
 *                 or the raw 26-column C-MAPSS format (unit and cycle first)
 *                 -> {"rul": 87.4, "condition": 0, "cycles_used": 30}
 * </pre>
 */
public final class PredictionServer {

    private static final int MAX_BODY = 1 << 20; // 1 MiB
    private final HttpServer server;

    public PredictionServer(RulModel model, int port) throws IOException {
        server = HttpServer.create(new InetSocketAddress(port), 0);
        server.setExecutor(Executors.newVirtualThreadPerTaskExecutor());
        server.createContext("/health", ex -> {
            if (!method(ex, "GET")) return;
            Map<String, Object> body = new LinkedHashMap<>();
            body.put("status", "ok");
            body.put("model", model.modelName());
            body.put("window", model.window());
            send(ex, 200, body);
        });
        server.createContext("/predict", ex -> {
            if (!method(ex, "POST")) return;
            try {
                double[][] rows = parse(readBody(ex.getRequestBody()));
                RulModel.Prediction p = model.predict(rows);
                Map<String, Object> body = new LinkedHashMap<>();
                body.put("rul", Math.round(p.rul() * 10) / 10.0);
                body.put("condition", p.condition());
                body.put("cycles_used", p.cyclesUsed());
                send(ex, 200, body);
            } catch (IllegalArgumentException e) {
                send(ex, 400, Map.of("error", e.getMessage()));
            }
        });
    }

    /** Parses whitespace- or comma-separated rows; 26-column rows drop their unit and cycle. */
    static double[][] parse(String body) {
        List<double[]> rows = new ArrayList<>();
        int lineNo = 0;
        for (String line : body.split("\\R")) {
            lineNo++;
            line = line.strip();
            if (line.isEmpty() || line.startsWith("#")) continue;
            String[] parts = line.split("[\\s,]+");
            int skip = parts.length == 26 ? 2 : 0;
            if (parts.length - skip != 24) {
                throw new IllegalArgumentException("line " + lineNo + ": expected 24 or 26 numbers, got " + parts.length);
            }
            double[] r = new double[24];
            try {
                for (int i = 0; i < 24; i++) r[i] = Double.parseDouble(parts[i + skip]);
            } catch (NumberFormatException e) {
                throw new IllegalArgumentException("line " + lineNo + ": not a number");
            }
            rows.add(r);
        }
        if (rows.isEmpty()) throw new IllegalArgumentException("empty body: send at least one reading");
        return rows.toArray(new double[0][]);
    }

    private static String readBody(InputStream in) throws IOException {
        byte[] bytes = in.readNBytes(MAX_BODY + 1);
        if (bytes.length > MAX_BODY) throw new IllegalArgumentException("body larger than 1 MiB");
        return new String(bytes, StandardCharsets.UTF_8);
    }

    private static boolean method(HttpExchange ex, String expected) throws IOException {
        if (ex.getRequestMethod().equalsIgnoreCase(expected)) return true;
        ex.getResponseHeaders().add("Allow", expected);
        send(ex, 405, Map.of("error", "use " + expected));
        return false;
    }

    private static void send(HttpExchange ex, int status, Object body) throws IOException {
        byte[] bytes = Json.write(body).getBytes(StandardCharsets.UTF_8);
        ex.getResponseHeaders().add("Content-Type", "application/json");
        ex.sendResponseHeaders(status, bytes.length);
        try (OutputStream os = ex.getResponseBody()) {
            os.write(bytes);
        }
    }

    public void start() { server.start(); }

    public void stop() { server.stop(0); }

    public int port() { return server.getAddress().getPort(); }
}
