package io.github.sushantdagar.rul4j;

import io.github.sushantdagar.rul4j.serve.PredictionServer;
import java.nio.file.Files;
import java.nio.file.Path;

/** Command-line entry point: {@code train} or {@code serve}. */
public final class Main {

    private Main() {}

    public static void main(String[] args) throws Exception {
        if (args.length == 0 || args[0].equals("-h") || args[0].equals("--help")) {
            usage();
            return;
        }
        switch (args[0]) {
            case "train" -> {
                Path data = Path.of(option(args, "--data", "data/raw"));
                Path out = Path.of(option(args, "--out", "."));
                if (!Files.exists(data.resolve("train_FD001.txt"))) {
                    System.err.println("C-MAPSS files not found in " + data + " (run scripts/fetch-data.sh)");
                    System.exit(2);
                }
                Pipeline.Config cfg = Pipeline.Config.defaults(data, out);
                if (flag(args, "--quick")) cfg = cfg.quickMode();
                new Pipeline(cfg).run();
            }
            case "serve" -> {
                Path model = Path.of(option(args, "--model", "models/rul4j-forest.bin"));
                int port = Integer.parseInt(option(args, "--port", "8080"));
                PredictionServer server = new PredictionServer(RulModel.load(model), port);
                server.start();
                System.out.println("rul4j serving " + model + " on http://localhost:" + server.port()
                        + "  (GET /health, POST /predict)");
            }
            default -> {
                usage();
                System.exit(2);
            }
        }
    }

    private static String option(String[] args, String name, String fallback) {
        for (int i = 1; i < args.length - 1; i++) if (args[i].equals(name)) return args[i + 1];
        return fallback;
    }

    private static boolean flag(String[] args, String name) {
        for (String a : args) if (a.equals(name)) return true;
        return false;
    }

    private static void usage() {
        System.out.println("""
                rul4j - jet engine remaining-useful-life prediction in pure Java

                  java -jar target/rul4j.jar train [--data data/raw] [--out .] [--quick]
                  java -jar target/rul4j.jar serve [--model models/rul4j-forest.bin] [--port 8080]
                """);
    }
}
