package io.github.sushantdagar.rul4j.data;

import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.Collection;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.StringJoiner;

/**
 * SQL store for raw sensor readings (SQLite over JDBC).
 *
 * <p>Labelling (remaining useful life), the train/validation split and the per-condition
 * normalisation statistics are all computed in SQL, so the same numbers can be inspected
 * with any SQL client: {@code sqlite3 data/cmapss.db}.
 */
public final class SensorStore implements AutoCloseable {

    public static final String TRAIN = "train";
    public static final String VAL = "val";
    public static final String TEST = "test";

    private static final int SENSORS = CmapssReader.SENSORS;
    private final Connection conn;

    /** A whole engine's history, ordered by cycle. */
    public record EngineSeries(int engine, String subset, int[] cycles, int[] conditions,
                               double[][] sensors, double[] rul) {
        public int length() { return cycles.length; }
    }

    /** Per flight condition: mean and standard deviation of each of the 21 sensors. */
    public record ConditionStats(double[][] mean, double[][] std, long[] rows) {}

    private SensorStore(Connection conn) { this.conn = conn; }

    /** {@code jdbc:sqlite::memory:} for tests, {@code jdbc:sqlite:data/cmapss.db} for a file. */
    public static SensorStore open(String jdbcUrl) throws SQLException {
        Connection c = DriverManager.getConnection(jdbcUrl);
        try (Statement st = c.createStatement()) {
            st.execute("PRAGMA journal_mode = OFF");
            st.execute("PRAGMA synchronous = OFF");
        }
        SensorStore store = new SensorStore(c);
        store.createSchema();
        return store;
    }

    private void createSchema() throws SQLException {
        StringJoiner sensorCols = new StringJoiner(", ");
        for (int i = 1; i <= SENSORS; i++) sensorCols.add("s" + i + " REAL NOT NULL");
        try (Statement st = conn.createStatement()) {
            st.execute("DROP TABLE IF EXISTS readings");
            st.execute("DROP TABLE IF EXISTS rul_at_end");
            st.execute("""
                    CREATE TABLE readings (
                      id INTEGER PRIMARY KEY,
                      split TEXT NOT NULL,
                      subset TEXT NOT NULL,
                      engine INTEGER NOT NULL,
                      unit INTEGER NOT NULL,
                      cycle INTEGER NOT NULL,
                      op1 REAL NOT NULL, op2 REAL NOT NULL, op3 REAL NOT NULL,
                      %s,
                      condition INTEGER NOT NULL DEFAULT -1,
                      rul REAL
                    )""".formatted(sensorCols));
            st.execute("CREATE TABLE rul_at_end (subset TEXT NOT NULL, unit INTEGER NOT NULL, rul INTEGER NOT NULL,"
                    + " PRIMARY KEY (subset, unit))");
        }
    }

    /** Engine ids are made globally unique: FD002 unit 7 becomes engine 2007. */
    public static int engineId(int fd, int unit) { return fd * 1000 + unit; }

    public void insert(String split, int fd, List<CmapssReader.Row> rows) throws SQLException {
        StringJoiner cols = new StringJoiner(", ");
        StringJoiner marks = new StringJoiner(", ");
        for (String c : List.of("split", "subset", "engine", "unit", "cycle", "op1", "op2", "op3")) {
            cols.add(c);
            marks.add("?");
        }
        for (int i = 1; i <= SENSORS; i++) {
            cols.add("s" + i);
            marks.add("?");
        }
        String sql = "INSERT INTO readings (" + cols + ") VALUES (" + marks + ")";
        boolean auto = conn.getAutoCommit();
        conn.setAutoCommit(false);
        try (PreparedStatement ps = conn.prepareStatement(sql)) {
            String subset = "FD00" + fd;
            int n = 0;
            for (CmapssReader.Row r : rows) {
                ps.setString(1, split);
                ps.setString(2, subset);
                ps.setInt(3, engineId(fd, r.unit()));
                ps.setInt(4, r.unit());
                ps.setInt(5, r.cycle());
                for (int i = 0; i < CmapssReader.VALUES; i++) ps.setDouble(6 + i, r.values()[i]);
                ps.addBatch();
                if (++n % 5000 == 0) ps.executeBatch();
            }
            ps.executeBatch();
            conn.commit();
        } finally {
            conn.setAutoCommit(auto);
        }
    }

    public void insertRulAtEnd(int fd, int[] rulAtEnd) throws SQLException {
        try (PreparedStatement ps = conn.prepareStatement("INSERT INTO rul_at_end VALUES (?, ?, ?)")) {
            for (int i = 0; i < rulAtEnd.length; i++) {
                ps.setString(1, "FD00" + fd);
                ps.setInt(2, i + 1);
                ps.setInt(3, rulAtEnd[i]);
                ps.addBatch();
            }
            ps.executeBatch();
        }
    }

    public void createIndexes() throws SQLException {
        try (Statement st = conn.createStatement()) {
            st.execute("CREATE INDEX IF NOT EXISTS idx_engine_cycle ON readings (engine, cycle)");
            st.execute("CREATE INDEX IF NOT EXISTS idx_split ON readings (split, condition)");
        }
    }

    /**
     * Piecewise-linear RUL target, computed in SQL.
     * Training engines run to failure: RUL = last cycle - cycle.
     * Test engines stop early: RUL = (true RUL at the last cycle) + (last cycle - cycle).
     * Both are capped, because an engine far from failure looks healthy.
     */
    public void labelRul(int cap) throws SQLException {
        try (PreparedStatement train = conn.prepareStatement("""
                     UPDATE readings
                        SET rul = MIN(?, last.max_cycle - readings.cycle)
                       FROM (SELECT engine, MAX(cycle) AS max_cycle FROM readings
                              WHERE split <> 'test' GROUP BY engine) AS last
                      WHERE readings.split <> 'test' AND readings.engine = last.engine""");
             PreparedStatement test = conn.prepareStatement("""
                     UPDATE readings
                        SET rul = MIN(?, e.rul + last.max_cycle - readings.cycle)
                       FROM (SELECT engine, subset, unit, MAX(cycle) AS max_cycle FROM readings
                              WHERE split = 'test' GROUP BY engine) AS last
                       JOIN rul_at_end e ON e.subset = last.subset AND e.unit = last.unit
                      WHERE readings.split = 'test' AND readings.engine = last.engine""")) {
            train.setInt(1, cap);
            train.executeUpdate();
            test.setInt(1, cap);
            test.executeUpdate();
        }
    }

    /** Moves whole engines (never single rows) from the training split to validation. */
    public void markValidation(Collection<Integer> engines) throws SQLException {
        try (PreparedStatement ps = conn.prepareStatement(
                "UPDATE readings SET split = 'val' WHERE split = 'train' AND engine = ?")) {
            for (int e : engines) {
                ps.setInt(1, e);
                ps.addBatch();
            }
            ps.executeBatch();
        }
    }

    /** Distinct engine ids per subset for one split, in id order. */
    public Map<String, List<Integer>> enginesBySubset(String split) throws SQLException {
        Map<String, List<Integer>> out = new LinkedHashMap<>();
        try (PreparedStatement ps = conn.prepareStatement(
                "SELECT DISTINCT subset, engine FROM readings WHERE split = ? ORDER BY subset, engine")) {
            ps.setString(1, split);
            try (ResultSet rs = ps.executeQuery()) {
                while (rs.next()) out.computeIfAbsent(rs.getString(1), k -> new ArrayList<>()).add(rs.getInt(2));
            }
        }
        return out;
    }

    /** Row ids and operational settings of every row, in id order (input to clustering). */
    public double[][] operatingSettings(List<Long> idsOut) throws SQLException {
        List<double[]> ops = new ArrayList<>();
        try (Statement st = conn.createStatement();
             ResultSet rs = st.executeQuery("SELECT id, op1, op2, op3 FROM readings ORDER BY id")) {
            while (rs.next()) {
                idsOut.add(rs.getLong(1));
                ops.add(new double[] {rs.getDouble(2), rs.getDouble(3), rs.getDouble(4)});
            }
        }
        return ops.toArray(new double[0][]);
    }

    public void setConditions(List<Long> ids, int[] conditions) throws SQLException {
        boolean auto = conn.getAutoCommit();
        conn.setAutoCommit(false);
        try (PreparedStatement ps = conn.prepareStatement("UPDATE readings SET condition = ? WHERE id = ?")) {
            for (int i = 0; i < conditions.length; i++) {
                ps.setInt(1, conditions[i]);
                ps.setLong(2, ids.get(i));
                ps.addBatch();
                if (i % 5000 == 4999) ps.executeBatch();
            }
            ps.executeBatch();
            conn.commit();
        } finally {
            conn.setAutoCommit(auto);
        }
    }

    /**
     * Per-condition mean and (population) standard deviation of every sensor over one split,
     * as one GROUP BY query. Used to z-score sensors within their flight condition.
     */
    public ConditionStats conditionStats(String split, int conditions) throws SQLException {
        StringJoiner agg = new StringJoiner(", ");
        for (int i = 1; i <= SENSORS; i++) agg.add("AVG(s" + i + "), AVG(s" + i + " * s" + i + ")");
        String sql = "SELECT condition, COUNT(*), " + agg
                + " FROM readings WHERE split = ? GROUP BY condition ORDER BY condition";
        double[][] mean = new double[conditions][SENSORS];
        double[][] std = new double[conditions][SENSORS];
        long[] rows = new long[conditions];
        try (PreparedStatement ps = conn.prepareStatement(sql)) {
            ps.setString(1, split);
            try (ResultSet rs = ps.executeQuery()) {
                while (rs.next()) {
                    int c = rs.getInt(1);
                    if (c < 0 || c >= conditions) throw new IllegalStateException("condition not assigned: " + c);
                    rows[c] = rs.getLong(2);
                    for (int s = 0; s < SENSORS; s++) {
                        double m = rs.getDouble(3 + 2 * s);
                        double m2 = rs.getDouble(4 + 2 * s);
                        mean[c][s] = m;
                        std[c][s] = Math.sqrt(Math.max(0, m2 - m * m));
                    }
                }
            }
        }
        return new ConditionStats(mean, std, rows);
    }

    /** Every engine of one split with its full, cycle-ordered history. */
    public List<EngineSeries> engines(String split) throws SQLException {
        StringJoiner sensorCols = new StringJoiner(", ");
        for (int i = 1; i <= SENSORS; i++) sensorCols.add("s" + i);
        String sql = "SELECT engine, subset, cycle, condition, rul, " + sensorCols
                + " FROM readings WHERE split = ? ORDER BY engine, cycle";
        List<EngineSeries> out = new ArrayList<>();
        try (PreparedStatement ps = conn.prepareStatement(sql)) {
            ps.setString(1, split);
            try (ResultSet rs = ps.executeQuery()) {
                int current = Integer.MIN_VALUE;
                String subset = null;
                List<int[]> meta = new ArrayList<>();
                List<double[]> sensors = new ArrayList<>();
                List<Double> rul = new ArrayList<>();
                while (rs.next()) {
                    int engine = rs.getInt(1);
                    if (engine != current && current != Integer.MIN_VALUE) {
                        out.add(build(current, subset, meta, sensors, rul));
                        meta.clear();
                        sensors.clear();
                        rul.clear();
                    }
                    current = engine;
                    subset = rs.getString(2);
                    meta.add(new int[] {rs.getInt(3), rs.getInt(4)});
                    rul.add(rs.getDouble(5));
                    double[] s = new double[SENSORS];
                    for (int i = 0; i < SENSORS; i++) s[i] = rs.getDouble(6 + i);
                    sensors.add(s);
                }
                if (current != Integer.MIN_VALUE) out.add(build(current, subset, meta, sensors, rul));
            }
        }
        return out;
    }

    private static EngineSeries build(int engine, String subset, List<int[]> meta,
                                      List<double[]> sensors, List<Double> rul) {
        int n = meta.size();
        int[] cycles = new int[n];
        int[] conds = new int[n];
        double[] r = new double[n];
        for (int i = 0; i < n; i++) {
            cycles[i] = meta.get(i)[0];
            conds[i] = meta.get(i)[1];
            r[i] = rul.get(i);
        }
        return new EngineSeries(engine, subset, cycles, conds, sensors.toArray(new double[0][]), r);
    }

    /** Engines, rows and mean engine life (cycles) per subset for one split. */
    public List<Map<String, Object>> summary(String split) throws SQLException {
        List<Map<String, Object>> out = new ArrayList<>();
        try (PreparedStatement ps = conn.prepareStatement("""
                SELECT subset, COUNT(*) AS engines, SUM(n) AS rows, ROUND(AVG(n), 1) AS mean_cycles
                  FROM (SELECT subset, engine, COUNT(*) AS n FROM readings WHERE split = ? GROUP BY engine)
                 GROUP BY subset ORDER BY subset""")) {
            ps.setString(1, split);
            try (ResultSet rs = ps.executeQuery()) {
                while (rs.next()) {
                    Map<String, Object> m = new LinkedHashMap<>();
                    m.put("subset", rs.getString(1));
                    m.put("engines", rs.getInt(2));
                    m.put("rows", rs.getLong(3));
                    m.put("mean_cycles", rs.getDouble(4));
                    out.add(m);
                }
            }
        }
        return out;
    }

    public long count(String split) throws SQLException {
        try (PreparedStatement ps = conn.prepareStatement("SELECT COUNT(*) FROM readings WHERE split = ?")) {
            ps.setString(1, split);
            try (ResultSet rs = ps.executeQuery()) {
                rs.next();
                return rs.getLong(1);
            }
        }
    }

    @Override
    public void close() throws SQLException { conn.close(); }
}
