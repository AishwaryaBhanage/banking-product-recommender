import { useCallback, useEffect, useState } from "react";
import { api, ApiDownError, LogRow, RULE_TEXT, Stats } from "../api";

function ms(value: number | null) {
  return value === null ? "–" : `${value.toFixed(1)} ms`;
}

export default function Activity() {
  const [stats, setStats] = useState<Stats | null>(null);
  const [rows, setRows] = useState<LogRow[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    setError(null);
    Promise.all([api.stats(), api.logs(20)])
      .then(([s, l]) => {
        setStats(s);
        setRows(l);
      })
      .catch((e) =>
        setError(e instanceof ApiDownError ? "The API is not reachable." : (e as Error).message),
      );
  }, []);
  useEffect(load, [load]);

  if (error)
    return (
      <p className="state bad" role="alert">
        {error}
      </p>
    );
  if (!stats || !rows)
    return (
      <p className="state" role="status">
        Loading…
      </p>
    );

  return (
    <section>
      <div className="title-row">
        <h1>Activity</h1>
        <button type="button" className="secondary" onClick={load}>
          Refresh
        </button>
      </div>
      <div className="tiles">
        <Tile label="Recommendation requests" value={stats.requests.toLocaleString()} />
        <Tile label="Latency p50" value={ms(stats.latency_ms_p50)} />
        <Tile label="Latency p95" value={ms(stats.latency_ms_p95)} />
        <Tile label="Demo feedback: accepted" value={stats.feedback_accepted.toLocaleString()} />
        <Tile label="Demo feedback: rejected" value={stats.feedback_rejected.toLocaleString()} />
      </div>
      <p className="muted small">
        Latency is server time to fetch features, score and explain, on this machine.
      </p>

      <h2>Latest {rows.length} recommendations</h2>
      {rows.length === 0 ? (
        <p className="state">No requests yet.</p>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Log</th>
                <th>Time</th>
                <th>Customer</th>
                <th>Recommended</th>
                <th>Hidden by a rule</th>
                <th className="num">Latency</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.id}>
                  <td>#{row.id}</td>
                  <td>{new Date(row.created_at).toLocaleString()}</td>
                  <td>{row.customer_id}</td>
                  <td>{row.products.join(", ") || "–"}</td>
                  <td>
                    {row.filtered.length === 0
                      ? "–"
                      : row.filtered.map((f) => RULE_TEXT[f.rule] ?? f.rule).join("; ")}
                  </td>
                  <td className="num">{ms(row.latency_ms)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

function Tile({ label, value }: { label: string; value: string }) {
  return (
    <div className="tile">
      <div className="tile-label">{label}</div>
      <div className="tile-value">{value}</div>
    </div>
  );
}
