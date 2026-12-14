import { useCallback, useEffect, useState } from "react";
import { api, ApiDownError, LogRow, RULE_TEXT, Stats } from "../api";
import { ms } from "../format";

const TIME = new Intl.DateTimeFormat(undefined, {
  month: "short",
  day: "numeric",
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
});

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
      <div className="stack" role="status">
        <span className="sr-only">Loading…</span>
        <div className="skeleton" style={{ height: 96 }} />
        <div className="skeleton" style={{ height: 320 }} />
      </div>
    );

  return (
    <section>
      <div className="page-head">
        <div>
          <h1>Activity</h1>
          <p>
            Every recommendation request is logged with its model version, latency and any product
            an eligibility rule removed.
          </p>
        </div>
        <button type="button" className="secondary" onClick={load}>
          Refresh
        </button>
      </div>

      <div className="tiles">
        <Tile label="Recommendation requests" value={stats.requests.toLocaleString()} sub="since the log began" />
        <Tile label="Latency p50" value={ms(stats.latency_ms_p50)} sub="server time" />
        <Tile label="Latency p95" value={ms(stats.latency_ms_p95)} sub="server time" />
        <Tile
          label="Feedback accepted"
          value={stats.feedback_accepted.toLocaleString()}
          sub="demo clicks"
        />
        <Tile
          label="Feedback dismissed"
          value={stats.feedback_rejected.toLocaleString()}
          sub="demo clicks"
        />
      </div>

      <div className="card">
        <div className="card-head">
          <h2>Latest {rows.length} recommendations</h2>
          <span className="muted small">
            Latency covers feature fetch, scoring and explanation on this machine
          </span>
        </div>
        {rows.length === 0 ? (
          <div className="card-body muted">No requests yet.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Log</th>
                  <th>Time</th>
                  <th>Customer</th>
                  <th>Recommended</th>
                  <th>Removed by a rule</th>
                  <th className="num">Latency</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.id}>
                    <td className="muted num" style={{ textAlign: "left" }}>
                      #{row.id}
                    </td>
                    <td className="num" style={{ textAlign: "left" }}>
                      {TIME.format(new Date(row.created_at))}
                    </td>
                    <td className="num" style={{ textAlign: "left" }}>
                      {row.customer_id}
                    </td>
                    <td>{row.products.join(", ") || "–"}</td>
                    <td>
                      {row.filtered.length === 0 ? (
                        <span className="muted">–</span>
                      ) : (
                        row.filtered.map((f) => (
                          <span className="badge warn" key={`${f.product}-${f.rule}`}>
                            {RULE_TEXT[f.rule] ?? f.rule}
                          </span>
                        ))
                      )}
                    </td>
                    <td className="num">{ms(row.latency_ms)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </section>
  );
}

function Tile({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="tile">
      <div className="tile-label">{label}</div>
      <div className="tile-value">{value}</div>
      {sub && <div className="tile-sub">{sub}</div>}
    </div>
  );
}
