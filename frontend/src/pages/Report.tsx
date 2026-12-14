import { useEffect, useState } from "react";
import { api, ApiDownError, MODEL_LABEL, Report } from "../api";
import IntervalBars from "../components/IntervalBars";
import { monthName, signed } from "../format";

const SLICE_LABEL: Record<string, string> = {
  reactivation: "Re-activations only",
  first_time: "First-time adds only",
  mixed: "Mixed",
};
const ABLATION_LABEL: Record<string, string> = {
  history: "History features",
  holdings: "Current holdings",
  demographics: "Demographics",
};

export default function ReportPage() {
  const [report, setReport] = useState<Report | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .report()
      .then(setReport)
      .catch((e) =>
        setError(e instanceof ApiDownError ? "The API is not reachable." : (e as Error).message),
      );
  }, []);

  if (error)
    return (
      <p className="state bad" role="alert">
        {error}
      </p>
    );
  if (!report)
    return (
      <div className="stack" role="status">
        <span className="sr-only">Loading…</span>
        <div className="skeleton" style={{ height: 96 }} />
        <div className="skeleton" style={{ height: 280 }} />
      </div>
    );

  const k = report.k;
  const name = (model: string) => MODEL_LABEL[model] ?? model;
  const models = [...report.models].sort((a, b) => b.map_adders - a.map_adders);
  const lightgbm = report.models.find((m) => m.model === "lightgbm");
  const headline = report.comparisons.find((c) => c.a === "lightgbm" && c.b === "reactivation");
  return (
    <section>
      <div className="page-head">
        <div>
          <h1>Model report</h1>
          <p>
            Held-out test month {monthName(report.test_month)}, scored once after the models were
            frozen. Results cover the customers who added at least one product.
          </p>
        </div>
        <span className="badge">Frozen before test scoring</span>
      </div>

      <div className="tiles">
        {lightgbm && (
          <div className="tile">
            <div className="tile-label">LightGBM test MAP@{k}</div>
            <div className="tile-value">{lightgbm.map_adders.toFixed(3)}</div>
            <div className="tile-sub">
              95% interval {lightgbm.ci95[0].toFixed(3)} to {lightgbm.ci95[1].toFixed(3)}
            </div>
          </div>
        )}
        {headline && (
          <div className="tile">
            <div className="tile-label">Gain over re-activation rule</div>
            <div className="tile-value">{signed(headline.mean_difference)}</div>
            <div className="tile-sub">
              95% paired interval {headline.ci95[0].toFixed(3)} to {headline.ci95[1].toFixed(3)}
            </div>
          </div>
        )}
        <div className="tile">
          <div className="tile-label">Customers who added a product</div>
          <div className="tile-value">{report.adders.toLocaleString()}</div>
          <div className="tile-sub">evaluated in the test month</div>
        </div>
        <div className="tile">
          <div className="tile-label">Customers scored</div>
          <div className="tile-value">{report.customers.toLocaleString()}</div>
          <div className="tile-sub">in the test month</div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-head">
            <h2>Test MAP@{k} by model</h2>
          </div>
          <div className="card-body">
            <IntervalBars
              max={1}
              rows={models.map((m) => ({
                label: name(m.model),
                value: m.map_adders,
                low: m.ci95[0],
                high: m.ci95[1],
              }))}
            />
          </div>
          <div className="card-foot">
            Black marks are 95% bootstrap intervals for each model on its own (descriptive).
          </div>
        </div>

        <div className="card">
          <div className="card-head">
            <h2>First-time adds vs re-activations</h2>
            <div className="legend">
              <span className="key series-1" /> LightGBM
              <span className="key series-2" /> Re-activation rule
            </div>
          </div>
          <div className="card-body">
            <IntervalBars
              max={1}
              rows={report.add_type_slice.flatMap((s) => [
                {
                  label: SLICE_LABEL[s.group] ?? s.group,
                  sublabel: `n = ${s.n.toLocaleString()}`,
                  value: s.map_lightgbm,
                  series: 1 as const,
                },
                { label: "", value: s.map_reactivation, series: 2 as const },
              ])}
            />
          </div>
          <div className="card-foot">
            The model's gain is on first-time adds; the simple rule already ranks re-activations
            well.
          </div>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 16 }}>
        <div className="card-head">
          <h2>Pre-registered paired comparisons</h2>
          <span className="muted small">Mean per-customer difference in AP@{k}, test month</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Comparison</th>
                <th className="num">Mean difference</th>
                <th className="num">95% paired bootstrap interval</th>
                <th>Reading</th>
              </tr>
            </thead>
            <tbody>
              {report.comparisons.map((c) => {
                const excludesZero = c.ci95[0] > 0 || c.ci95[1] < 0;
                return (
                  <tr key={`${c.a}-${c.b}`}>
                    <td>
                      {name(c.a)} <span className="muted">minus</span> {name(c.b)}
                    </td>
                    <td className="num">{signed(c.mean_difference, 4)}</td>
                    <td className="num">
                      {signed(c.ci95[0], 4)} to {signed(c.ci95[1], 4)}
                    </td>
                    <td>
                      {excludesZero ? (
                        <span className="badge good">
                          {name(c.mean_difference > 0 ? c.a : c.b)} ranks better
                        </span>
                      ) : (
                        <span className="badge">No measurable difference</span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-head">
            <h2>MAP@{k} lost when a feature group is removed</h2>
          </div>
          <div className="card-body">
            <IntervalBars
              max={Math.max(...report.ablation.map((a) => a.ci95[1])) * 1.15}
              rows={report.ablation.map((a) => ({
                label: ABLATION_LABEL[a.group] ?? a.group,
                sublabel: `${a.dropped_features} features`,
                value: a.map_drop,
                low: a.ci95[0],
                high: a.ci95[1],
              }))}
            />
          </div>
          <div className="card-foot">
            Run on the {report.ablation_split} month (full model MAP@{k}{" "}
            {report.ablation_full_map.toFixed(3)}). Groups overlap, so the drops do not add up.
          </div>
        </div>

        <div className="card">
          <div className="card-head">
            <h2>How to read these numbers</h2>
          </div>
          <div className="card-body">
            <ul className="notes">
              {report.notes.map((note) => (
                <li key={note}>{note}</li>
              ))}
            </ul>
          </div>
        </div>
      </div>
    </section>
  );
}
