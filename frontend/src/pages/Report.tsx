import { useEffect, useState } from "react";
import { api, ApiDownError, MODEL_LABEL, Report } from "../api";
import IntervalBars from "../components/IntervalBars";

const SLICE_LABEL: Record<string, string> = {
  reactivation: "All adds are re-activations",
  first_time: "All adds are first-time",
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
      <p className="state" role="status">
        Loading…
      </p>
    );

  const k = report.k;
  const models = [...report.models].sort((a, b) => b.map_adders - a.map_adders);
  const headline = report.comparisons.find((c) => c.a === "lightgbm" && c.b === "reactivation");
  return (
    <section>
      <h1>Model report</h1>
      <p className="muted">
        Test month {report.test_month}, scored once after the models were frozen.{" "}
        {report.adders.toLocaleString()} of {report.customers.toLocaleString()} customers add a
        product; results are for those customers.
      </p>

      {headline && (
        <div className="tiles">
          <div className="tile">
            <div className="tile-label">LightGBM minus re-activation rule, MAP@{k}</div>
            <div className="tile-value">+{headline.mean_difference.toFixed(3)}</div>
            <div className="muted small">
              95% paired bootstrap interval {headline.ci95[0].toFixed(3)} to{" "}
              {headline.ci95[1].toFixed(3)}
            </div>
          </div>
        </div>
      )}

      <div className="card">
        <h2>Test MAP@{k} by model</h2>
        <IntervalBars
          max={1}
          rows={models.map((m) => ({
            label: MODEL_LABEL[m.model] ?? m.model,
            value: m.map_adders,
            low: m.ci95[0],
            high: m.ci95[1],
          }))}
        />
        <p className="muted small">
          Black marks are 95% bootstrap intervals for each model on its own (descriptive). The
          pre-registered tests compare models pair by pair on the same customers.
        </p>
      </div>

      <div className="card">
        <h2>First-time adds vs re-activations</h2>
        <div className="legend">
          <span className="key series-1" /> LightGBM
          <span className="key series-2" /> Re-activation rule
        </div>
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
        <p className="muted small">
          MAP@{k} on the test month. The model's gain is on first-time adds; the simple rule
          already ranks re-activations well.
        </p>
      </div>

      <div className="card">
        <h2>Ablation: MAP@{k} lost when a feature group is removed</h2>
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
        <p className="muted small">
          Run on the {report.ablation_split} month (full model MAP@{k}{" "}
          {report.ablation_full_map.toFixed(3)}). Groups overlap, so the drops do not add up.
        </p>
      </div>

      <ul className="muted small notes">
        {report.notes.map((note) => (
          <li key={note}>{note}</li>
        ))}
      </ul>
    </section>
  );
}
