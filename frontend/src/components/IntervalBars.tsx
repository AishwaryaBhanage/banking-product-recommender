export interface BarRow {
  label: string;
  sublabel?: string;
  value: number;
  low?: number;
  high?: number;
  series?: 1 | 2;
}

/** Horizontal bars from zero with an optional interval whisker and the value written beside each. */
export default function IntervalBars({
  rows,
  max,
  digits = 3,
}: {
  rows: BarRow[];
  max: number;
  digits?: number;
}) {
  const at = (v: number) => `${Math.max(0, Math.min(1, v / max)) * 100}%`;
  return (
    <div className="bars" role="table">
      {rows.map((row, i) => {
        const interval =
          row.low !== undefined && row.high !== undefined
            ? `95% interval ${row.low.toFixed(digits)} to ${row.high.toFixed(digits)}`
            : "";
        return (
          <div className={`bars-row${row.label ? "" : " grouped"}`} role="row" key={`${row.label}-${i}`}>
            <div className="bars-label" role="rowheader">
              {row.label}
              {row.sublabel && <span className="muted"> {row.sublabel}</span>}
            </div>
            <div className="bars-track" title={`${row.label}: ${row.value.toFixed(digits)} ${interval}`}>
              <div className={`bars-fill series-${row.series ?? 1}`} style={{ width: at(row.value) }} />
              {row.low !== undefined && row.high !== undefined && (
                <div
                  className="bars-whisker"
                  style={{ left: at(row.low), width: `calc(${at(row.high)} - ${at(row.low)})` }}
                />
              )}
            </div>
            <div className="bars-value" role="cell">
              {row.value.toFixed(digits)}
              {interval && (
                <span className="muted">
                  {" "}
                  [{row.low!.toFixed(digits)}, {row.high!.toFixed(digits)}]
                </span>
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}
