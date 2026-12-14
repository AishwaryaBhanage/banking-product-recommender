import { useEffect, useState } from "react";
import { Link, NavLink, Route, Routes } from "react-router-dom";
import { api, Health } from "./api";
import { monthName } from "./format";
import Activity from "./pages/Activity";
import Recommend from "./pages/Recommend";
import ReportPage from "./pages/Report";

type ApiState = { kind: "checking" } | { kind: "down" } | { kind: "up"; health: Health };

export default function App() {
  const [apiState, setApiState] = useState<ApiState>({ kind: "checking" });

  useEffect(() => {
    let live = true;
    let timer: ReturnType<typeof setTimeout>;
    // Re-check quickly while the API is down, and slowly once it is up.
    const check = () =>
      api
        .health()
        .then((health) => {
          if (!live) return;
          setApiState({ kind: "up", health });
          timer = setTimeout(check, 30_000);
        })
        .catch(() => {
          if (!live) return;
          setApiState({ kind: "down" });
          timer = setTimeout(check, 5_000);
        });
    void check();
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, []);

  const healthy = apiState.kind === "up" && apiState.health.status === "ok";
  return (
    <>
      <header className="appbar">
        <div className="container appbar-inner">
          <Link to="/" className="brand">
            <span className="brand-mark" aria-hidden="true">
              <svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor">
                <rect x="2" y="9" width="3" height="5" rx="1" />
                <rect x="6.5" y="5.5" width="3" height="8.5" rx="1" />
                <rect x="11" y="2" width="3" height="12" rx="1" />
              </svg>
            </span>
            <span className="brand-name">Next-Best Product</span>
          </Link>
          <nav aria-label="Main">
            <NavLink to="/" end>
              Recommend
            </NavLink>
            <NavLink to="/report">Model report</NavLink>
            <NavLink to="/activity">Activity</NavLink>
          </nav>
          <div className="appbar-meta">
            <span className="status" role="status">
              <span
                className={`dot ${apiState.kind === "checking" ? "" : healthy ? "ok" : "down"}`}
              />
              {apiState.kind === "checking"
                ? "Checking API"
                : apiState.kind === "down"
                  ? "API unreachable"
                  : healthy
                    ? "API connected"
                    : "Database unavailable"}
            </span>
            <span className="env">Demo environment</span>
          </div>
        </div>
      </header>
      <main className="container">
        <Routes>
          <Route path="/" element={<Recommend />} />
          <Route path="/report" element={<ReportPage />} />
          <Route path="/activity" element={<Activity />} />
          <Route path="*" element={<p className="state">Page not found.</p>} />
        </Routes>
      </main>
      <footer className="container">
        <div className="footer">
          <span>
            Public Santander data, 2015 to 2016. Scores rank products; they are not probabilities
            of buying.
          </span>
          {apiState.kind === "up" && (
            <span>
              Model <span className="mono">{apiState.health.model_version}</span> · data as of{" "}
              {monthName(apiState.health.features_month)}
            </span>
          )}
        </div>
      </footer>
    </>
  );
}
