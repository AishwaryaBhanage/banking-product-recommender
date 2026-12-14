import { NavLink, Route, Routes } from "react-router-dom";
import Activity from "./pages/Activity";
import Recommend from "./pages/Recommend";
import ReportPage from "./pages/Report";

export default function App() {
  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          Next-best product recommender <span className="tag">local demo</span>
        </div>
        <nav>
          <NavLink to="/" end>
            Recommend
          </NavLink>
          <NavLink to="/report">Model report</NavLink>
          <NavLink to="/activity">Activity</NavLink>
        </nav>
      </header>
      <main>
        <Routes>
          <Route path="/" element={<Recommend />} />
          <Route path="/report" element={<ReportPage />} />
          <Route path="/activity" element={<Activity />} />
          <Route path="*" element={<p className="state">Page not found.</p>} />
        </Routes>
      </main>
      <footer>
        Public Santander data from 2015 and 2016. Scores rank products; they are not probabilities
        of buying.
      </footer>
    </div>
  );
}
