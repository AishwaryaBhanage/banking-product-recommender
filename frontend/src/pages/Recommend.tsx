import { FormEvent, useState } from "react";
import {
  api,
  ApiDownError,
  ApiError,
  Customer,
  Recommendation,
  RecommendationResponse,
} from "../api";
import ScoreBar from "../components/ScoreBar";
import { monthName, tenure } from "../format";

type State =
  | { kind: "idle" }
  | { kind: "loading" }
  | { kind: "not_found"; message: string }
  | { kind: "api_down" }
  | { kind: "error"; message: string }
  | { kind: "ok"; customer: Customer; answer: RecommendationResponse };

type Vote = "sending" | "accepted" | "rejected" | "failed";

const EXAMPLES = [
  { id: 1338190, label: "Customer 1338190" },
  { id: 351082, label: "Customer 351082 · eligibility rule applies" },
];

export default function Recommend() {
  const [input, setInput] = useState("");
  const [state, setState] = useState<State>({ kind: "idle" });
  const [votes, setVotes] = useState<Record<string, Vote>>({});

  async function load(id: number) {
    setState({ kind: "loading" });
    setVotes({});
    try {
      const [customer, answer] = await Promise.all([api.customer(id), api.recommend(id)]);
      setState({ kind: "ok", customer, answer });
    } catch (error) {
      if (error instanceof ApiDownError) setState({ kind: "api_down" });
      else if (error instanceof ApiError && error.status === 404)
        setState({ kind: "not_found", message: error.message });
      else setState({ kind: "error", message: error instanceof Error ? error.message : "Error" });
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    const id = Number(input);
    if (input.trim() !== "" && Number.isInteger(id) && id > 0) void load(id);
  }

  function open(id: number) {
    setInput(String(id));
    void load(id);
  }

  async function random() {
    try {
      const { customer_id } = await api.randomCustomer();
      open(customer_id);
    } catch (error) {
      setState(
        error instanceof ApiDownError
          ? { kind: "api_down" }
          : { kind: "error", message: error instanceof Error ? error.message : "Error" },
      );
    }
  }

  async function vote(logId: number, product: string, accepted: boolean) {
    setVotes((v) => ({ ...v, [product]: "sending" }));
    try {
      await api.feedback(logId, product, accepted);
      setVotes((v) => ({ ...v, [product]: accepted ? "accepted" : "rejected" }));
    } catch {
      setVotes((v) => ({ ...v, [product]: "failed" }));
    }
  }

  const busy = state.kind === "loading";
  return (
    <section>
      <div className="page-head">
        <div>
          <h1>Recommendations</h1>
          <p>
            The three products a customer is most likely to add next month, ranked by the frozen
            model, with the reasons behind each score.
          </p>
        </div>
      </div>

      <form className="card card-pad lookup" onSubmit={submit}>
        <div className="field">
          <label htmlFor="customer-id">Customer ID</label>
          <input
            id="customer-id"
            inputMode="numeric"
            autoComplete="off"
            placeholder="e.g. 1338190"
            value={input}
            onChange={(e) => setInput(e.target.value)}
          />
        </div>
        <button type="submit" disabled={busy}>
          Get recommendations
        </button>
        <button type="button" className="secondary" onClick={random} disabled={busy}>
          Random customer
        </button>
      </form>

      <div style={{ marginTop: 20 }}>
        {state.kind === "idle" && (
          <div className="card empty">
            <h2>Look up a customer</h2>
            <p>
              Enter a customer ID above, pick a random customer, or start with one of these
              examples.
            </p>
            <div className="examples">
              {EXAMPLES.map((example) => (
                <button
                  key={example.id}
                  type="button"
                  className="secondary small"
                  onClick={() => open(example.id)}
                >
                  {example.label}
                </button>
              ))}
            </div>
          </div>
        )}
        {state.kind === "loading" && (
          <div className="workspace" role="status" style={{ marginTop: 0 }}>
            <span className="sr-only">Loading…</span>
            <div className="skeleton" style={{ height: 300 }} />
            <div className="stack">
              <div className="skeleton" style={{ height: 150 }} />
              <div className="skeleton" style={{ height: 150 }} />
              <div className="skeleton" style={{ height: 150 }} />
            </div>
          </div>
        )}
        {state.kind === "not_found" && (
          <p className="state warn" role="alert">
            {state.message}
          </p>
        )}
        {state.kind === "api_down" && (
          <p className="state bad" role="alert">
            The API is not reachable. Start it with <code>docker compose up</code> and try again.
          </p>
        )}
        {state.kind === "error" && (
          <p className="state bad" role="alert">
            Something went wrong: {state.message}
          </p>
        )}
      </div>
      {state.kind === "ok" && (
        <Result customer={state.customer} answer={state.answer} votes={votes} onVote={vote} />
      )}
    </section>
  );
}

function Result({
  customer,
  answer,
  votes,
  onVote,
}: {
  customer: Customer;
  answer: RecommendationResponse;
  votes: Record<string, Vote>;
  onVote: (logId: number, product: string, accepted: boolean) => void;
}) {
  const topScore = answer.recommendations[0]?.score ?? 0;
  const hidden = answer.filtered.length;
  return (
    <div className="workspace" style={{ marginTop: 0 }}>
      <aside className="card profile" aria-label="Customer profile">
        <div className="card-pad">
          <p className="overline">Customer</p>
          <h2 className="profile-id">
            <span className="sr-only">Customer </span>
            {customer.customer_id}
          </h2>
        </div>
        <div className="profile-block">
          <dl className="kv">
            <dt>Age band</dt>
            <dd>{customer.age_band}</dd>
            <dt>Tenure</dt>
            <dd>{tenure(customer.tenure_months)}</dd>
            <dt>Data as of</dt>
            <dd>{monthName(customer.features_month)}</dd>
            <dt>Products held</dt>
            <dd>{customer.holdings.length}</dd>
          </dl>
        </div>
        <div className="profile-block">
          <p className="overline">Current holdings</p>
          {customer.holdings.length === 0 ? (
            <p className="muted" style={{ margin: 0 }}>
              No products held.
            </p>
          ) : (
            <ul className="chips" aria-label="Current holdings">
              {customer.holdings.map((h) => (
                <li className="chip" key={h.product}>
                  {h.name}
                </li>
              ))}
            </ul>
          )}
        </div>
        <div className="profile-block">
          <p className="overline">This request</p>
          <dl className="kv">
            <dt>Model</dt>
            <dd className="mono">{answer.model_version}</dd>
            <dt>Log ID</dt>
            <dd>#{answer.log_id}</dd>
          </dl>
        </div>
      </aside>

      <div>
        <div className="section-head">
          <h2>
            Top {answer.recommendations.length} for {monthName(answer.recommended_for)}
          </h2>
          {hidden > 0 && (
            <p className="note" role="note">
              {hidden} product{hidden === 1 ? "" : "s"} hidden: eligibility rule
            </p>
          )}
        </div>
        {answer.recommendations.length === 0 && (
          <p className="state">This customer already holds every eligible product.</p>
        )}
        <ol className="recs">
          {answer.recommendations.map((r) => (
            <RecommendationCard
              key={r.product}
              recommendation={r}
              topScore={topScore}
              vote={votes[r.product]}
              onVote={(accepted) => onVote(answer.log_id, r.product, accepted)}
            />
          ))}
        </ol>
        <p className="muted small" style={{ margin: "12px 0 0" }}>
          The relative score compares each product with this customer's top product. It ranks
          products and is not a probability of buying.
        </p>
      </div>
    </div>
  );
}

function RecommendationCard({
  recommendation: r,
  topScore,
  vote,
  onVote,
}: {
  recommendation: Recommendation;
  topScore: number;
  vote: Vote | undefined;
  onVote: (accepted: boolean) => void;
}) {
  const voted = vote === "accepted" || vote === "rejected";
  return (
    <li className="card rec">
      <div className="rec-head">
        <span className="rank">{r.rank}</span>
        <h3>{r.name}</h3>
        <ScoreBar score={r.score} topScore={topScore} />
      </div>
      <div className="rec-body">
        <p className="overline">Why this product</p>
        {r.customer_reasons.length === 0 ? (
          <p className="muted" style={{ margin: 0 }}>
            No holdings or history feature raised this score.
          </p>
        ) : (
          <ul className="reasons">
            {r.customer_reasons.map((reason) => (
              <li key={reason.feature}>{reason.text}</li>
            ))}
          </ul>
        )}
        <details>
          <summary>Internal model factors</summary>
          {r.internal_factors.length === 0 ? (
            <p className="muted">No demographic feature raised this score.</p>
          ) : (
            <ul className="reasons internal">
              {r.internal_factors.map((reason) => (
                <li key={reason.feature}>{reason.text}</li>
              ))}
            </ul>
          )}
          <p className="muted small">
            For staff only. These describe the model's score, not causes.
          </p>
        </details>
      </div>
      <div className="rec-foot">
        <span className="label">Demo feedback</span>
        {voted && <span className="badge good">Recorded</span>}
        {vote === "failed" && <span className="bad small">Could not save</span>}
        <button
          type="button"
          aria-label={`Accept ${r.name}`}
          className={`secondary small ${vote === "accepted" ? "picked" : ""}`}
          disabled={voted || vote === "sending"}
          onClick={() => onVote(true)}
        >
          <Icon path="M3 8.5l3.2 3.2L13 5" />
          Accept
        </button>
        <button
          type="button"
          aria-label={`Reject ${r.name}`}
          className={`secondary small ${vote === "rejected" ? "picked" : ""}`}
          disabled={voted || vote === "sending"}
          onClick={() => onVote(false)}
        >
          <Icon path="M4 4l8 8M12 4l-8 8" />
          Dismiss
        </button>
      </div>
    </li>
  );
}

function Icon({ path }: { path: string }) {
  return (
    <svg
      width="14"
      height="14"
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d={path} />
    </svg>
  );
}
