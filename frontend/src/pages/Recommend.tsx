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

type State =
  | { kind: "idle" }
  | { kind: "loading" }
  | { kind: "not_found"; message: string }
  | { kind: "api_down" }
  | { kind: "error"; message: string }
  | { kind: "ok"; customer: Customer; answer: RecommendationResponse };

type Vote = "sending" | "accepted" | "rejected" | "failed";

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

  async function random() {
    try {
      const { customer_id } = await api.randomCustomer();
      setInput(String(customer_id));
      await load(customer_id);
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

  return (
    <section>
      <h1>Recommend</h1>
      <form className="lookup" onSubmit={submit}>
        <label htmlFor="customer-id">Customer ID</label>
        <input
          id="customer-id"
          inputMode="numeric"
          placeholder="e.g. 1338190"
          value={input}
          onChange={(e) => setInput(e.target.value)}
        />
        <button type="submit" disabled={state.kind === "loading"}>
          Get recommendations
        </button>
        <button type="button" className="secondary" onClick={random} disabled={state.kind === "loading"}>
          Random
        </button>
      </form>

      {state.kind === "idle" && (
        <p className="state">Enter a customer ID, or pick a random customer.</p>
      )}
      {state.kind === "loading" && (
        <p className="state" role="status">
          Loading…
        </p>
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
    <>
      <div className="card">
        <h2>Customer {customer.customer_id}</h2>
        <p className="muted">
          Age band {customer.age_band} ·{" "}
          {customer.tenure_months === null
            ? "tenure not recorded"
            : `customer for ${customer.tenure_months} months`}{" "}
          · features from {customer.features_month}
        </p>
        <h3>Current holdings</h3>
        {customer.holdings.length === 0 ? (
          <p className="muted">No products held.</p>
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

      <h2>Top {answer.recommendations.length} for {answer.recommended_for}</h2>
      {hidden > 0 && (
        <p className="note" role="note">
          {hidden} product{hidden === 1 ? "" : "s"} hidden: eligibility rule
        </p>
      )}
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
      <p className="muted small">
        Model {answer.model_version} · log #{answer.log_id}. The score ranks products for this
        customer. It is not a probability of buying.
      </p>
    </>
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
      </div>
      <ScoreBar score={r.score} topScore={topScore} />
      <h4>Why this product</h4>
      {r.customer_reasons.length === 0 ? (
        <p className="muted">No holdings or history feature raised this score.</p>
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
          <ul className="reasons">
            {r.internal_factors.map((reason) => (
              <li key={reason.feature}>{reason.text}</li>
            ))}
          </ul>
        )}
        <p className="muted small">Staff only. These describe the model's score, not causes.</p>
      </details>
      <div className="feedback">
        <span className="muted small">Demo feedback</span>
        <button
          type="button"
          aria-label={`Accept ${r.name}`}
          className={vote === "accepted" ? "picked" : ""}
          disabled={voted || vote === "sending"}
          onClick={() => onVote(true)}
        >
          👍
        </button>
        <button
          type="button"
          aria-label={`Reject ${r.name}`}
          className={vote === "rejected" ? "picked" : ""}
          disabled={voted || vote === "sending"}
          onClick={() => onVote(false)}
        >
          👎
        </button>
        {voted && <span className="muted small">Recorded</span>}
        {vote === "failed" && <span className="bad small">Could not save</span>}
      </div>
    </li>
  );
}
