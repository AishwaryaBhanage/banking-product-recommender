/**
 * A score relative to the customer's top recommendation (top product = 1.00).
 * Never shown as a percentage, because it is not a probability.
 */
export default function ScoreBar({ score, topScore }: { score: number; topScore: number }) {
  const share = topScore > 0 ? Math.max(0, Math.min(1, score / topScore)) : 0;
  return (
    <div className="scorebar" title="Ranking score relative to this customer's top product">
      <div className="scorebar-track" aria-hidden="true">
        <div className="scorebar-fill" style={{ width: `${share * 100}%` }} />
      </div>
      <span className="scorebar-label">relative score {share.toFixed(2)}</span>
    </div>
  );
}
