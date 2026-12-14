import { render, screen } from "@testing-library/react";
import ScoreBar from "./ScoreBar";

test("shows a relative score and never a percent sign", () => {
  const { container } = render(<ScoreBar score={0.194869} topScore={0.481155} />);
  expect(screen.getByText("relative score 0.41")).toBeInTheDocument(); // 0.195 / 0.481
  expect(container.textContent).not.toContain("%");
});

test("the bar is scaled to the top score and capped at full width", () => {
  const { container, rerender } = render(<ScoreBar score={0.25} topScore={0.5} />);
  const fill = () => container.querySelector<HTMLElement>(".scorebar-fill")!;
  expect(fill().style.width).toBe("50%");
  rerender(<ScoreBar score={0.9} topScore={0.5} />);
  expect(fill().style.width).toBe("100%");
  rerender(<ScoreBar score={0.3} topScore={0} />);
  expect(fill().style.width).toBe("0%");
});
