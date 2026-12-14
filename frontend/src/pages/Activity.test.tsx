import { render, screen } from "@testing-library/react";
import { logs, mockFetch, stats } from "../fixtures";
import Activity from "./Activity";

test("shows the stats as tiles and the latest log rows with the rule that hid a product", async () => {
  vi.stubGlobal("fetch", mockFetch({ "/stats": stats, "/logs": logs }));
  render(<Activity />);

  expect(await screen.findByText("128")).toBeInTheDocument();
  expect(screen.getByText("11.2 ms")).toBeInTheDocument();
  expect(screen.getByText("12.9 ms")).toBeInTheDocument();
  expect(screen.getByText("Direct debit, Pension payroll, Payroll")).toBeInTheDocument();
  expect(screen.getByText("junior product, customer is an adult")).toBeInTheDocument();
  expect(screen.getAllByRole("row")).toHaveLength(3); // header + 2 log rows
});

test("shows an error when the API is unreachable", async () => {
  vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
  render(<Activity />);
  expect(await screen.findByRole("alert")).toHaveTextContent("The API is not reachable");
});
