import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { answer, customer, mockFetch } from "../fixtures";
import Recommend from "./Recommend";

async function lookUp(id: string) {
  const user = userEvent.setup();
  render(<Recommend />);
  await user.type(screen.getByLabelText("Customer ID"), id);
  await user.click(screen.getByRole("button", { name: "Get recommendations" }));
  return user;
}

test("shows holdings, the top 3 with reasons, and the hidden-product note", async () => {
  vi.stubGlobal(
    "fetch",
    mockFetch({ "/customers/1338190": customer, "/recommend/1338190": answer }),
  );
  await lookUp("1338190");

  const holdings = await screen.findByRole("list", { name: "Current holdings" });
  expect(within(holdings).getByText("Current account")).toBeInTheDocument();
  for (const name of ["Direct debit", "Pension payroll", "Payroll"]) {
    expect(screen.getByRole("heading", { name })).toBeInTheDocument();
  }
  expect(screen.getByText("currently holds current account")).toBeInTheDocument();
  expect(screen.getByText("1 product hidden: eligibility rule")).toBeInTheDocument();
  expect(screen.getAllByText("Internal model factors")).toHaveLength(3);
  expect(screen.getAllByText("Demo feedback")).toHaveLength(3);
});

test("never shows a percent sign or a raw income value", async () => {
  vi.stubGlobal(
    "fetch",
    mockFetch({ "/customers/1338190": customer, "/recommend/1338190": answer }),
  );
  await lookUp("1338190");
  await screen.findByText("relative score 1.00");
  expect(document.body.textContent).not.toContain("%");
  expect(document.body.textContent).not.toMatch(/income of/);
});

test("an unknown customer shows the API's 404 message", async () => {
  vi.stubGlobal("fetch", mockFetch({}));
  await lookUp("5");
  expect(await screen.findByRole("alert")).toHaveTextContent("Customer not found");
});

test("an unreachable API shows the API-down state", async () => {
  vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
  await lookUp("1338190");
  expect(await screen.findByRole("alert")).toHaveTextContent("The API is not reachable");
});

test("thumbs up posts demo feedback for that product and log", async () => {
  const fetchMock = mockFetch({
    "/customers/1338190": customer,
    "/recommend/1338190": answer,
    "/feedback": { id: 1 },
  });
  vi.stubGlobal("fetch", fetchMock);
  const user = await lookUp("1338190");
  await user.click(await screen.findByRole("button", { name: "Accept Direct debit" }));

  expect(await screen.findByText("Recorded")).toBeInTheDocument();
  const post = fetchMock.mock.calls.find(([url]) => String(url).endsWith("/feedback"))!;
  expect(JSON.parse((post[1] as RequestInit).body as string)).toEqual({
    log_id: 42,
    product: "ind_recibo_ult1",
    accepted: true,
  });
  expect(screen.getByRole("button", { name: "Reject Direct debit" })).toBeDisabled();
});
