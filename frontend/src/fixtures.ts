// Sample API responses shared by the component tests.
import { Customer, LogRow, RecommendationResponse, Stats } from "./api";

export const customer: Customer = {
  customer_id: 1338190,
  features_month: "2016-05",
  age_band: "25-34",
  tenure_months: 19,
  holdings: [{ product: "ind_cco_fin_ult1", name: "Current account" }],
};

export const answer: RecommendationResponse = {
  log_id: 42,
  customer_id: 1338190,
  features_month: "2016-05",
  recommended_for: "2016-06",
  model_version: "lightgbm-21771a642c4c",
  recommendations: [
    {
      rank: 1,
      product: "ind_recibo_ult1",
      name: "Direct debit",
      score: 0.481155,
      customer_reasons: [
        { feature: "ind_cco_fin_ult1", text: "currently holds current account", contribution: 0.56 },
      ],
      internal_factors: [{ feature: "income", text: "household income", contribution: 0.05 }],
    },
    {
      rank: 2,
      product: "ind_nom_pens_ult1",
      name: "Pension payroll",
      score: 0.194869,
      customer_reasons: [],
      internal_factors: [{ feature: "age", text: "age 25", contribution: 0.6 }],
    },
    {
      rank: 3,
      product: "ind_nomina_ult1",
      name: "Payroll",
      score: 0.173073,
      customer_reasons: [],
      internal_factors: [],
    },
  ],
  filtered: [{ product: "ind_ctju_fin_ult1", rule: "minors_only_product_for_adult" }],
};

export const stats: Stats = {
  requests: 128,
  latency_ms_p50: 11.2,
  latency_ms_p95: 12.9,
  feedback_accepted: 7,
  feedback_rejected: 3,
};

export const logs: LogRow[] = [
  {
    id: 42,
    customer_id: 1338190,
    created_at: "2026-12-14T00:10:00Z",
    latency_ms: 11.4,
    model_version: "lightgbm-21771a642c4c",
    products: ["Direct debit", "Pension payroll", "Payroll"],
    filtered: [{ product: "ind_ctju_fin_ult1", rule: "minors_only_product_for_adult" }],
  },
  {
    id: 41,
    customer_id: 15892,
    created_at: "2026-12-14T00:09:00Z",
    latency_ms: 10.8,
    model_version: "lightgbm-21771a642c4c",
    products: ["Pension payroll", "Payroll", "Payroll account"],
    filtered: [],
  },
];

/** A fetch stand-in that answers by URL path. A missing path answers 404. */
export function mockFetch(routes: Record<string, unknown>) {
  return vi.fn(async (input: RequestInfo | URL, _init?: RequestInit) => {
    const path = new URL(String(input)).pathname;
    if (!(path in routes)) {
      return new Response(JSON.stringify({ detail: `Customer not found: ${path}` }), {
        status: 404,
      });
    }
    return new Response(JSON.stringify(routes[path]), { status: 200 });
  });
}
