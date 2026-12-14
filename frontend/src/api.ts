// Typed client for the FastAPI backend. The base URL is set at build time.
export const API_URL: string = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

export interface Reason {
  feature: string;
  text: string;
  contribution: number;
}
export interface Recommendation {
  rank: number;
  product: string;
  name: string;
  score: number;
  customer_reasons: Reason[];
  internal_factors: Reason[];
}
export interface Filtered {
  product: string;
  rule: string;
}
export interface RecommendationResponse {
  log_id: number;
  customer_id: number;
  features_month: string;
  recommended_for: string;
  model_version: string;
  recommendations: Recommendation[];
  filtered: Filtered[];
}
export interface Customer {
  customer_id: number;
  features_month: string;
  age_band: string;
  tenure_months: number | null;
  holdings: { product: string; name: string }[];
}
export interface Health {
  status: string;
  model_version: string;
  features_month: string;
  database: string;
}
export interface Stats {
  requests: number;
  latency_ms_p50: number | null;
  latency_ms_p95: number | null;
  feedback_accepted: number;
  feedback_rejected: number;
}
export interface LogRow {
  id: number;
  customer_id: number;
  created_at: string;
  latency_ms: number;
  model_version: string;
  products: string[];
  filtered: Filtered[];
}
export interface Report {
  k: number;
  test_month: string;
  customers: number;
  adders: number;
  models: { model: string; map_adders: number; ci95: [number, number] }[];
  comparisons: { a: string; b: string; mean_difference: number; ci95: [number, number] }[];
  add_type_slice: { group: string; n: number; map_lightgbm: number; map_reactivation: number }[];
  ablation_split: string;
  ablation_full_map: number;
  ablation: { group: string; dropped_features: number; map_drop: number; ci95: [number, number] }[];
  notes: string[];
}

/** The API answered, but with an error status (for example 404). */
export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

/** The API could not be reached at all. */
export class ApiDownError extends Error {}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, init);
  } catch {
    throw new ApiDownError("The API cannot be reached.");
  }
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      /* keep the status text */
    }
    throw new ApiError(response.status, detail);
  }
  return (await response.json()) as T;
}

export const api = {
  health: () => request<Health>("/health"),
  recommend: (id: number) => request<RecommendationResponse>(`/recommend/${id}`),
  customer: (id: number) => request<Customer>(`/customers/${id}`),
  randomCustomer: () => request<{ customer_id: number }>("/customers/random"),
  feedback: (log_id: number, product: string, accepted: boolean) =>
    request<{ id: number }>("/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ log_id, product, accepted }),
    }),
  stats: () => request<Stats>("/stats"),
  logs: (limit = 20) => request<LogRow[]>(`/logs?limit=${limit}`),
  report: () => request<Report>("/report"),
};

export const RULE_TEXT: Record<string, string> = {
  minors_only_product_for_adult: "junior product, customer is an adult",
  adults_only_product_for_minor: "adult product, customer is under 18",
  age_restricted_product_age_unknown: "age-restricted product, age not recorded",
};

export const MODEL_LABEL: Record<string, string> = {
  popularity: "Popularity",
  reactivation: "Re-activation rule",
  cf: "Collaborative filtering",
  lightgbm: "LightGBM",
  hybrid: "Hybrid (LightGBM + CF)",
};
