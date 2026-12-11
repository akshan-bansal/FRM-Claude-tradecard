// The shapes the WebHUD's routes answer with (approval_asgi.py, webhud_app.py, atlas/meter_bi.py).

export interface Health { ok: boolean; pending: number }

export interface WhoAmI { scope: "full" | "read" | "open" | "none"; spec_version: string; version: string; contract: string; product: string }

export interface Stats {
  session_id: string | null;
  starting_equity: number | null;
  session_equity: number | null;
  peak_equity: number | null;
  max_drawdown_pct: number | null;
  acceptance_rate: number | null;
  intents_total: number;
  intents_approved: number;
  intents_declined: number;
  intents_expired: number;
  intents_pending: number;
  avg_ttl_response: number | null;
  gate_rejections: number;
  last_gate_reason?: string;
  prompt_scope?: string;
  placeholders?: string[];
}

export interface Prompt {
  intent_id: string;
  issued_at: string;
  expires_at: string;
  broker: string;
  symbol: string;
  action: string;
  shares: number;
  entry: number;
  stop: number;
  target: number | null;
  notional_usd: number;
  risk_dollars: number;
  strategy: string;
  account: string;
  mode: string;
  thesis: string;
  intel_ref: string;
  nonce: string;
  canonical: string;
  fingerprint: string;
}

export interface PromptsList { prompts: Prompt[]; cursor: string | null; more: boolean }

export interface Reading {
  value: number | string | null;
  unit: string;
  source: string;
  scope: string;
  as_of: string | null;
  status: string;
  reason: string;
  kind: string;
  stale_after_seconds: number | null;
}

export interface Book {
  venue: string;
  asset_class: string;
  session_id: string;
  currency: string;
  mode: string;
  meters: { mode?: string; readings?: Record<string, Reading>; notes?: string[] };
}

export interface Books { schema_version: number; books: Book[]; notes: string[] }

export interface PassbookEntry {
  intent_id: string;
  resolved_at: string;
  verdict: string;
  broker: string;
  symbol: string;
  action: string;
  shares: number;
  notional_usd: number;
  strategy: string;
  thesis: string;
  intel_ref: string;
  card_id: string | null;
  fingerprint: string;
}

export interface Passbook { entries: PassbookEntry[]; limit: number; offset: number }

export interface Check { id: string; label: string; ok: boolean | null; detail: string; fix: string }

export interface AppStatus {
  checked_at: string;
  checks: Check[];
  kill: { money: boolean | null; paper: boolean | null };
  settings: Record<string, string | boolean> & { error?: string };
  journals: { name: string; age_s: number | null }[];
  cards: number | null;
  pending: number | null;
  session_id: string | null;
  tokens: { full: boolean; read: boolean };
  app_db: { backend: string; where: string; schema_version: number; persistent: boolean } | null;
}

export interface LedgerRow {
  seq: number;
  ts: string;
  stream: string;
  event: string;
  mode: string | null;
  session_id: string | null;
  intent_id: string | null;
  broker_order_id: string | number | null;
  strategy_id: string | null;
  payload: Record<string, string | number | boolean | null>;
}

export interface LedgerStream { stream: string; rows: number; files: number; chain_ok: boolean; detail: string; last_ts: string | null }

export interface Ledger { rows: LedgerRow[]; total?: number; streams: LedgerStream[]; note?: string }

export interface Prefs { theme: "system" | "dark" | "light"; density: "comfortable" | "compact"; default_book: string | null; home: string }

export interface Panel { i: string; type: string; x: number; y: number; w: number; h: number }

export interface Layout { id: string; name: string; panels: Panel[]; updated_at: string }

export type Steps = Record<"start" | "connect" | "checks" | "card" | "tour", string | null>;

export interface Kpi { key: string; label: string; value: number | string | null; unit?: string; how: string; at?: string }

export type Provenance = { journal?: string; row?: number; ts?: string; column?: string; [k: string]: unknown };

export type MeterPoint = [string, number | string | null, Provenance?];

export interface MeterChart {
  meter: string;
  label: string;
  group: string;
  unit: string;
  chart: "line" | "band" | "step" | "timeline";
  family: string;
  question: string;
  bounds: [number, number] | null;
  limit: number | null;
  limit_label: string;
  source: string;
  status: "OBSERVED" | "NO DATA" | string;
  n: number;
  kpis: Kpi[];
  points: MeterPoint[];
  shown?: number;
  reason?: string;
}

export interface Binding {
  meter: string; label: string; group: string; unit: string; chart: string; family: string;
  question: string; bounds: [number, number] | null; limit: number | null; limit_label: string; source: string;
}

export interface Conviction {
  symbols: string[];
  strategies: string[];
  matrix: (number | null)[][];
  tiers: Record<string, string>;
  metric: string;
  note: string;
  source?: string;
  available?: boolean;
  updated_at?: string;
}

export interface Device {
  read_at: string;
  host: string;
  kernel: string;
  in_container: boolean;
  uptime_s: number | null;
  cpu: { ratio: number | null; cores: number | null; load: number[] | null };
  memory: { total_bytes: number; available_bytes: number; used_bytes: number } | null;
  storage: { path: string; total_bytes: number; available_bytes: number; used_bytes: number } | null;
  temperature: { celsius: number | null; sensor: string | null; sensors: { name: string; celsius: number }[] };
  network: { name: string; kind: string; up: boolean; speed_mbps: number | null; ipv4: string }[];
}

export interface BridgePrompts { bridge_version: string; prompts: Record<string, unknown>[]; cursor: string | null; more: boolean; unrenderable: unknown[] }

// The AI analyst paper desk (GET /v1/analysts): research theses derived from the ledger's thesis stream.
export interface AnalystPillar { pillar: string; expectation: string; status: "pending" | "on_track" | "behind" | "broken"; trend: "watch" | "improving" | "stable" | "concerning"; last_update: string | null }
export interface AnalystCatalyst { date: string; event: string; expected_impact: "positive" | "negative" | "uncertain"; notes?: string; days_to: number | null }
export interface AnalystLogEntry { seq: number; logged_at: string; analyst: string; date: string; data_point: string; impact: "strengthens" | "weakens" | "neutral"; action: "no_change" | "increase" | "trim" | "exit"; conviction: "high" | "medium" | "low"; outcome: "confirmed" | "falsified" | "inconclusive" | null; sources: string[] }
export interface AnalystThesis {
  thesis_id: string; analyst: string; symbol: string; company: string; position: "long" | "short" | "watch"; statement: string;
  risks: string[]; target: string; stop_trigger: string; sources: string[]; review_by: string | null;
  filed_at: string; filed_seq: number; conviction: "high" | "medium" | "low"; filed_conviction: "high" | "medium" | "low";
  catalysts: AnalystCatalyst[]; scorecard: AnalystPillar[]; log: AnalystLogEntry[]; intent_ids: string[];
  links: { intent_id: string; verdict: string | null }[];
  status: "open" | "closed"; outcome: "confirmed" | "falsified" | "inconclusive" | null; updated_at: string; last_action: string | null; flags: string[];
}
export interface AnalystRoster { analyst: string; filed: number; open: number; closed: number; confirmed: number; falsified: number; inconclusive: number; updates: number; last_active: string | null }
export interface CalendarEntry { date: string; days_to: number | null; event: string; expected_impact: "positive" | "negative" | "uncertain"; notes: string; thesis_id: string; symbol: string; analyst: string; position: string }
export interface AnalystView {
  version: string; as_of: string; framing: string; note?: string | null;
  totals: { theses: number; open: number; closed: number; orphan_updates: number };
  analysts: AnalystRoster[]; theses: AnalystThesis[]; catalysts: CalendarEntry[]; chain: { ok: boolean; detail: string };
}
export interface AnalystCalendar { version: string; as_of: string; framing: string; note?: string | null; catalysts: CalendarEntry[]; chain: { ok: boolean; detail: string } }
