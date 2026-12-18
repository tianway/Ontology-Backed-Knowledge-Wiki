export type QueryMode = "wiki_ssot" | "vector_rag" | "compare" | "wiki" | "vector_baseline";

export type AnswerStatus =
  | "answered"
  | "answered_with_caveats"
  | "insufficient_evidence"
  | "conflict"
  | "error";

export type SyncStatusValue =
  | "idle"
  | "running"
  | "succeeded"
  | "failed"
  | "uninitialized"
  | "unknown";

export interface ValidityInfo {
  status?: string | null;
  effective_from?: string | null;
  effective_to?: string | null;
  as_of?: string | null;
  determination?: "in_force" | "not_in_force" | "unknown" | string | null;
  note?: string | null;
}

export interface EvidenceItem {
  evidence_id?: string | null;
  source_id?: string | null;
  source_title?: string | null;
  regulation_name?: string | null;
  provision_number?: string | null;
  official_url?: string | null;
  excerpt?: string | null;
  location_text?: string | null;
  location?: Record<string, unknown>;
  wiki_page?: string | null;
  chunk_id?: string | null;
  issuing_authority?: string | null;
  validity?: ValidityInfo | null;
  retrieval_channel?: string | null;
  score?: number | null;
}

export interface AnswerClaim {
  claim_id: string;
  text: string;
  kind?: string;
  section?: string | null;
  supported: boolean;
  requires_verification: boolean;
  confidence?: string | null;
  validity_status?: string | null;
  evidence: EvidenceItem[];
}

export interface ConflictPosition {
  statement: string;
  regulation_name?: string | null;
  provision_number?: string | null;
  effective_date?: string | null;
  source_url?: string | null;
}

export interface ConflictRecord {
  topic: string;
  description: string;
  positions: ConflictPosition[];
}

export interface CaseAnalysis {
  applicable_basis: AnswerClaim[];
  key_facts: AnswerClaim[];
  facts_to_verify: AnswerClaim[];
  procedure_requirements: AnswerClaim[];
  available_courses_of_action: AnswerClaim[];
  concrete_steps: AnswerClaim[];
}

export interface UncertaintyNotice {
  kind:
    | "conflict"
    | "unknown_validity"
    | "insufficient_evidence"
    | "unsupported_claim"
    | "evidence_gap"
    | "historical_query"
    | string;
  message: string;
  evidence_ids?: string[];
  claim_ids?: string[];
}

export interface IndexMetadata {
  index_version?: string | null;
  wiki_revision?: string | null;
  ontology_version?: string | null;
  built_at?: string | null;
  graph_store?: string | null;
  vector_store?: string | null;
  document_count?: number | null;
  wiki_page_count?: number | null;
}

export interface RetrievalTrace {
  channels_attempted: string[];
  channels_used: string[];
  concept_hits: number;
  graph_hits: number;
  hybrid_hits: number;
  vector_hits: number;
  wiki_pages_used?: string[];
  chunk_count?: number | null;
  latency_ms?: number | null;
}

export interface ModelInfo {
  provider?: string | null;
  model?: string | null;
  model_version?: string | null;
  prompt_version?: string | null;
}

export interface AnswerResponse {
  question: string;
  approach: "wiki_ssot" | "vector_rag" | string;
  status: AnswerStatus;
  summary: string;
  claims: AnswerClaim[];
  case_analysis?: CaseAnalysis | null;
  notices: UncertaintyNotice[];
  conflicts?: ConflictRecord[];
  uncertainty_flags?: string[];
  validity_notice?: string | null;
  citations: EvidenceItem[];
  query_date?: string | null;
  historical_query: boolean;
  legal_version_mode: "current" | "historical" | string;
  index_metadata: IndexMetadata;
  model?: ModelInfo | null;
  retrieval: RetrievalTrace;
  error?: string | null;
  baseline_comparison?: AnswerResponse | null;
}

export interface SyncRunRecord {
  run_id?: string | null;
  target_revision?: string | null;
  active_revision?: string | null;
  index_version?: string | null;
  status: SyncStatusValue;
  started_at?: string | null;
  finished_at?: string | null;
  error_summary?: string | null;
  previous_index_preserved?: boolean;
  can_retry?: boolean;
}

export interface SystemStatus {
  service_status: "ok" | "degraded" | "offline" | string;
  reachable: boolean;
  active_index: IndexMetadata;
  sync: SyncRunRecord;
  sync_history: SyncRunRecord[];
  config_warnings: string[];
  connection_error?: string | null;
}

export interface ImportJobRecord {
  job_id: string;
  source_id?: string | null;
  filename: string;
  sha256?: string | null;
  duplicate?: boolean;
  status:
    | "queued"
    | "parsing"
    | "parsed"
    | "compiling"
    | "indexed"
    | "succeeded"
    | "failed"
    | "unknown"
    | string;
  parse_status?: string | null;
  ocr_status?: string | null;
  index_status?: string | null;
  chunk_count?: number | null;
  wiki_page?: string | null;
  error?: string | null;
  error_stage?: string | null;
  warnings?: string[];
  imported_at?: string | null;
  can_retry?: boolean;
}

export interface UploadMetadata {
  title: string;
  issuing_authority: string;
  official_url: string;
  publication_date: string;
  effective_from: string;
  effective_to: string;
  validity_status: string;
  jurisdiction: string;
  auto_compile: boolean;
}

export interface QuerySubmission {
  question: string;
  mode: QueryMode;
  queryDate?: string;
  isFictionalCase?: boolean;
}
