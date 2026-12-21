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

export interface EvidenceMetadata {
  authored_wiki?: boolean;
  wiki_context_only?: boolean;
  wiki_section?: string | null;
  wiki_context_text?: string | null;
  page_type?: string | null;
  wiki_context_page?: string | null;
  [key: string]: unknown;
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
  metadata?: EvidenceMetadata | null;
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
  source_ids?: string[] | null;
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

export type UserRole =
  | "police_office_staff"
  | "police_case_leader"
  | "police_legal_review"
  | "frontline_police"
  | "traffic_police"
  | "public_security_service_window"
  | "public_information_officer"
  | "government_data_officer"
  | "police_procurement"
  | "police_training"
  | "police_legal_supervision"
  | "public_security_licensing"
  | "police_case_handler";

export const USER_ROLE_OPTIONS: ReadonlyArray<{ value: UserRole; label: string }> = [
  { value: "police_office_staff", label: "综合内勤/办公室" },
  { value: "police_case_leader", label: "案件负责人" },
  { value: "police_legal_review", label: "法制审核" },
  { value: "frontline_police", label: "一线执法" },
  { value: "traffic_police", label: "交通警察" },
  { value: "public_security_service_window", label: "公安政务服务窗口" },
  { value: "public_information_officer", label: "政务公开/信息" },
  { value: "government_data_officer", label: "政务数据" },
  { value: "police_procurement", label: "警务采购" },
  { value: "police_training", label: "警务培训" },
  { value: "police_legal_supervision", label: "执法监督" },
  { value: "public_security_licensing", label: "公安行政许可" },
  { value: "police_case_handler", label: "案件办理" },
];

export interface WikiPageSummary {
  page_id: string;
  title: string;
  page_type: string;
  path: string;
  summary: string;
  source_id?: string | null;
}

export interface WikiPagesResponse {
  items: WikiPageSummary[];
  total: number;
  index_version?: string | null;
  wiki_revision?: string | null;
}

export interface WikiPageClaimEvidence extends EvidenceItem {
  paragraph?: number | null;
  char_start?: number | null;
  char_end?: number | null;
}

export interface WikiPageClaim {
  claim_id: string;
  text: string;
  status?: string | null;
  source_id?: string | null;
  provision_number?: string | null;
  provision_id?: string | null;
  validity?: ValidityInfo | null;
  evidence: EvidenceItem[];
}

export interface WikiPageDetail {
  page_id: string;
  title: string;
  page_type: string;
  path: string;
  frontmatter: Record<string, unknown>;
  body: string;
  wikilinks: string[];
  claims: WikiPageClaim[];
  index_version?: string | null;
  wiki_revision?: string | null;
}

export interface WikiEditCommitInfo {
  committed: boolean;
  revision?: string | null;
  paths?: string[];
  message?: string | null;
  skipped_reason?: string | null;
  conflicts?: string[];
  branch?: string | null;
}

export interface WikiEditCompileInfo {
  ok?: boolean;
  status?: string | null;
  ran_full_compile?: boolean;
  protected_generated_blocks?: string[];
}

export interface WikiEditResponse {
  ok: boolean;
  status: string;
  page_id: string;
  page_type?: string | null;
  title?: string | null;
  updated_path: string;
  page_path: string;
  changed: boolean;
  published: boolean;
  wiki_revision?: string | null;
  working_tree_revision?: string | null;
  index_version?: string | null;
  active_index_version?: string | null;
  content_sha256?: string | null;
  body_sha256?: string | null;
  compile?: WikiEditCompileInfo | null;
  commit?: WikiEditCommitInfo | null;
  sync?: SyncRunRecord | null;
  branch?: string | null;
  pull_request_required?: boolean;
  warnings: string[];
}

export interface WikiSavePageInput {
  pageId: string;
  body: string;
  commitMessage?: string;
  sync?: boolean;
  expectedSha256?: string | null;
}

export interface WikiSyncPageInput {
  pageId: string;
  commitMessage?: string;
}

export interface QuerySubmission {
  question: string;
  mode: QueryMode;
  userRole?: UserRole;
}

export interface OntologyPropertyDefinition {
  name: string;
  label: string;
  data_type: string;
  description: string;
  required: boolean;
  enum_values: string[];
}

export interface OntologyEntityTypeDefinition {
  name: string;
  label: string;
  description: string;
  properties: OntologyPropertyDefinition[];
}

export interface OntologyRelationDefinition {
  name: string;
  label: string;
  subject_type: string;
  object_type: string;
  description: string;
}

export interface OntologyValidationIssue {
  code?: string | null;
  message: string;
  path?: string | null;
}

export interface OntologyValidationResult {
  valid: boolean;
  issues: OntologyValidationIssue[];
}

export interface OntologyDocument {
  ontology_id: string;
  name: string;
  scenario: string;
  description: string;
  status: "pending" | "approved" | string;
  version: string;
  base_ontology_version: string;
  core_entity_types: string[];
  entity_types: OntologyEntityTypeDefinition[];
  relations: OntologyRelationDefinition[];
  source_ids?: string[];
  created_at?: string | null;
  updated_at?: string | null;
  approved_at?: string | null;
  approved_by?: string | null;
  generated_by?: Record<string, unknown> | null;
}

export interface ImportedSource {
  source_id: string;
  title: string;
  imported_at?: string | null;
  parse_status?: string | null;
  chunk_count?: number;
}

export interface OntologyCandidate extends OntologyDocument {
  validation: OntologyValidationResult;
  is_active: boolean;
  active_ontology_id?: string | null;
  deployment?: {
    status: string;
    compile?: { ok: boolean; [key: string]: unknown };
    sync?: Record<string, unknown>;
  };
}

export interface OntologyCoreRelation {
  name: string;
  subject_type: string;
  object_type: string;
  description?: string | null;
}

export interface OntologyCoreInfo {
  core_ontology_version: string;
  core_entity_types: string[];
  core_relations: OntologyCoreRelation[];
}

export interface OntologyActiveResponse extends OntologyCoreInfo {
  active: boolean;
  ontology: OntologyDocument | null;
  active_ontology_id?: string | null;
}

export interface OntologyCandidateListResponse {
  items: OntologyCandidate[];
  active_ontology_id?: string | null;
}

export interface OntologyCandidateUpdateInput {
  name?: string;
  scenario?: string;
  description?: string;
  core_entity_types?: string[];
  entity_types?: OntologyEntityTypeDefinition[];
  relations?: OntologyRelationDefinition[];
  source_ids?: string[];
}
