export interface LibrarySummary {
  id: string;
  name: string;
  state?: string;
  active?: string | null;
  role?: string;
}

export interface StatusResponse {
  state: string;
  libraries: LibrarySummary[];
}

export interface OntologyProperty {
  id: string;
  name?: string;
  kind: string;
  required?: boolean;
  unique?: boolean;
  default?: unknown;
  minimum?: number;
  maximum?: number;
  values?: string[];
  [key: string]: unknown;
}

export interface OntologyType {
  id: string;
  name: string;
  properties?: OntologyProperty[];
  [key: string]: unknown;
}

export interface OntologyRelation {
  id: string;
  name?: string;
  source: string;
  target: string;
  cardinality?: string;
  inverse?: string | null;
  [key: string]: unknown;
}

export interface OntologySchema {
  name: string;
  types: OntologyType[];
  relations?: OntologyRelation[];
  [key: string]: unknown;
}

export interface OntologyValidationResult {
  valid: boolean;
  issues: string[];
}

export interface OntologyAffected {
  entities: string[];
  relations: string[];
  pages: string[];
}

export interface OntologySaveResult {
  revision: number;
  ontology: OntologySchema;
  affected: OntologyAffected;
}

export interface OntologyApproveResult {
  revision: number;
  ontology_version: string;
}

export interface OntologyVersionRecord {
  version: string;
  revision?: number;
  actor?: string;
  created?: string;
  schema?: OntologySchema;
}

export interface OntologyCandidate {
  id: string;
  schema: OntologySchema;
  sourceIds: string[];
  status: string;
  actor?: string;
  created?: string;
}

export interface DocumentRecord {
  id: string;
  title?: string;
  filename?: string;
  status?: string;
  version?: string;
  revision?: string;
  created?: string;
  pages?: number | string;
  chunks?: number | string;
  [key: string]: unknown;
}

export interface CandidateEvidence {
  documentId?: string;
  documentSha256?: string;
  version?: string;
  location?: string;
  quote?: string;
  page?: string | number;
  heading?: string;
  paragraph?: string | number;
  lineStart?: number;
  lineEnd?: number;
  charStart?: number;
  charEnd?: number;
  locator?: string;
  [key: string]: unknown;
}

export interface CandidateRecord {
  id: string;
  kind?: string;
  type?: string;
  name?: string;
  label?: string;
  status?: string;
  source?: string;
  target?: string;
  properties?: Record<string, unknown>;
  evidence?: CandidateEvidence[];
  confidence?: number;
  [key: string]: unknown;
}

export interface WikiEvidence {
  document_id: string;
  location?: string;
  quote?: string;
  sourceId?: string;
}

export interface PublishedSource {
  version: string;
  source_id: string;
  sha256: string;
  title: string;
  text: string;
}

export interface WikiPage {
  id: string;
  title: string;
  body: string;
  evidence: WikiEvidence[];
  [key: string]: unknown;
}

export interface PagesResponse {
  pages: WikiPage[];
  revision?: number;
}

export interface GraphDraft {
  entities: Array<Record<string, unknown>>;
  relations: Array<Record<string, unknown>>;
  claims: Array<Record<string, unknown>>;
}

export interface KbDraft {
  ontology: OntologySchema | null;
  ontology_version: string | null;
  documents: DocumentRecord[];
  pages: WikiPage[];
  graph: GraphDraft;
  candidate?: unknown;
}

export interface JobRecord {
  id: string;
  kind?: string;
  filename?: string;
  progress?: number;
  state?: string;
  attempts?: number;
  result?: { count?: number } | null;
  error?: string | null;
  created?: string;
  [key: string]: unknown;
}

export interface Release {
  id: string;
  version: string;
  digest?: string;
  created?: string;
  active?: boolean;
  status?: string;
  ontology_version?: string | null;
  revision?: number | null;
  [key: string]: unknown;
}

export interface KbDetail {
  id: string;
  name: string;
  revision: number;
  active: string | null;
  state: string;
  role?: string;
  draft: KbDraft;
  jobs: JobRecord[];
  versions: Release[];
}

export interface PublishResult {
  id?: string;
  job?: string;
  state?: string;
  error?: string | null;
  revision?: number;
  ontology_version?: string;
  [key: string]: unknown;
}

export interface RollbackResult {
  active?: string | null;
  version?: string | null;
  state?: string;
  epoch?: number;
}

export interface EvidenceItem {
  id?: string;
  documentId?: string;
  documentTitle?: string;
  version?: string;
  page?: string | number | null;
  charStart?: number | null;
  charEnd?: number | null;
  heading?: string;
  paragraph?: string | number | null;
  lineStart?: number | null;
  lineEnd?: number | null;
  location?: string;
  quote?: string;
  sourceId?: string;
}

export interface PublishedSource {
  version: string;
  source_id: string;
  sha256: string;
  title: string;
  text: string;
}

export interface ExtractCandidatesOptions {
  revision?: number;
  sourceId?: string;
  all?: boolean;
}

export interface ExtractCandidatesResult {
  revision?: number;
  jobs?: JobRecord[];
  candidates: CandidateRecord[];
  count: number;
  state?: string;
}

export interface QuerySummaryBlock {
  type: "summary";
  text: string;
  evidence_ids?: string[];
  [key: string]: unknown;
}

export interface QueryEvidenceBlock {
  type: "evidence";
  title?: string;
  evidence_ids?: string[];
  [key: string]: unknown;
}

export interface GraphPathNode {
  id: string;
  name?: string;
  type?: string;
  depth?: number;
  [key: string]: unknown;
}

export interface GraphPathEdge {
  id?: string;
  source: string;
  target: string;
  kind?: string;
  source_name?: string;
  target_name?: string;
  evidence_ids?: string[];
  [key: string]: unknown;
}

export interface QueryGraphPathBlock {
  type: "graph_path";
  scope?: string;
  note?: string;
  version?: string | null;
  nodes?: GraphPathNode[];
  edges?: GraphPathEdge[];
  evidence_ids?: string[];
  truncated?: boolean;
  [key: string]: unknown;
}

export interface QueryTableRow {
  cells: string[];
  evidence_ids?: string[];
  [key: string]: unknown;
}

export interface QueryTableBlock {
  type: "table";
  title?: string;
  columns: string[];
  rows: QueryTableRow[];
  evidence_ids?: string[];
  [key: string]: unknown;
}

export interface QueryComparisonBlock {
  type: "comparison";
  title?: string;
  columns: string[];
  rows: QueryTableRow[];
  evidence_ids?: string[];
  [key: string]: unknown;
}

export interface QueryUnknownBlock {
  type: string;
  [key: string]: unknown;
}

export type QueryBlock =
  | QuerySummaryBlock
  | QueryEvidenceBlock
  | QueryGraphPathBlock
  | QueryTableBlock
  | QueryComparisonBlock
  | QueryUnknownBlock;

export interface QueryResponse {
  version: string | null;
  answer: string;
  status?: string;
  evidence: EvidenceItem[];
  blocks?: QueryBlock[];
  notices?: string[];
  [key: string]: unknown;
}
