import type { PublishedSource,
  CandidateEvidence,
  CandidateRecord,
  DocumentRecord,
  EvidenceItem,
  ExtractCandidatesOptions,
  ExtractCandidatesResult,
  GraphDraft,
  JobRecord,
  KbDetail,
  KbDraft,
  OntologyApproveResult,
  OntologyCandidate,
  OntologySaveResult,
  OntologySchema,
  OntologyValidationResult,
  OntologyVersionRecord,
  PagesResponse,
  PublishResult,
  QueryBlock,
  QueryResponse,
  Release,
  RollbackResult,
  StatusResponse,
  WikiEvidence,
  WikiPage,
} from "./types";

type JsonObject = Record<string, unknown>;

export const TOKEN_STORAGE_KEY = "kb_workbench_token";

function isRecord(value: unknown): value is JsonObject {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function text(value: unknown, fallback = ""): string {
  if (typeof value === "string") return value;
  if (typeof value === "number" && Number.isFinite(value)) return String(value);
  return fallback;
}

function numberValue(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

function arrayValue(value: unknown): unknown[] {
  return Array.isArray(value) ? value : [];
}

interface NormalizedEvidenceLocation {
  location?: string;
  page?: string | number;
  heading?: string;
  paragraph?: string | number;
  lineStart?: number;
  lineEnd?: number;
  charStart?: number;
  charEnd?: number;
}

function pickFirst(raw: JsonObject, nested: JsonObject, keys: string[]): unknown {
  for (const key of keys) {
    const value = raw[key];
    if (value !== undefined && value !== null && value !== "") return value;
    const nestedValue = nested[key];
    if (nestedValue !== undefined && nestedValue !== null && nestedValue !== "") {
      return nestedValue;
    }
  }
  return undefined;
}

export function formatEvidenceLocation(raw: JsonObject): string | undefined {
  const rawLocation = raw.location;
  const rawLocator = raw.locator;
  const nested = isRecord(rawLocation)
    ? rawLocation
    : isRecord(rawLocator)
      ? rawLocator
      : isRecord(raw.position)
        ? raw.position
        : {};
  const range = isRecord(raw.range) ? raw.range : {};

  const pageValue = pickFirst(raw, nested, ["page", "page_number", "pageNumber"]);
  const page =
    typeof pageValue === "number" || typeof pageValue === "string" ? pageValue : undefined;
  const heading = text(pickFirst(raw, nested, ["heading", "section_title", "sectionTitle"])) || undefined;
  const paragraphValue = pickFirst(raw, nested, [
    "paragraph",
    "paragraph_number",
    "paragraphNumber",
  ]);
  const paragraph =
    typeof paragraphValue === "number" || typeof paragraphValue === "string"
      ? paragraphValue
      : undefined;
  const lineStart = numberValue(pickFirst(raw, nested, ["line_start", "lineStart"]));
  const lineEnd = numberValue(pickFirst(raw, nested, ["line_end", "lineEnd"]));
  const charStart =
    numberValue(pickFirst(raw, nested, ["char_start", "charStart", "start", "start_char"])) ??
    numberValue(range.start);
  const charEnd =
    numberValue(pickFirst(raw, nested, ["char_end", "charEnd", "end", "end_char"])) ??
    numberValue(range.end);

  const directLocation = typeof rawLocation === "string" ? rawLocation.trim() : "";
  const directLocator = typeof rawLocator === "string" ? rawLocator.trim() : "";
  if (directLocation) return directLocation;
  if (directLocator) return directLocator;

  const parts: string[] = [];
  if (page !== undefined) {
    const pageText = String(page);
    parts.push(/^\d+$/.test(pageText) ? `第 ${pageText} 页` : pageText);
  }
  if (heading) parts.push(`标题：${heading}`);
  if (paragraph !== undefined) {
    const paragraphText = String(paragraph);
    parts.push(/^\d+$/.test(paragraphText) ? `第 ${paragraphText} 段` : paragraphText);
  }
  if (lineStart !== undefined && lineEnd !== undefined) parts.push(`行 ${lineStart}-${lineEnd}`);
  else if (lineStart !== undefined) parts.push(`行 ${lineStart}`);
  else if (lineEnd !== undefined) parts.push(`行 ${lineEnd}`);
  if (charStart !== undefined && charEnd !== undefined) parts.push(`字符 ${charStart}-${charEnd}`);
  else if (charStart !== undefined) parts.push(`字符 ${charStart}`);
  else if (charEnd !== undefined) parts.push(`字符 ${charEnd}`);
  return parts.length > 0 ? parts.join(" · ") : undefined;
}

function normalizeEvidenceLocation(raw: JsonObject): NormalizedEvidenceLocation {
  const rawLocation = raw.location;
  const rawLocator = raw.locator;
  const nested = isRecord(rawLocation)
    ? rawLocation
    : isRecord(rawLocator)
      ? rawLocator
      : isRecord(raw.position)
        ? raw.position
        : {};
  const range = isRecord(raw.range) ? raw.range : {};
  const pageValue = pickFirst(raw, nested, ["page", "page_number", "pageNumber"]);
  const page =
    typeof pageValue === "number" || typeof pageValue === "string" ? pageValue : undefined;
  const heading = text(pickFirst(raw, nested, ["heading", "section_title", "sectionTitle"])) || undefined;
  const paragraphValue = pickFirst(raw, nested, [
    "paragraph",
    "paragraph_number",
    "paragraphNumber",
  ]);
  const paragraph =
    typeof paragraphValue === "number" || typeof paragraphValue === "string"
      ? paragraphValue
      : undefined;
  const lineStart = numberValue(pickFirst(raw, nested, ["line_start", "lineStart"]));
  const lineEnd = numberValue(pickFirst(raw, nested, ["line_end", "lineEnd"]));
  const charStart =
    numberValue(pickFirst(raw, nested, ["char_start", "charStart", "start", "start_char"])) ??
    numberValue(range.start);
  const charEnd =
    numberValue(pickFirst(raw, nested, ["char_end", "charEnd", "end", "end_char"])) ??
    numberValue(range.end);
  return {
    location: formatEvidenceLocation(raw),
    page,
    heading,
    paragraph,
    lineStart,
    lineEnd,
    charStart,
    charEnd,
  };
}

function normalizeJob(raw: unknown, fallbackId = "job"): JobRecord {
  const job = isRecord(raw) ? raw : {};
  const manifest = isRecord(job.manifest) ? job.manifest : {};
  const result = isRecord(job.result) ? { ...job.result, count: numberValue(job.result.count) } : null;
  return {
    ...job,
    id: text(job.id ?? job.job ?? job.job_id, fallbackId),
    state: text(job.state ?? job.status) || undefined,
    kind: text(job.kind) || undefined,
    filename: text(job.filename ?? manifest.filename) || undefined,
    result,
    progress: numberValue(job.progress),
    attempts: numberValue(job.attempts),
    error: text(job.error) || null,
  };
}

export function errorMessage(error: unknown): string {
  let message = "请求失败，请稍后重试。";
  if (error instanceof Error && error.message) message = error.message;
  else if (typeof error === "string" && error) message = error;
  if (error instanceof ApiClientError && error.status === 403 && !message.includes("无此操作权限")) {
    return `${message}（当前账户无此操作权限）`;
  }
  return message;
}

export function isAbortError(error: unknown): boolean {
  return typeof error === "object" && error !== null && (error as { name?: unknown }).name === "AbortError";
}

export class ApiClientError extends Error {
  status: number;
  code: string | null;
  stage: string | null;
  issues: string[];
  revision: number | null;
  currentRevision: number | null;
  detail: unknown;

  constructor(
    message: string,
    opts: {
      status?: number;
      code?: string | null;
      stage?: string | null;
      issues?: string[];
      revision?: number | null;
      currentRevision?: number | null;
      detail?: unknown;
    } = {},
  ) {
    super(message);
    this.name = "ApiClientError";
    this.status = opts.status ?? 0;
    this.code = opts.code ?? null;
    this.stage = opts.stage ?? null;
    this.issues = opts.issues ?? [];
    this.revision = opts.revision ?? null;
    this.currentRevision = opts.currentRevision ?? null;
    this.detail = opts.detail ?? null;
  }
}

function parseError(status: number, data: unknown, rawText: string): ApiClientError {
  const body = isRecord(data) ? data : {};
  const detail = body.detail;
  let message = "";
  let issues: string[] = [];
  let revision: number | null = null;
  let currentRevision: number | null = null;

  if (typeof detail === "string") {
    message = detail;
  } else if (Array.isArray(detail)) {
    issues = detail.map((item) =>
      isRecord(item) ? text(item.msg ?? item.message, JSON.stringify(item)) : text(item),
    );
    message = issues.join("；");
  } else if (isRecord(detail)) {
    message = text(detail.message ?? detail.error);
    if (Array.isArray(detail.issues)) {
      issues = detail.issues.map((item) => text(item)).filter(Boolean);
    }
    revision = numberValue(detail.revision) ?? null;
    currentRevision = numberValue(detail.current_revision) ?? null;
    if (!message && issues.length > 0) message = issues.join("；");
  }

  if (!message) {
    message = text(body.message ?? body.error);
  }
  if (Array.isArray(body.issues)) {
    issues = body.issues.map((item) => text(item)).filter(Boolean);
    if (!message) message = issues.join("；");
  }
  if (!message) {
    message = typeof data === "string" && data.trim() ? data : rawText.trim() || `请求失败（${status}）`;
  }
  revision = revision ?? numberValue(body.revision) ?? null;
  currentRevision = currentRevision ?? numberValue(body.current_revision) ?? null;

  return new ApiClientError(message, {
    status,
    code: text(body.error_code ?? body.code) || null,
    stage: text(body.stage) || null,
    issues,
    revision,
    currentRevision,
    detail: data,
  });
}

function normalizeAffected(raw: unknown): { entities: string[]; relations: string[]; pages: string[] } {
  const source = isRecord(raw) ? raw : {};
  const strings = (value: unknown) => arrayValue(value).map((item) => text(item)).filter(Boolean);
  return {
    entities: strings(source.entities),
    relations: strings(source.relations),
    pages: strings(source.pages),
  };
}

function normalizeDocuments(raw: unknown): DocumentRecord[] {
  const entries: Array<[string | null, unknown]> = Array.isArray(raw)
    ? raw.map((item) => [null, item])
    : isRecord(raw)
      ? Object.entries(raw)
      : [];

  return entries
    .filter(([, value]) => isRecord(value))
    .map(([key, value]) => {
      const item = value as JsonObject;
      const id = text(item.id ?? item.document_id ?? item.doc_id, key ?? "");
      return {
        ...item,
        id: id || `document-${Math.random().toString(36).slice(2, 8)}`,
        title: text(item.title ?? item.name ?? item.filename ?? item.file_name ?? id),
        filename: text(item.filename ?? item.file_name ?? item.name) || undefined,
        status: text(item.status ?? item.parse_status ?? item.state) || undefined,
        pages: numberValue(item.page_count ?? item.pages),
        chunks: numberValue(item.chunk_count ?? item.chunks),
        version: text(item.version ?? item.document_version ?? item.revision) || undefined,
      };
    });
}

function normalizeEvidenceLinks(raw: unknown): WikiEvidence[] {
  if (!Array.isArray(raw)) return [];
  return raw
    .map((item): WikiEvidence | null => {
      if (typeof item === "string") return { document_id: item };
      if (!isRecord(item)) return null;
      const documentId = text(
        item.document_id ?? item.documentId ?? item.source_id ?? item.sourceId ?? item.doc_id,
      );
      return {
        document_id: documentId,
        location: text(item.location ?? item.locator ?? item.position) || undefined,
        quote: text(item.quote ?? item.excerpt ?? item.text) || undefined,
      };
    })
    .filter((item): item is WikiEvidence => item !== null);
}

function normalizePages(raw: unknown): WikiPage[] {
  const entries: Array<[string | null, unknown]> = Array.isArray(raw)
    ? raw.map((item) => [null, item])
    : isRecord(raw)
      ? Object.entries(raw)
      : [];

  return entries
    .filter(([, value]) => isRecord(value))
    .map(([key, value]) => {
      const item = value as JsonObject;
      const id = text(item.id ?? item.page_id ?? item.pageId, key ?? "");
      return {
        ...item,
        id: id || `page-${Math.random().toString(36).slice(2, 8)}`,
        title: text(item.title ?? item.name ?? id),
        body: text(item.body ?? item.content ?? item.markdown ?? item.text),
        evidence: normalizeEvidenceLinks(item.evidence ?? item.sources ?? item.references),
      };
    });
}

function normalizeCandidateEvidence(raw: unknown): CandidateEvidence[] {
  if (typeof raw === "string") return raw ? [{ quote: raw }] : [];
  if (isRecord(raw)) raw = [raw];
  if (!Array.isArray(raw)) return [];
  return raw
    .map((item): CandidateEvidence | null => {
      if (typeof item === "string") return { quote: item };
      if (!isRecord(item)) return null;
      const documentId = text(
        item.document_id ?? item.documentId ?? item.source_id ?? item.sourceId ?? item.doc_id,
      );
      const loc = normalizeEvidenceLocation(item);
      const sha = text(item.document_sha256 ?? item.sha256) || undefined;
      return {
        ...item,
        documentId: documentId || undefined,
        documentSha256: sha,
        version: text(item.version ?? item.document_version ?? item.revision) || undefined,
        location: loc.location,
        quote:
          text(item.quote ?? item.excerpt ?? item.text ?? item.content ?? item.snippet) || undefined,
        page: loc.page,
        heading: loc.heading,
        paragraph: loc.paragraph,
        lineStart: loc.lineStart,
        lineEnd: loc.lineEnd,
        charStart: loc.charStart,
        charEnd: loc.charEnd,
        locator: loc.location,
      };
    })
    .filter((item): item is CandidateEvidence => item !== null);
}

function normalizeCandidate(item: JsonObject, index: number): CandidateRecord {
  const id = text(item.id ?? item.candidate_id ?? item.candidateId, `candidate-${index + 1}`);
  return {
    ...item,
    id,
    kind: text(item.kind ?? item.candidate_type ?? item.category) || undefined,
    type: text(item.type ?? item.entity_type ?? item.relation_type) || undefined,
    name: text(item.name ?? item.label ?? item.title) || undefined,
    label: text(item.label ?? item.name ?? item.title) || undefined,
    source: text(item.source ?? item.from) || undefined,
    target: text(item.target ?? item.to) || undefined,
    evidence: normalizeCandidateEvidence(
      item.evidence ?? item.evidences ?? item.sources ?? item.provenance,
    ),
  };
}

function normalizeCandidates(raw: unknown): CandidateRecord[] {
  let list: unknown[] = [];
  if (Array.isArray(raw)) {
    list = raw;
  } else if (isRecord(raw)) {
    if (Array.isArray(raw.candidates)) list = raw.candidates;
    else if (Array.isArray(raw.items)) list = raw.items;
    else if (isRecord(raw.candidates)) {
      list = Object.entries(raw.candidates).map(([key, value]) =>
        isRecord(value) ? { id: key, ...value } : { id: key },
      );
    } else if (Array.isArray(raw.entities) || Array.isArray(raw.relations)) {
      list = [
        ...arrayValue(raw.entities).map((item) =>
          isRecord(item) ? { kind: "entity", ...item } : { kind: "entity" },
        ),
        ...arrayValue(raw.relations).map((item) =>
          isRecord(item) ? { kind: "relation", ...item } : { kind: "relation" },
        ),
      ];
    }
  }
  return list
    .filter(isRecord)
    .map((item, index) => normalizeCandidate(item, index));
}

function normalizeReleases(raw: unknown): Release[] {
  let list: unknown[] = [];
  if (Array.isArray(raw)) list = raw;
  else if (isRecord(raw)) {
    if (Array.isArray(raw.releases)) list = raw.releases;
    else if (Array.isArray(raw.items)) list = raw.items;
    else if (Array.isArray(raw.versions)) list = raw.versions;
  }
  return list
    .filter(isRecord)
    .map((item, index) => {
      const version = text(item.version ?? item.id ?? item.release, `release-${index + 1}`);
      const active =
        typeof item.active === "boolean"
          ? item.active
          : typeof item.is_active === "boolean"
            ? item.is_active
            : item.status === "active";
      return {
        ...item,
        id: text(item.id ?? item.version ?? item.release, version),
        version,
        active,
        status: text(item.status) || (active ? "active" : "inactive"),
      };
    });
}

function normalizeGraph(raw: unknown): GraphDraft {
  const source = isRecord(raw) ? raw : {};
  return {
    entities: arrayValue(source.entities).filter(isRecord),
    relations: arrayValue(source.relations).filter(isRecord),
    claims: arrayValue(source.claims).filter(isRecord),
  };
}

function normalizeDraft(raw: unknown): KbDraft {
  const draft = isRecord(raw) ? raw : {};
  return {
    ontology: isRecord(draft.ontology) ? (draft.ontology as OntologySchema) : null,
    ontology_version: text(draft.ontology_version) || null,
    documents: normalizeDocuments(draft.documents),
    pages: normalizePages(draft.pages),
    graph: normalizeGraph(draft.graph),
    candidate: draft.candidate,
  };
}

function normalizeDetail(raw: unknown): KbDetail {
  const data = isRecord(raw) ? raw : {};
  return {
    id: text(data.id ?? data.kb),
    name: text(data.name, "未命名知识库"),
    revision: numberValue(data.revision) ?? 0,
    active: text(data.active) || null,
    state: text(data.state, "uninitialized"),
    role: text(data.role) || undefined,
    draft: normalizeDraft(data.draft ?? data.published),
    jobs: arrayValue(data.jobs)
      .filter(isRecord)
      .map((job, index) => normalizeJob(job, `job-${index + 1}`)),
    versions: normalizeReleases(data.versions),
  };
}

function normalizeEvidenceItem(raw: unknown): EvidenceItem {
  const item = isRecord(raw) ? raw : {};
  const loc = normalizeEvidenceLocation(item);
  return {
    ...item,
    id: text(item.id ?? item.evidence_id) || undefined,
    documentId: text(
      item.document_id ?? item.documentId ?? item.source_id ?? item.sourceId ?? item.doc_id,
    ) || undefined,
    sourceId: text(item.source_id ?? item.sourceId ?? item.document_id ?? item.documentId) || undefined,
    documentTitle: text(
      item.document_title ?? item.documentTitle ?? item.title ?? item.source_title ?? item.name,
    ) || undefined,
    version: text(item.version ?? item.document_version ?? item.revision) || undefined,
    page: loc.page,
    charStart: loc.charStart,
    charEnd: loc.charEnd,
    heading: loc.heading,
    paragraph: loc.paragraph,
    lineStart: loc.lineStart,
    lineEnd: loc.lineEnd,
    location: loc.location,
    quote: text(item.quote ?? item.excerpt ?? item.text ?? item.snippet ?? item.content) || undefined,
  };
}

function normalizeExtractResult(raw: unknown): ExtractCandidatesResult {
  const data = isRecord(raw) ? raw : {};
  const candidates = normalizeCandidates(data.candidates ?? []);
  return {
    revision: numberValue(data.revision),
    candidates,
    count: numberValue(data.count) ?? candidates.length,
  };
}

function normalizeQueryBlocks(raw: unknown): QueryBlock[] {
  return arrayValue(raw)
    .filter(isRecord)
    .map((block) => {
      const type = text(block.type);
      if (!type) return null;
      const item: Record<string, unknown> = { ...block, type };
      if (Array.isArray(block.evidence_ids)) {
        item.evidence_ids = block.evidence_ids.filter(
          (value): value is string => typeof value === "string",
        );
      }
      if (type === "graph_path") {
        item.nodes = arrayValue(block.nodes).filter(isRecord);
        item.edges = arrayValue(block.edges)
          .filter(isRecord)
          .map((edge) => ({
            ...edge,
            evidence_ids: Array.isArray(edge.evidence_ids)
              ? edge.evidence_ids.filter((value): value is string => typeof value === "string")
              : [],
          }));
      }
      if (type === "table" || type === "comparison") {
        item.columns = arrayValue(block.columns).filter(
          (value): value is string => typeof value === "string",
        );
        item.rows = arrayValue(block.rows)
          .filter(isRecord)
          .map((row) => ({
            ...row,
            cells: arrayValue(row.cells).map((cell) =>
              typeof cell === "string" ? cell : String(cell ?? ""),
            ),
            evidence_ids: Array.isArray(row.evidence_ids)
              ? row.evidence_ids.filter((value): value is string => typeof value === "string")
              : [],
          }));
      }
      return item as QueryBlock;
    })
    .filter((block): block is QueryBlock => block !== null);
}

function normalizeQueryResponse(raw: unknown): QueryResponse {
  const data = isRecord(raw) ? raw : {};
  const evidenceRaw = data.evidence ?? data.evidences ?? data.citations;
  let evidenceList: unknown[] = [];
  if (Array.isArray(evidenceRaw)) evidenceList = evidenceRaw;
  else if (isRecord(evidenceRaw)) evidenceList = Object.values(evidenceRaw);
  const versionRaw = data.version ?? data.release ?? data.release_id;
  return {
    ...data,
    version: typeof versionRaw === "string" && versionRaw ? versionRaw : null,
    answer: text(data.answer ?? data.message),
    status: text(data.status) || undefined,
    evidence: evidenceList.map(normalizeEvidenceItem),
    blocks: normalizeQueryBlocks(data.blocks),
    notices: arrayValue(data.notices)
      .map((item) =>
        isRecord(item) ? text(item.message ?? item.text ?? item.code) : text(item),
      )
      .filter(Boolean),
  };
}

function normalizeOntologyVersions(raw: unknown): OntologyVersionRecord[] {
  const list = Array.isArray(raw)
    ? raw
    : isRecord(raw) && Array.isArray(raw.versions)
      ? raw.versions
      : isRecord(raw) && Array.isArray(raw.items)
        ? raw.items
        : [];
  return list
    .filter(isRecord)
    .map((item, index) => ({
      ...item,
      version: text(item.version ?? item.id, `version-${index + 1}`),
      revision: numberValue(item.revision),
      actor: text(item.actor) || undefined,
      created: text(item.created) || undefined,
      schema: isRecord(item.schema) ? (item.schema as OntologySchema) : undefined,
    }));
}

function normalizeOntologyCandidate(raw: unknown): OntologyCandidate {
  const data = isRecord(raw) ? raw : {};
  return {
    id: text(data.id),
    schema: isRecord(data.schema) ? (data.schema as OntologySchema) : { name: "", types: [], relations: [] },
    sourceIds: Array.isArray(data.source_ids) ? data.source_ids.filter((id): id is string => typeof id === "string") : [],
    status: text(data.status) || "pending",
    actor: text(data.actor) || undefined,
    created: text(data.created) || undefined,
  };
}

function normalizePagesResponse(raw: unknown, fallbackRevision?: number): PagesResponse {
  if (Array.isArray(raw)) {
    return { pages: normalizePages(raw), revision: fallbackRevision };
  }
  if (isRecord(raw)) {
    const revision = numberValue(raw.revision) ?? fallbackRevision;
    const pagesRaw =
      raw.pages !== undefined ? raw.pages : raw.items !== undefined ? raw.items : raw;
    return { pages: normalizePages(pagesRaw), revision };
  }
  return { pages: [], revision: fallbackRevision };
}

function readStoredToken(): string {
  try {
    if (typeof localStorage !== "undefined") {
      return localStorage.getItem(TOKEN_STORAGE_KEY) ?? "";
    }
  } catch {
    // 本地存储不可用时退回到内存令牌
  }
  return "";
}

function envToken(): string {
  const value = import.meta.env.VITE_WIKI_TOKEN;
  return typeof value === "string" ? value : "";
}

export interface KnowledgeApi {
  getToken(): string;
  setToken(token: string): void;
  login(account: string, password: string): Promise<string>;
  getStatus(signal?: AbortSignal): Promise<StatusResponse>;
  getQuerySuggestions(kb: string, signal?: AbortSignal): Promise<string[]>;
  createKb(name: string): Promise<{ id: string }>;
  getKb(kb: string, signal?: AbortSignal): Promise<KbDetail>;
  validateOntology(kb: string, schema: OntologySchema): Promise<OntologyValidationResult>;
  saveOntology(kb: string, revision: number, ontology: OntologySchema): Promise<OntologySaveResult>;
  approveOntology(kb: string, revision: number): Promise<OntologyApproveResult>;
  listOntologyVersions(kb: string, signal?: AbortSignal): Promise<OntologyVersionRecord[]>;
  generateOntologyCandidate(kb: string, revision: number, sourceIds: string[]): Promise<OntologyCandidate>;
  listOntologyCandidates(kb: string, signal?: AbortSignal): Promise<OntologyCandidate[]>;
  applyOntologyCandidate(kb: string, candidateId: string, revision: number): Promise<OntologySaveResult>;
  rejectOntologyCandidate(kb: string, candidateId: string): Promise<unknown>;
  uploadDocument(kb: string, file: File, title?: string): Promise<unknown>;
  deleteDocument(kb: string, sourceId: string, revision?: number): Promise<{ revision: number; source_id: string }>;
  deleteKb(kb: string, revision?: number): Promise<{ id: string }>;
  listCandidates(kb: string, signal?: AbortSignal): Promise<CandidateRecord[]>;
  extractCandidates(kb: string, options?: ExtractCandidatesOptions): Promise<ExtractCandidatesResult>;
  confirmCandidate(kb: string, candidateId: string, revision?: number): Promise<unknown>;
  rejectCandidate(kb: string, candidateId: string, revision: number, reason?: string): Promise<unknown>;
  getPages(kb: string, signal?: AbortSignal): Promise<PagesResponse>;
  savePages(kb: string, revision: number, pages: WikiPage[]): Promise<PagesResponse>;
  publish(kb: string, revision: number, idempotencyKey: string): Promise<PublishResult>;
  getJob(kb: string, jobId: string, signal?: AbortSignal): Promise<JobRecord>;
  listReleases(kb: string, signal?: AbortSignal): Promise<Release[]>;
  rollback(kb: string, version: string): Promise<RollbackResult>;
  retryJob(kb: string, jobId: string): Promise<unknown>;
  cancelJob(kb: string, jobId: string): Promise<unknown>;
  query(kb: string, question: string, limit?: number): Promise<QueryResponse>;
  getPublishedSource(kb: string, version: string, sourceId: string, signal?: AbortSignal): Promise<PublishedSource>;
}

export class WikiApiClient implements KnowledgeApi {
  private baseUrl: string;
  private apiPrefix: string;
  private token: string;
  private fetchImpl: typeof fetch;

  constructor(options: { baseUrl?: string; apiPrefix?: string; token?: string; fetchImpl?: typeof fetch } = {}) {
    this.baseUrl = (options.baseUrl ?? import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/+$/, "");
    this.apiPrefix = (options.apiPrefix ?? import.meta.env.VITE_API_PREFIX ?? "/api").replace(/\/+$/, "");
    this.token = options.token ?? (readStoredToken() || envToken());
    this.fetchImpl = options.fetchImpl ?? ((input, init) => fetch(input, init));
  }

  getToken(): string {
    return this.token;
  }

  setToken(token: string): void {
    this.token = token.trim();
    try {
      if (typeof localStorage !== "undefined") {
        if (this.token) localStorage.setItem(TOKEN_STORAGE_KEY, this.token);
        else localStorage.removeItem(TOKEN_STORAGE_KEY);
      }
    } catch {
      // 本地存储不可用时仅保留内存令牌
    }
  }

  async login(account: string, password: string): Promise<string> {
    const result = await this.post<{ token: string }>("/auth/login", { account, password });
    return result.token;
  }

  private async request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const headers: Record<string, string> = {};
    if (init.headers) {
      for (const [key, value] of Object.entries(init.headers as Record<string, string>)) {
        if (typeof value === "string") headers[key] = value;
      }
    }
    if (this.token) headers.Authorization = `Bearer ${this.token}`;
    const isForm = typeof FormData !== "undefined" && init.body instanceof FormData;
    if (init.body !== undefined && !isForm && !headers["Content-Type"]) {
      headers["Content-Type"] = "application/json";
    }
    const response = await this.fetchImpl(`${this.baseUrl}${this.apiPrefix}${path}`, {
      ...init,
      headers,
    });
    let rawText = "";
    let data: unknown = null;
    if (typeof response.text === "function") {
      rawText = await response.text();
      if (rawText) {
        try {
          data = JSON.parse(rawText);
        } catch {
          data = rawText;
        }
      }
    } else if (typeof response.json === "function") {
      try {
        data = await response.json();
      } catch {
        data = null;
      }
    }
    if (!response.ok) {
      throw parseError(response.status, data, rawText);
    }
    return data as T;
  }

  private post<T>(path: string, body?: unknown): Promise<T> {
    return this.request<T>(path, {
      method: "POST",
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  }

  private put<T>(path: string, body: unknown): Promise<T> {
    return this.request<T>(path, { method: "PUT", body: JSON.stringify(body) });
  }

  async getStatus(signal?: AbortSignal): Promise<StatusResponse> {
    const raw = await this.request<unknown>("/status", { signal });
    const data = isRecord(raw) ? raw : {};
    return {
      state: text(data.state, "uninitialized"),
      libraries: arrayValue(data.libraries)
        .filter(isRecord)
        .map((item) => ({
          id: text(item.id ?? item.kb),
          name: text(item.name, "未命名知识库"),
          state: text(item.state) || undefined,
          active: text(item.active) || null,
          role: text(item.role) || undefined,
        })),
    };
  }

  async getQuerySuggestions(kb: string, signal?: AbortSignal): Promise<string[]> {
    const raw = await this.request<unknown>(
      `/kb/${encodeURIComponent(kb)}/query/suggestions`,
      { signal },
    );
    if (!isRecord(raw) || !Array.isArray(raw.questions)) return [];
    return raw.questions.filter((question): question is string => typeof question === "string");
  }

  createKb(name: string): Promise<{ id: string }> {
    return this.post<{ id: string }>("/kb", { name });
  }

  async getKb(kb: string, signal?: AbortSignal): Promise<KbDetail> {
    const raw = await this.request<unknown>(`/kb/${encodeURIComponent(kb)}`, { signal });
    return normalizeDetail(raw);
  }

  async validateOntology(kb: string, schema: OntologySchema): Promise<OntologyValidationResult> {
    try {
      const raw = await this.post<unknown>(`/kb/${encodeURIComponent(kb)}/ontology/validate`, schema);
      const data = isRecord(raw) ? raw : {};
      const issues = arrayValue(data.issues).map((item) => text(item)).filter(Boolean);
      return { valid: data.valid !== false && issues.length === 0, issues };
    } catch (error) {
      if (error instanceof ApiClientError && error.status === 422) {
        const issues = error.issues.length > 0 ? error.issues : [error.message];
        return { valid: false, issues };
      }
      throw error;
    }
  }

  async saveOntology(
    kb: string,
    revision: number,
    ontology: OntologySchema,
  ): Promise<OntologySaveResult> {
    const raw = await this.put<unknown>(`/kb/${encodeURIComponent(kb)}/ontology`, {
      revision,
      ontology,
    });
    const data = isRecord(raw) ? raw : {};
    return {
      revision: numberValue(data.revision) ?? revision + 1,
      ontology: isRecord(data.ontology) ? (data.ontology as OntologySchema) : ontology,
      affected: normalizeAffected(data.affected),
    };
  }

  async approveOntology(kb: string, revision: number): Promise<OntologyApproveResult> {
    const raw = await this.post<unknown>(`/kb/${encodeURIComponent(kb)}/ontology/approve`, {
      revision,
    });
    const data = isRecord(raw) ? raw : {};
    return {
      revision: numberValue(data.revision) ?? revision + 1,
      ontology_version: text(data.ontology_version),
    };
  }

  async listOntologyVersions(kb: string, signal?: AbortSignal): Promise<OntologyVersionRecord[]> {
    const raw = await this.request<unknown>(`/kb/${encodeURIComponent(kb)}/ontology/versions`, { signal });
    return normalizeOntologyVersions(raw);
  }

  async generateOntologyCandidate(kb: string, revision: number, sourceIds: string[]): Promise<OntologyCandidate> {
    const data = await this.post<unknown>(`/kb/${encodeURIComponent(kb)}/ontology/candidates/generate`, {
      revision,
      source_ids: sourceIds,
    });
    return normalizeOntologyCandidate(data);
  }

  async listOntologyCandidates(kb: string, signal?: AbortSignal): Promise<OntologyCandidate[]> {
    const raw = await this.request<unknown>(`/kb/${encodeURIComponent(kb)}/ontology/candidates`, { signal });
    const list = Array.isArray(raw) ? raw : isRecord(raw) && Array.isArray(raw.items) ? raw.items : [];
    return list.filter(isRecord).map(normalizeOntologyCandidate);
  }

  async applyOntologyCandidate(kb: string, candidateId: string, revision: number): Promise<OntologySaveResult> {
    const raw = await this.post<unknown>(
      `/kb/${encodeURIComponent(kb)}/ontology/candidates/${encodeURIComponent(candidateId)}/apply`, { revision },
    );
    const data = isRecord(raw) ? raw : {};
    return {
      revision: numberValue(data.revision) ?? revision + 1,
      ontology: isRecord(data.ontology) ? (data.ontology as OntologySchema) : { name: "", types: [], relations: [] },
      affected: normalizeAffected(data.affected),
    };
  }

  rejectOntologyCandidate(kb: string, candidateId: string): Promise<unknown> {
    return this.post(`/kb/${encodeURIComponent(kb)}/ontology/candidates/${encodeURIComponent(candidateId)}/reject`, {});
  }

  uploadDocument(kb: string, file: File, title?: string): Promise<unknown> {
    const form = new FormData();
    form.append("file", file);
    if (title && title.trim()) form.append("title", title.trim());
    return this.request<unknown>(`/kb/${encodeURIComponent(kb)}/documents`, {
      method: "POST",
      body: form,
    });
  }

  deleteDocument(kb: string, sourceId: string, revision?: number): Promise<{ revision: number; source_id: string }> {
    const query = typeof revision === "number" ? "?revision=" + revision : "";
    return this.request("/kb/" + encodeURIComponent(kb) + "/documents/" + encodeURIComponent(sourceId) + query, {
      method: "DELETE",
    });
  }

  deleteKb(kb: string, revision?: number): Promise<{ id: string }> {
    const query = typeof revision === "number" ? "?revision=" + revision : "";
    return this.request("/kb/" + encodeURIComponent(kb) + query, { method: "DELETE" });
  }

  async listCandidates(kb: string, signal?: AbortSignal): Promise<CandidateRecord[]> {
    const raw = await this.request<unknown>(`/kb/${encodeURIComponent(kb)}/candidates`, { signal });
    return normalizeCandidates(raw);
  }

  async extractCandidates(
    kb: string,
    options: ExtractCandidatesOptions = {},
  ): Promise<ExtractCandidatesResult> {
    const body: Record<string, unknown> = {};
    if (typeof options.revision === "number") body.revision = options.revision;
    if (options.sourceId) body.source_id = options.sourceId;
    else if (options.all) body.all = true;
    const raw = await this.post<unknown>(
      `/kb/${encodeURIComponent(kb)}/candidates/extract`,
      body,
    );
    return isRecord(raw) && Array.isArray(raw.jobs)
      ? { jobs: arrayValue(raw.jobs).map((job, index) => normalizeJob(job, "job-" + (index + 1))), candidates: [], count: numberValue(raw.count) ?? 0, state: text(raw.state) || undefined }
      : normalizeExtractResult(raw);
  }

  confirmCandidate(kb: string, candidateId: string, revision?: number): Promise<unknown> {
    const body = typeof revision === "number" ? { revision } : {};
    return this.post<unknown>(
      `/kb/${encodeURIComponent(kb)}/candidates/${encodeURIComponent(candidateId)}/confirm`,
      body,
    );
  }

  rejectCandidate(kb: string, candidateId: string, revision: number, reason?: string): Promise<unknown> {
    const trimmed = reason?.trim();
    return this.post<unknown>(
      `/kb/${encodeURIComponent(kb)}/candidates/${encodeURIComponent(candidateId)}/reject`,
      { revision, ...(trimmed ? { reason: trimmed } : {}) },
    );
  }

  async getPages(kb: string, signal?: AbortSignal): Promise<PagesResponse> {
    const raw = await this.request<unknown>(`/kb/${encodeURIComponent(kb)}/pages`, { signal });
    return normalizePagesResponse(raw);
  }

  async savePages(kb: string, revision: number, pages: WikiPage[]): Promise<PagesResponse> {
    const record: Record<string, WikiPage> = {};
    for (const page of pages) record[page.id] = page;
    const raw = await this.put<unknown>(`/kb/${encodeURIComponent(kb)}/pages`, {
      revision,
      pages: record,
    });
    if (isRecord(raw) && (raw.pages !== undefined || raw.items !== undefined)) {
      return normalizePagesResponse(raw, revision + 1);
    }
    const nextRevision = isRecord(raw) ? numberValue(raw.revision) ?? revision + 1 : revision + 1;
    return { pages, revision: nextRevision };
  }

  async publish(kb: string, revision: number, idempotencyKey: string): Promise<PublishResult> {
    const raw = await this.post<unknown>(`/kb/${encodeURIComponent(kb)}/publish`, {
      revision,
      idempotency_key: idempotencyKey,
    });
    return (isRecord(raw) ? raw : {}) as PublishResult;
  }

  async getJob(kb: string, jobId: string, signal?: AbortSignal): Promise<JobRecord> {
    const raw = await this.request<unknown>(
      `/kb/${encodeURIComponent(kb)}/jobs/${encodeURIComponent(jobId)}`,
      { signal },
    );
    return normalizeJob(raw, jobId);
  }

  async listReleases(kb: string, signal?: AbortSignal): Promise<Release[]> {
    const raw = await this.request<unknown>(`/kb/${encodeURIComponent(kb)}/releases`, { signal });
    return normalizeReleases(raw);
  }

  async rollback(kb: string, version: string): Promise<RollbackResult> {
    const raw = await this.post<unknown>(`/kb/${encodeURIComponent(kb)}/rollback`, { version });
    const data = isRecord(raw) ? raw : {};
    return {
      active: text(data.active ?? data.version) || null,
      version: text(data.version ?? data.active) || null,
      state: text(data.state) || undefined,
      epoch: numberValue(data.epoch),
    };
  }

  cancelJob(kb: string, jobId: string): Promise<unknown> {
    return this.post("/kb/" + encodeURIComponent(kb) + "/jobs/" + encodeURIComponent(jobId) + "/cancel", {});
  }

  retryJob(kb: string, jobId: string): Promise<unknown> {
    return this.post<unknown>(
      `/kb/${encodeURIComponent(kb)}/jobs/${encodeURIComponent(jobId)}/retry`,
      {},
    );
  }

  getPublishedSource(kb: string, version: string, sourceId: string, signal?: AbortSignal): Promise<PublishedSource> {
    return this.request<PublishedSource>("/kb/" + encodeURIComponent(kb) + "/releases/" + encodeURIComponent(version) + "/documents/" + encodeURIComponent(sourceId), { signal });
  }

  async query(kb: string, question: string, limit = 5): Promise<QueryResponse> {
    const raw = await this.post<unknown>(`/kb/${encodeURIComponent(kb)}/query`, {
      question,
      limit,
    });
    return normalizeQueryResponse(raw);
  }
}

export const defaultApiClient = new WikiApiClient();
