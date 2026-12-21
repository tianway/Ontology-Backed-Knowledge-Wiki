import type {
  AnswerClaim,
  AnswerResponse,
  AnswerStatus,
  CaseAnalysis,
  ConflictPosition,
  ConflictRecord,
  EvidenceItem,
  EvidenceMetadata,
  ImportJobRecord,
  ImportedSource,
  IndexMetadata,
  OntologyActiveResponse,
  OntologyCandidate,
  OntologyCandidateListResponse,
  OntologyCandidateUpdateInput,
  OntologyCoreInfo,
  OntologyDocument,
  OntologyEntityTypeDefinition,
  OntologyPropertyDefinition,
  OntologyRelationDefinition,
  OntologyValidationResult,
  QuerySubmission,
  RetrievalTrace,
  SyncRunRecord,
  SyncStatusValue,
  SystemStatus,
  UncertaintyNotice,
  UploadMetadata,
  ValidityInfo,
  WikiPageClaim,
  WikiPageDetail,
  WikiPagesResponse,
  WikiPageSummary,
  WikiEditCommitInfo,
  WikiEditCompileInfo,
  WikiEditResponse,
  WikiSavePageInput,
  WikiSyncPageInput,
} from "./types";
import { isInactiveValidityStatus, isUnknownValidityStatus } from "./validity";

type JsonObject = Record<string, unknown>;

export class ApiClientError extends Error {
  status: number;
  stage?: string | null;
  code?: string | null;
  file?: string | null;
  field?: string | null;
  details?: JsonObject | null;

  constructor(
    message: string,
    opts: {
      status?: number;
      stage?: string | null;
      code?: string | null;
      file?: string | null;
      field?: string | null;
      details?: JsonObject | null;
    } = {},
  ) {
    super(message);
    this.name = "ApiClientError";
    this.status = opts.status ?? 0;
    this.stage = opts.stage ?? null;
    this.code = opts.code ?? null;
    this.file = opts.file ?? null;
    this.field = opts.field ?? null;
    this.details = opts.details ?? null;
  }
}

export const ACCEPTED_UPLOAD_EXTENSIONS = [".pdf", ".docx", ".md", ".markdown", ".txt"] as const;

const ISO_DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

export function isSupportedUploadFile(filename: string): boolean {
  const lower = filename.trim().toLowerCase();
  return ACCEPTED_UPLOAD_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

export function validateEffectiveDateRange(
  effectiveFrom?: string | null,
  effectiveTo?: string | null,
): string | null {
  const from = effectiveFrom?.trim() || "";
  const to = effectiveTo?.trim() || "";
  if (!from || !to) return null;
  if (ISO_DATE_RE.test(from) && ISO_DATE_RE.test(to)) {
    if (to <= from) {
      return `效力终止日期（${to}）为不含当日，必须晚于效力起始日期（${from}）。`;
    }
    return null;
  }
  const fromMs = Date.parse(from);
  const toMs = Date.parse(to);
  if (!Number.isNaN(fromMs) && !Number.isNaN(toMs) && toMs <= fromMs) {
    return `效力终止日期（${to}）为不含当日，必须晚于效力起始日期（${from}）。`;
  }
  return null;
}

function asObject(val: unknown): JsonObject {
  return val && typeof val === "object" && !Array.isArray(val) ? (val as JsonObject) : {};
}

function asString(val: unknown): string | null {
  if (typeof val === "string") {
    const trimmed = val.trim();
    return trimmed.length > 0 ? trimmed : null;
  }
  if (typeof val === "number" || typeof val === "boolean") {
    return String(val);
  }
  return null;
}

function asNumber(val: unknown): number | null {
  if (typeof val === "number" && Number.isFinite(val)) return val;
  if (typeof val === "string" && val.trim() !== "") {
    const n = Number(val);
    if (Number.isFinite(n)) return n;
  }
  return null;
}

function asArray(val: unknown): unknown[] {
  return Array.isArray(val) ? val : [];
}

function formatLocationDict(loc: unknown): string | null {
  if (typeof loc === "string") return loc.trim() || null;
  const obj = asObject(loc);
  const parts: string[] = [];
  const preferredKeys = ["provision_number", "page", "page_number", "heading", "section", "paragraph", "line"];
  for (const key of preferredKeys) {
    const value = obj[key];
    if (value !== undefined && value !== null && String(value).trim() !== "") {
      parts.push(key === "provision_number" ? String(value) : `${key} ${value}`);
    }
  }
  if (parts.length === 0) {
    for (const [k, v] of Object.entries(obj)) {
      if (v !== undefined && v !== null && String(v).trim() !== "") {
        parts.push(`${k}: ${v}`);
      }
    }
  }
  return parts.length > 0 ? parts.join(", ") : null;
}

function normalizeValidity(raw: unknown): ValidityInfo | null {
  if (!raw) return null;
  if (typeof raw === "string") {
    return { status: raw };
  }
  const obj = asObject(raw);
  if (Object.keys(obj).length === 0) return null;
  return {
    status: asString(obj.status ?? obj.validity_status),
    effective_from: asString(obj.effective_from ?? obj.effective_date),
    effective_to: asString(obj.effective_to ?? obj.expiry_date),
    as_of: asString(obj.as_of),
    determination: asString(obj.determination),
    note: asString(obj.note),
  };
}

const CASE_SECTION_KEYS: Array<keyof CaseAnalysis> = [
  "applicable_basis",
  "key_facts",
  "facts_to_verify",
  "procedure_requirements",
  "available_courses_of_action",
  "concrete_steps",
];

const KIND_BY_SECTION: Record<string, string> = {
  applicable_basis: "basis",
  key_facts: "key_fact",
  facts_to_verify: "fact_to_verify",
  procedure_requirements: "requirement",
  available_courses_of_action: "recommendation",
  concrete_steps: "step",
  general: "finding",
};

const KNOWN_NOTICE_KINDS = new Set([
  "conflict",
  "unknown_validity",
  "insufficient_evidence",
  "unsupported_claim",
  "evidence_gap",
  "historical_query",
]);

const DEFAULT_NOTICE_MESSAGES: Record<string, string> = {
  conflict: "检测到相互冲突的法律依据或条款。",
  unknown_validity: "一个或多个来源的法律效力状态或生效日期无法确认。",
  insufficient_evidence: "当前活动索引中检索到的证据不足。",
  unsupported_claim: "一项或多项结论缺少可追溯的原文证据支持。",
  evidence_gap: "检索到的材料中仍存在证据缺口。",
  historical_query: "本次回答按历史时点的法律版本作答。",
};

function normalizeApproach(raw: unknown, fallback: "wiki_ssot" | "vector_rag" = "wiki_ssot"): string {
  const value = asString(raw);
  if (!value) return fallback;
  const lower = value.toLowerCase();
  if (
    lower === "vector_baseline" ||
    lower === "vector_rag" ||
    lower === "vector" ||
    lower === "rag_baseline"
  ) {
    return "vector_rag";
  }
  if (lower === "wiki" || lower === "wiki_ssot" || lower === "compare") {
    return "wiki_ssot";
  }
  return value;
}

export function normalizeEvidence(raw: unknown): EvidenceItem {
  const obj = asObject(raw);
  const locObj = asObject(obj.location);
  const locationText =
    asString(obj.location_text) ??
    (typeof obj.location === "string" ? asString(obj.location) : formatLocationDict(locObj));

  const baseValidity = normalizeValidity(obj.validity);
  const flatStatus = asString(obj.validity_status);
  const flatEffectiveFrom = asString(obj.effective_date ?? obj.effective_from);
  const flatEffectiveTo = asString(obj.effective_to ?? obj.expiry_date);
  const flatDetermination = asString(obj.validity_determination);
  const flatNote = asString(obj.validity_note);
  const validity: ValidityInfo | null =
    baseValidity || flatStatus || flatEffectiveFrom || flatEffectiveTo || flatDetermination || flatNote
      ? {
          status: baseValidity?.status ?? flatStatus,
          effective_from: baseValidity?.effective_from ?? flatEffectiveFrom,
          effective_to: baseValidity?.effective_to ?? flatEffectiveTo,
          as_of: baseValidity?.as_of ?? null,
          determination: baseValidity?.determination ?? flatDetermination,
          note: baseValidity?.note ?? flatNote,
        }
      : null;

  const metaObj = asObject(obj.metadata);
  const metadata: EvidenceMetadata = { ...metaObj };
  if (metadata.authored_wiki === undefined && obj.authored_wiki !== undefined) {
    metadata.authored_wiki = Boolean(obj.authored_wiki);
  }
  if (metadata.wiki_section === undefined) {
    const section = asString(obj.wiki_section);
    if (section) metadata.wiki_section = section;
  }
  if (metadata.wiki_context_text === undefined) {
    const contextText = asString(obj.wiki_context_text);
    if (contextText) metadata.wiki_context_text = contextText;
  }
  const hasMetadata = Object.keys(metadata).length > 0;

  return {
    evidence_id: asString(obj.evidence_id ?? obj.id),
    source_id: asString(obj.source_id),
    source_title: asString(obj.source_title ?? obj.title),
    regulation_name: asString(obj.regulation_name ?? obj.source_title ?? obj.title),
    provision_number: asString(obj.provision_number ?? obj.provision),
    official_url: asString(obj.official_url ?? obj.source_url ?? obj.url),
    excerpt: asString(obj.excerpt ?? obj.quote ?? obj.snippet),
    location_text: locationText,
    location: locObj,
    wiki_page: asString(obj.wiki_page ?? obj.page_path),
    chunk_id: asString(obj.chunk_id),
    issuing_authority: asString(obj.issuing_authority ?? metaObj.issuing_authority),
    validity,
    retrieval_channel: asString(obj.retrieval_channel),
    score: asNumber(obj.score),
    metadata: hasMetadata ? metadata : null,
  };
}

function isMeaningfulEvidence(item: EvidenceItem): boolean {
  return Boolean(
    item.evidence_id ||
      item.source_id ||
      item.source_title ||
      item.regulation_name ||
      item.provision_number ||
      item.official_url ||
      item.excerpt ||
      item.location_text ||
      item.wiki_page ||
      item.chunk_id,
  );
}

function pickMostCautiousValidityStatus(evidence: EvidenceItem[]): string | null {
  let fallback: string | null = null;
  let unknownCandidate: string | null = null;
  for (const ev of evidence) {
    const det = ev.validity?.determination?.trim();
    const st = ev.validity?.status?.trim();
    if (det && det.toLowerCase() === "not_in_force") return det;
    if (st && isInactiveValidityStatus(st)) return st;
    if (det && det.toLowerCase() === "unknown") unknownCandidate ??= det;
    else if (st && isUnknownValidityStatus(st)) unknownCandidate ??= st;
    if (!fallback) fallback = det || st || null;
  }
  return unknownCandidate ?? fallback;
}

function normalizeClaim(raw: unknown, index: number, defaultSection?: string): AnswerClaim {
  if (typeof raw === "string") {
    const section = defaultSection ?? null;
    const requiresVerification = section === "facts_to_verify";
    return {
      claim_id: section ? `${section}-${index + 1}` : `claim-${index + 1}`,
      text: raw.trim(),
      kind: section ? (KIND_BY_SECTION[section] ?? "finding") : "finding",
      section,
      supported: false,
      requires_verification: requiresVerification,
      confidence: null,
      validity_status: null,
      evidence: [],
    };
  }
  const obj = asObject(raw);
  const evidence = asArray(obj.evidence ?? obj.citations)
    .map(normalizeEvidence)
    .filter(isMeaningfulEvidence);
  const section = asString(obj.section) ?? defaultSection ?? null;
  const kind = asString(obj.kind) ?? (section ? (KIND_BY_SECTION[section] ?? "finding") : "finding");
  const rawConfidence = asString(obj.confidence);
  const lowerConfidence = rawConfidence?.toLowerCase() ?? null;
  const requiresVerification =
    section === "key_facts"
      ? false
      : typeof obj.requires_verification === "boolean"
        ? obj.requires_verification || section === "facts_to_verify" || kind === "fact_to_verify"
        : section === "facts_to_verify" ||
          kind === "fact_to_verify" ||
          lowerConfidence === "partial";

  let supported: boolean;
  if (evidence.length === 0) {
    supported = false;
  } else if (typeof obj.supported === "boolean") {
    supported = obj.supported;
  } else if (lowerConfidence) {
    supported = lowerConfidence !== "insufficient_evidence" && lowerConfidence !== "unsupported";
  } else {
    supported = true;
  }

  const confidence =
    evidence.length === 0 && lowerConfidence === "supported"
      ? requiresVerification
        ? "partial"
        : "insufficient_evidence"
      : rawConfidence;

  const validityStatus =
    evidence.length === 0
      ? null
      : (asString(obj.validity_status) ?? pickMostCautiousValidityStatus(evidence));

  return {
    claim_id: asString(obj.claim_id ?? obj.id) ?? (section ? `${section}-${index + 1}` : `claim-${index + 1}`),
    text: asString(obj.text ?? obj.statement ?? obj.content) ?? "",
    kind,
    section,
    supported,
    requires_verification: requiresVerification,
    confidence,
    validity_status: validityStatus,
    evidence,
  };
}

function normalizeCaseAnalysis(
  raw: unknown,
  claims: AnswerClaim[],
  enrichClaim?: (claim: AnswerClaim) => AnswerClaim,
): CaseAnalysis | null {
  const obj = asObject(raw);
  if (Object.keys(obj).length === 0) return null;

  const usedClaimIndices = new Set<number>();

  const findMatchingClaim = (section: string, text: string): AnswerClaim | null => {
    const trimmed = text.trim();
    const matchBy = (predicate: (claim: AnswerClaim, idx: number) => boolean): AnswerClaim | null => {
      const idx = claims.findIndex(predicate);
      if (idx >= 0) {
        usedClaimIndices.add(idx);
        return claims[idx];
      }
      return null;
    };

    return (
      matchBy((c, i) => !usedClaimIndices.has(i) && c.section === section && c.text.trim() === trimmed) ??
      matchBy(
        (c, i) =>
          !usedClaimIndices.has(i) &&
          (!c.section || c.section === "general") &&
          c.text.trim() === trimmed,
      ) ??
      matchBy((c, i) => !usedClaimIndices.has(i) && c.text.trim() === trimmed) ??
      claims.find((c) => c.section === section && c.text.trim() === trimmed) ??
      claims.find((c) => c.text.trim() === trimmed) ??
      null
    );
  };

  const mapList = (section: keyof CaseAnalysis): AnswerClaim[] =>
    asArray(obj[section]).map((item, idx) => {
      if (typeof item === "string") {
        const matched = findMatchingClaim(section, item);
        if (matched) {
          const requiresVerification = section === "facts_to_verify";
          return {
            ...matched,
            section,
            requires_verification: requiresVerification,
            supported: matched.evidence.length > 0 ? matched.supported : false,
          };
        }
        const normalized = normalizeClaim(item, idx, section);
        return enrichClaim ? enrichClaim(normalized) : normalized;
      }
      const normalized = normalizeClaim(item, idx, section);
      return enrichClaim ? enrichClaim(normalized) : normalized;
    });

  const result = {} as CaseAnalysis;
  for (const key of CASE_SECTION_KEYS) {
    result[key] = mapList(key);
  }
  return result;
}

function normalizeIndexMetadata(raw: unknown): IndexMetadata {
  const obj = asObject(raw);
  const sourceIds = Array.isArray(obj.source_ids)
    ? Array.from(new Set(obj.source_ids.map(asString).filter((id): id is string => Boolean(id))))
    : undefined;
  return {
    index_version: asString(obj.index_version ?? obj.index_revision ?? obj.version ?? obj.build_id),
    wiki_revision: asString(obj.wiki_revision ?? obj.git_revision ?? obj.revision ?? obj.commit),
    ontology_version: asString(obj.ontology_version),
    built_at: asString(obj.built_at ?? obj.indexed_at ?? obj.updated_at),
    graph_store: asString(obj.graph_store ?? obj.graph_backend),
    vector_store: asString(obj.vector_store ?? obj.vector_backend),
    document_count: asNumber(obj.document_count ?? obj.source_count),
    wiki_page_count: asNumber(obj.wiki_page_count ?? obj.page_count),
    ...(sourceIds !== undefined ? { source_ids: sourceIds } : {}),
  };
}

function normalizeRetrievalTrace(raw: unknown): RetrievalTrace {
  const obj = asObject(raw);
  const channelsUsed = asArray(obj.channels_used).map(String).filter(Boolean);
  const strategy = asString(obj.strategy);
  const parsedStrategyChannels =
    strategy && strategy.toLowerCase() !== "none"
      ? strategy
          .split("+")
          .map((s) => s.trim())
          .filter(Boolean)
      : [];
  return {
    channels_attempted: asArray(obj.channels_attempted).map(String).filter(Boolean),
    channels_used: channelsUsed.length > 0 ? channelsUsed : parsedStrategyChannels,
    concept_hits: asNumber(obj.concept_hits) ?? 0,
    graph_hits: asNumber(obj.graph_hits ?? obj.graph_hops) ?? 0,
    hybrid_hits: asNumber(obj.hybrid_hits) ?? 0,
    vector_hits: asNumber(obj.vector_hits ?? obj.chunk_count) ?? 0,
    wiki_pages_used: asArray(obj.wiki_pages_used).map(String).filter(Boolean),
    chunk_count: asNumber(obj.chunk_count),
    latency_ms: asNumber(obj.latency_ms),
  };
}

function normalizeConflicts(raw: unknown): ConflictRecord[] {
  const conflicts: ConflictRecord[] = [];
  for (const entry of asArray(raw)) {
    const c = asObject(entry);
    const description = asString(c.description ?? c.message);
    const topic = asString(c.topic ?? c.subject ?? c.conflict_id) ?? `conflict-${conflicts.length + 1}`;
    const positions: ConflictPosition[] = asArray(c.positions).map((p) => {
      const po = asObject(p);
      return {
        statement: asString(po.statement ?? po.excerpt ?? po.text) ?? "",
        regulation_name: asString(po.regulation_name ?? po.source_title),
        provision_number: asString(po.provision_number ?? po.provision),
        effective_date: asString(po.effective_date ?? po.effective_from),
        source_url: asString(po.source_url ?? po.official_url ?? po.url),
      };
    });
    if (description || positions.length > 0) {
      conflicts.push({
        topic,
        description: description ?? topic,
        positions,
      });
    }
  }
  return conflicts;
}

function normalizeNotices(
  obj: JsonObject,
  conflicts: ConflictRecord[],
  uncertaintyFlags: string[],
): UncertaintyNotice[] {
  const notices: UncertaintyNotice[] = [];
  const seenKey = new Set<string>();
  const seenKinds = new Set<string>();

  const pushNotice = (notice: UncertaintyNotice) => {
    const key = `${notice.kind}:${notice.message.trim().toLowerCase()}`;
    if (seenKey.has(key)) return;
    seenKey.add(key);
    seenKinds.add(notice.kind);
    notices.push(notice);
  };

  for (const raw of asArray(obj.notices)) {
    const n = asObject(raw);
    const message = asString(n.message ?? n.description);
    if (message) {
      pushNotice({
        kind: asString(n.kind) ?? "evidence_gap",
        message,
        evidence_ids: asArray(n.evidence_ids).map(String),
        claim_ids: asArray(n.claim_ids).map(String),
      });
    }
  }

  for (const conflict of conflicts) {
    if (conflict.description) {
      pushNotice({ kind: "conflict", message: conflict.description });
    }
  }

  for (const flag of uncertaintyFlags) {
    const lower = flag.toLowerCase();
    if (KNOWN_NOTICE_KINDS.has(lower)) {
      if (!seenKinds.has(lower)) {
        pushNotice({
          kind: lower,
          message: DEFAULT_NOTICE_MESSAGES[lower] ?? flag,
        });
      }
    } else {
      pushNotice({ kind: "evidence_gap", message: flag });
    }
  }

  return notices;
}

function hasAnswerFields(obj: JsonObject): boolean {
  return (
    obj.summary !== undefined ||
    obj.answer !== undefined ||
    Array.isArray(obj.claims) ||
    obj.status !== undefined ||
    obj.case_analysis !== undefined
  );
}

function isPlainObject(val: unknown): val is JsonObject {
  return Boolean(val) && typeof val === "object" && !Array.isArray(val);
}

function normalizeAnswerInternal(
  raw: unknown,
  defaultApproach: "wiki_ssot" | "vector_rag" = "wiki_ssot",
): AnswerResponse {
  const outer = asObject(raw);

  // 兼容包装形式的对比载荷，例如 { wiki: {...}, vector_baseline: {...} }
  const wrappedPrimary = !hasAnswerFields(outer)
    ? (outer.wiki ?? outer.wiki_ssot ?? outer.primary)
    : undefined;
  const obj: JsonObject = isPlainObject(wrappedPrimary)
    ? {
        question: outer.question,
        as_of_date: outer.as_of_date,
        query_date: outer.query_date,
        index_metadata: outer.index_metadata ?? outer.index,
        ...wrappedPrimary,
      }
    : outer;

  const conflicts = normalizeConflicts(obj.conflicts);
  const uncertaintyFlags = asArray(obj.uncertainty_flags)
    .map(asString)
    .filter((f): f is string => Boolean(f));
  const notices = normalizeNotices(obj, conflicts, uncertaintyFlags);
  const validityNotice = asString(obj.validity_notice);

  const conflictNotices = notices.filter((n) => n.kind === "conflict");
  const conflictClaimIds = new Set(
    conflictNotices.flatMap((n) => n.claim_ids ?? []).filter(Boolean),
  );
  const hasGlobalConflict =
    validityNotice === "conflict" ||
    conflicts.length > 0 ||
    conflictNotices.some((n) => !n.claim_ids || n.claim_ids.length === 0);

  const enrichClaimConfidence = (normalized: AnswerClaim): AnswerClaim => {
    if (normalized.confidence) return normalized;
    const hasEvidence = normalized.evidence.length > 0;
    let inferredConfidence: string | null = null;
    if (!normalized.supported) {
      inferredConfidence = normalized.requires_verification ? "partial" : "insufficient_evidence";
    } else if (
      hasEvidence &&
      (conflictClaimIds.has(normalized.claim_id) ||
        (hasGlobalConflict && conflictClaimIds.size === 0))
    ) {
      inferredConfidence = "conflict";
    } else if (
      (normalized.validity_status && isUnknownValidityStatus(normalized.validity_status)) ||
      normalized.evidence.some(
        (ev) =>
          ev.validity?.determination?.toLowerCase() === "unknown" ||
          (!ev.validity?.determination && Boolean(ev.validity?.status) && isUnknownValidityStatus(ev.validity?.status)),
      )
    ) {
      inferredConfidence = "unknown_validity";
    } else if (normalized.requires_verification) {
      inferredConfidence = "partial";
    } else {
      inferredConfidence = "supported";
    }
    return { ...normalized, confidence: inferredConfidence };
  };

  const claims = asArray(obj.claims).map((c, idx) => enrichClaimConfidence(normalizeClaim(c, idx)));

  const caseAnalysis = normalizeCaseAnalysis(obj.case_analysis, claims, enrichClaimConfidence);
  const citations = asArray(obj.citations).map(normalizeEvidence).filter(isMeaningfulEvidence);
  const claimEvidence = claims.flatMap((c) => c.evidence);
  const caseEvidence = caseAnalysis
    ? CASE_SECTION_KEYS.flatMap((k) => caseAnalysis[k].flatMap((c) => c.evidence))
    : [];
  const allCitations =
    citations.length > 0
      ? citations
      : [...claimEvidence, ...caseEvidence].filter((ev, idx, arr) => {
          const key =
            ev.evidence_id || ev.chunk_id || `${ev.source_id}:${ev.provision_number}:${ev.excerpt}`;
          return (
            arr.findIndex(
              (x) =>
                (x.evidence_id ||
                  x.chunk_id ||
                  `${x.source_id}:${x.provision_number}:${x.excerpt}`) === key,
            ) === idx
          );
        });

  const historicalDateFromNotice =
    validityNotice && validityNotice.startsWith("historical_as_of_")
      ? validityNotice.slice("historical_as_of_".length) || null
      : null;
  const historicalDateFromNoticeMessage =
    notices
      .filter((n) => n.kind === "historical_query")
      .map((n) => n.message.match(/\b(\d{4}-\d{2}-\d{2})\b/)?.[1] ?? null)
      .find((d): d is string => Boolean(d)) ?? null;

  const asOfDate = asString(obj.as_of_date);
  const queryDate =
    asString(obj.query_date) ??
    asOfDate ??
    historicalDateFromNotice ??
    historicalDateFromNoticeMessage;

  const rawLegalMode = asString(obj.legal_version_mode)?.toLowerCase() ?? null;
  let historicalQuery: boolean;
  if (typeof obj.historical_query === "boolean") {
    historicalQuery = obj.historical_query;
  } else if (rawLegalMode === "historical") {
    historicalQuery = true;
  } else if (rawLegalMode === "current") {
    historicalQuery = false;
  } else if (
    Boolean(historicalDateFromNotice) ||
    uncertaintyFlags.some((f) => f.toLowerCase() === "historical_query") ||
    notices.some((n) => n.kind === "historical_query")
  ) {
    historicalQuery = true;
  } else if (asOfDate && validityNotice !== "current_effective") {
    historicalQuery = true;
  } else {
    historicalQuery = false;
  }

  const legalVersionMode =
    rawLegalMode === "historical" || rawLegalMode === "current"
      ? rawLegalMode
      : historicalQuery
        ? "historical"
        : "current";

  const rawStatus = asString(obj.status);
  const errorMessage = asString(obj.error);
  const hasConflict =
    validityNotice === "conflict" ||
    conflicts.length > 0 ||
    notices.some((n) => n.kind === "conflict") ||
    claims.some((c) => c.confidence === "conflict");
  const allStructuredClaims = [
    ...claims,
    ...(caseAnalysis ? CASE_SECTION_KEYS.flatMap((k) => caseAnalysis[k]) : []),
  ];
  const hasSupportedClaim = allStructuredClaims.some((c) => c.supported && c.evidence.length > 0);
  const hasAnyEvidence = allCitations.length > 0 || hasSupportedClaim;
  const substantiveClaims = claims.filter((c) => !c.requires_verification);
  const hasInsufficient =
    validityNotice === "insufficient_evidence" ||
    notices.some((n) => n.kind === "insufficient_evidence") ||
    (claims.length > 0 &&
      claims.every((c) => !c.supported) &&
      (substantiveClaims.length > 0 || claims.some((c) => c.confidence === "insufficient_evidence"))) ||
    (!hasAnyEvidence && (allStructuredClaims.length > 0 || !rawStatus || rawStatus === "answered"));
  const hasNotInForceEvidence = allCitations.some(
    (ev) =>
      ev.validity?.determination?.toLowerCase() === "not_in_force" ||
      (!historicalQuery &&
        ev.validity?.determination?.toLowerCase() !== "in_force" &&
        isInactiveValidityStatus(ev.validity?.status)),
  );
  const hasUnknownValidityClaim = allStructuredClaims.some(
    (c) =>
      c.supported &&
      c.evidence.length > 0 &&
      (c.confidence?.toLowerCase() === "unknown_validity" ||
        (Boolean(c.validity_status) && isUnknownValidityStatus(c.validity_status)) ||
        c.evidence.some(
          (ev) =>
            ev.validity?.determination?.toLowerCase() === "unknown" ||
            (!ev.validity?.determination &&
              Boolean(ev.validity?.status) &&
              isUnknownValidityStatus(ev.validity?.status)),
        )),
  );
  const hasCaveat =
    validityNotice === "unknown_validity" ||
    hasNotInForceEvidence ||
    hasUnknownValidityClaim ||
    notices.some(
      (n) =>
        n.kind === "unknown_validity" ||
        n.kind === "evidence_gap" ||
        n.kind === "unsupported_claim",
    ) ||
    claims.some(
      (c) =>
        c.confidence === "unknown_validity" ||
        c.confidence === "partial" ||
        (!c.supported && !c.requires_verification),
    );

  let status: AnswerStatus =
    rawStatus === "answered" ||
    rawStatus === "answered_with_caveats" ||
    rawStatus === "insufficient_evidence" ||
    rawStatus === "conflict" ||
    rawStatus === "error"
      ? rawStatus
      : errorMessage
        ? "error"
        : hasInsufficient
          ? "insufficient_evidence"
          : hasConflict
            ? "conflict"
            : hasCaveat
              ? "answered_with_caveats"
              : "answered";

  // 当证据缺失、存在冲突或存在注意事项时，绝不显示绿色的“已回答”（有证据支持）徽标。
  if (status === "answered") {
    if (errorMessage) {
      status = "error";
    } else if (hasInsufficient) {
      status = "insufficient_evidence";
    } else if (hasConflict) {
      status = "conflict";
    } else if (hasCaveat) {
      status = "answered_with_caveats";
    }
  }

  const modelObj = asObject(obj.model);
  const hasModel = Object.keys(modelObj).length > 0 || Boolean(obj.prompt_version);

  const baselineRaw =
    obj.baseline_comparison ??
    obj.vector_baseline ??
    obj.baseline ??
    outer.baseline_comparison ??
    outer.vector_baseline ??
    outer.vector_rag ??
    outer.baseline;

  const normalizedBaselineInput = isPlainObject(baselineRaw)
    ? {
        question: outer.question,
        ...(baselineRaw.as_of_date === undefined && baselineRaw.query_date === undefined
          ? { as_of_date: outer.as_of_date, query_date: outer.query_date }
          : {}),
        index_metadata: outer.index_metadata ?? outer.index,
        ...baselineRaw,
      }
    : null;

  return {
    question: asString(obj.question) ?? "",
    approach: normalizeApproach(obj.approach ?? obj.mode, defaultApproach),
    status,
    summary: asString(obj.summary ?? obj.answer) ?? "",
    claims,
    case_analysis: caseAnalysis,
    notices,
    conflicts,
    uncertainty_flags: uncertaintyFlags,
    validity_notice: validityNotice,
    citations: allCitations,
    query_date: queryDate,
    historical_query: historicalQuery,
    legal_version_mode: legalVersionMode,
    index_metadata: normalizeIndexMetadata(obj.index_metadata ?? obj.index),
    model: hasModel
      ? {
          provider: asString(modelObj.provider),
          model: asString(modelObj.model),
          model_version: asString(modelObj.model_version),
          prompt_version: asString(modelObj.prompt_version ?? obj.prompt_version),
        }
      : null,
    retrieval: normalizeRetrievalTrace(obj.retrieval ?? obj.retrieval_trace),
    error: errorMessage,
    baseline_comparison: normalizedBaselineInput
      ? normalizeAnswerInternal(normalizedBaselineInput, "vector_rag")
      : null,
  };
}

export function normalizeAnswerResponse(raw: unknown): AnswerResponse {
  return normalizeAnswerInternal(raw, "wiki_ssot");
}

function normalizeSyncRun(raw: unknown, activeIndex?: IndexMetadata): SyncRunRecord {
  const obj = asObject(raw);
  const rawStatus = (asString(obj.status) ?? "unknown").toLowerCase();
  const status: SyncStatusValue =
    rawStatus === "idle" ||
    rawStatus === "running" ||
    rawStatus === "succeeded" ||
    rawStatus === "failed" ||
    rawStatus === "uninitialized"
      ? rawStatus
      : rawStatus === "ok" || rawStatus === "success" || rawStatus === "completed"
        ? "succeeded"
        : rawStatus === "error"
          ? "failed"
          : "unknown";

  const activeRevision = asString(obj.active_revision ?? obj.wiki_revision);
  const hasActiveIndex = Boolean(
    activeRevision || activeIndex?.index_version || activeIndex?.wiki_revision,
  );

  return {
    run_id: asString(obj.run_id ?? obj.id),
    target_revision: asString(obj.target_revision ?? obj.revision),
    active_revision: activeRevision,
    index_version: asString(obj.index_version),
    status,
    started_at: asString(obj.started_at),
    finished_at: asString(obj.finished_at ?? obj.ended_at ?? obj.completed_at),
    error_summary: asString(obj.error_summary ?? obj.error ?? obj.message),
    previous_index_preserved:
      typeof obj.previous_index_preserved === "boolean"
        ? obj.previous_index_preserved
        : status === "failed"
          ? hasActiveIndex
          : undefined,
    can_retry: typeof obj.can_retry === "boolean" ? obj.can_retry : status === "failed",
  };
}

export function normalizeImportJob(raw: unknown): ImportJobRecord {
  const obj = asObject(raw);
  const metaObj = asObject(obj.metadata);
  const error = asString(obj.error ?? obj.error_message ?? obj.detail);
  const status = asString(obj.status) ?? (error ? "failed" : "unknown");
  const rawWarnings = [
    ...(Array.isArray(obj.warnings) ? obj.warnings : obj.warnings ? [obj.warnings] : []),
    ...(obj.warning ? [obj.warning] : []),
    ...(Array.isArray(metaObj.warnings) ? metaObj.warnings : []),
  ];
  const warnings = Array.from(
    new Set(rawWarnings.map(asString).filter((w): w is string => Boolean(w))),
  );
  return {
    job_id: asString(obj.job_id ?? obj.id ?? obj.source_id) ?? `job-${Date.now()}`,
    source_id: asString(obj.source_id),
    filename: asString(obj.filename ?? obj.file_name ?? obj.name) ?? "未命名文件",
    sha256: asString(obj.sha256 ?? obj.checksum),
    duplicate: Boolean(obj.duplicate ?? obj.is_duplicate),
    status,
    parse_status: asString(obj.parse_status),
    ocr_status: asString(obj.ocr_status),
    index_status: asString(obj.index_status),
    chunk_count: asNumber(obj.chunk_count ?? obj.chunks),
    wiki_page: asString(obj.wiki_page ?? obj.page_path),
    error,
    error_stage: asString(obj.error_stage ?? obj.stage),
    warnings,
    imported_at: asString(obj.imported_at ?? obj.created_at ?? obj.fetched_at),
    can_retry: typeof obj.can_retry === "boolean" ? obj.can_retry : status === "failed",
  };
}

function normalizeWikiPageSummary(raw: unknown): WikiPageSummary {
  const obj = asObject(raw);
  const pageId = asString(obj.page_id ?? obj.id) ?? "";
  return {
    page_id: pageId,
    title: asString(obj.title) ?? pageId,
    page_type: asString(obj.page_type ?? obj.type)?.toLowerCase() ?? "",
    path: asString(obj.path) ?? "",
    summary: asString(obj.summary) ?? "",
    source_id: asString(obj.source_id ?? asObject(obj.frontmatter).source_id),
  };
}

export function normalizeWikiPagesResponse(raw: unknown): WikiPagesResponse {
  const obj = asObject(raw);
  const items = asArray(obj.items ?? obj.pages)
    .map(normalizeWikiPageSummary)
    .filter((item) => Boolean(item.page_id));
  return {
    items,
    total: asNumber(obj.total) ?? items.length,
    index_version: asString(obj.index_version),
    wiki_revision: asString(obj.wiki_revision),
  };
}

function normalizeWikiPageClaim(raw: unknown, index: number): WikiPageClaim {
  if (typeof raw === "string") {
    return {
      claim_id: `claim-${index + 1}`,
      text: raw.trim(),
      status: null,
      source_id: null,
      provision_number: null,
      provision_id: null,
      validity: null,
      evidence: [],
    };
  }
  const obj = asObject(raw);
  const evidence = asArray(obj.evidence)
    .map((entry) => {
      const ev = asObject(entry);
      const normalized = normalizeEvidence(entry);
      const loc = asObject(ev.location);
      return {
        ...normalized,
        paragraph: asNumber(loc.paragraph ?? ev.paragraph),
        char_start: asNumber(loc.char_start ?? ev.char_start),
        char_end: asNumber(loc.char_end ?? ev.char_end),
      };
    })
    .filter(isMeaningfulEvidence);
  const validity = normalizeValidity(obj.validity ?? obj.validity_status);
  return {
    claim_id: asString(obj.claim_id ?? obj.id) ?? `claim-${index + 1}`,
    text: asString(obj.text ?? obj.statement ?? obj.content) ?? "",
    status: asString(obj.status),
    source_id: asString(obj.source_id),
    provision_number: asString(obj.provision_number ?? obj.provision),
    provision_id: asString(obj.provision_id),
    validity,
    evidence,
  };
}

function normalizeOntologyProperty(raw: unknown): OntologyPropertyDefinition {
  const obj = asObject(raw);
  return {
    name: asString(obj.name) ?? "",
    label: asString(obj.label) ?? "",
    data_type: asString(obj.data_type ?? obj.type) ?? "string",
    description: asString(obj.description) ?? "",
    required: Boolean(obj.required),
    enum_values: asArray(obj.enum_values ?? obj.values)
      .map((entry) => asString(entry))
      .filter((entry): entry is string => Boolean(entry)),
  };
}

function normalizeOntologyEntityType(raw: unknown): OntologyEntityTypeDefinition {
  const obj = asObject(raw);
  return {
    name: asString(obj.name) ?? "",
    label: asString(obj.label) ?? "",
    description: asString(obj.description) ?? "",
    properties: asArray(obj.properties).map(normalizeOntologyProperty),
  };
}

function normalizeOntologyRelation(raw: unknown): OntologyRelationDefinition {
  const obj = asObject(raw);
  return {
    name: asString(obj.name) ?? "",
    label: asString(obj.label) ?? "",
    subject_type: asString(obj.subject_type ?? obj.subject) ?? "",
    object_type: asString(obj.object_type ?? obj.object) ?? "",
    description: asString(obj.description) ?? "",
  };
}

function normalizeOntologyValidation(raw: unknown): OntologyValidationResult {
  const obj = asObject(raw);
  const issues = asArray(obj.issues).map((entry) => {
    if (typeof entry === "string") return { message: entry };
    const item = asObject(entry);
    return {
      code: asString(item.code),
      message: asString(item.message) ?? "结构校验问题",
      path: asString(item.path),
    };
  });
  return {
    valid: typeof obj.valid === "boolean" ? obj.valid : issues.length === 0,
    issues,
  };
}

export function normalizeOntologyDocument(raw: unknown): OntologyDocument {
  const obj = asObject(raw);
  return {
    ontology_id: asString(obj.ontology_id ?? obj.id) ?? "",
    name: asString(obj.name) ?? "",
    scenario: asString(obj.scenario) ?? "",
    description: asString(obj.description) ?? "",
    status: (asString(obj.status) ?? "pending").toLowerCase(),
    version: asString(obj.version) ?? "0.1.0",
    base_ontology_version: asString(obj.base_ontology_version) ?? "",
    core_entity_types: asArray(obj.core_entity_types)
      .map((entry) => asString(entry))
      .filter((entry): entry is string => Boolean(entry)),
    entity_types: asArray(obj.entity_types).map(normalizeOntologyEntityType),
    relations: asArray(obj.relations).map(normalizeOntologyRelation),
    source_ids: asArray(obj.source_ids)
      .map((entry) => asString(entry))
      .filter((entry): entry is string => Boolean(entry)),
    created_at: asString(obj.created_at),
    updated_at: asString(obj.updated_at),
    approved_at: asString(obj.approved_at),
    approved_by: asString(obj.approved_by),
    generated_by: isPlainObject(obj.generated_by) ? obj.generated_by : null,
  };
}

export function normalizeOntologyCandidate(raw: unknown): OntologyCandidate {
  const obj = asObject(raw);
  return {
    ...normalizeOntologyDocument(obj),
    validation: normalizeOntologyValidation(obj.validation),
    is_active: Boolean(obj.is_active),
    active_ontology_id: asString(obj.active_ontology_id),
    deployment: isPlainObject(obj.deployment)
      ? (obj.deployment as OntologyCandidate["deployment"])
      : undefined,
  };
}

function normalizeOntologyCore(raw: unknown): OntologyCoreInfo {
  const obj = asObject(raw);
  return {
    core_ontology_version: asString(obj.core_ontology_version) ?? "",
    core_entity_types: asArray(obj.core_entity_types)
      .map((entry) => asString(entry))
      .filter((entry): entry is string => Boolean(entry)),
    core_relations: asArray(obj.core_relations).map((entry) => {
      const rel = asObject(entry);
      return {
        name: asString(rel.name) ?? "",
        subject_type: asString(rel.subject_type) ?? "",
        object_type: asString(rel.object_type) ?? "",
        description: asString(rel.description),
      };
    }),
  };
}

export function normalizeOntologyActiveResponse(raw: unknown): OntologyActiveResponse {
  const obj = asObject(raw);
  const ontology = obj.ontology ? normalizeOntologyDocument(obj.ontology) : null;
  return {
    active: typeof obj.active === "boolean" ? obj.active : Boolean(ontology),
    ontology,
    active_ontology_id: asString(obj.active_ontology_id ?? ontology?.ontology_id),
    ...normalizeOntologyCore(obj),
  };
}

export function normalizeOntologyCandidateList(raw: unknown): OntologyCandidateListResponse {
  const obj = asObject(raw);
  const items = asArray(obj.items ?? obj.candidates)
    .map(normalizeOntologyCandidate)
    .filter((item) => Boolean(item.ontology_id));
  return {
    items,
    active_ontology_id: asString(obj.active_ontology_id),
  };
}

export function normalizeWikiPageDetail(raw: unknown): WikiPageDetail {
  const obj = asObject(raw);
  const frontmatter = asObject(obj.frontmatter ?? obj.metadata);
  const pageId = asString(obj.page_id ?? obj.id ?? frontmatter.id) ?? "";
  const wikilinks: string[] = [];
  for (const entry of asArray(obj.wikilinks)) {
    const link = asString(entry);
    if (link && !wikilinks.includes(link)) wikilinks.push(link);
  }
  const claims = asArray(obj.claims ?? frontmatter.claims)
    .map(normalizeWikiPageClaim)
    .filter((claim) => Boolean(claim.text));
  return {
    page_id: pageId,
    title: asString(obj.title ?? frontmatter.title) ?? pageId,
    page_type: asString(obj.page_type ?? obj.type ?? frontmatter.type)?.toLowerCase() ?? "",
    path: asString(obj.path) ?? "",
    frontmatter,
    body: typeof obj.body === "string" ? obj.body : "",
    wikilinks,
    claims,
    index_version: asString(obj.index_version),
    wiki_revision: asString(obj.wiki_revision),
  };
}

function normalizeWikiEditCommit(raw: unknown): WikiEditCommitInfo | null {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  const obj = asObject(raw);
  return {
    committed: Boolean(obj.committed),
    revision: asString(obj.revision),
    paths: asArray(obj.paths).map((entry) => asString(entry)).filter((v): v is string => Boolean(v)),
    message: asString(obj.message),
    skipped_reason: asString(obj.skipped_reason),
    conflicts: asArray(obj.conflicts).map((entry) => asString(entry)).filter((v): v is string => Boolean(v)),
    branch: asString(obj.branch),
  };
}

function normalizeWikiEditCompile(raw: unknown): WikiEditCompileInfo | null {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  const obj = asObject(raw);
  return {
    ok: typeof obj.ok === "boolean" ? obj.ok : undefined,
    status: asString(obj.status),
    ran_full_compile: typeof obj.ran_full_compile === "boolean" ? obj.ran_full_compile : undefined,
    protected_generated_blocks: asArray(obj.protected_generated_blocks)
      .map((entry) => asString(entry))
      .filter((v): v is string => Boolean(v)),
  };
}

export function normalizeWikiEditResponse(raw: unknown): WikiEditResponse {
  const obj = asObject(raw);
  const status = asString(obj.status) ?? "saved";
  const wikiRevision = asString(obj.wiki_revision);
  const indexVersion = asString(obj.index_version ?? obj.active_index_version);
  const syncRaw = obj.sync;
  const sync =
    syncRaw && typeof syncRaw === "object" && !Array.isArray(syncRaw)
      ? normalizeSyncRun(syncRaw, {
          wiki_revision: wikiRevision,
          index_version: indexVersion,
        })
      : null;
  const warnings = asArray(obj.warnings)
    .map((entry) => asString(entry))
    .filter((v): v is string => Boolean(v));
  return {
    ok: obj.ok !== false,
    status,
    page_id: asString(obj.page_id) ?? "",
    page_type: asString(obj.page_type)?.toLowerCase() ?? null,
    title: asString(obj.title),
    updated_path: asString(obj.updated_path) ?? "",
    page_path: asString(obj.page_path) ?? "",
    changed: typeof obj.changed === "boolean" ? obj.changed : true,
    published: typeof obj.published === "boolean" ? obj.published : status === "published",
    wiki_revision: wikiRevision,
    working_tree_revision: asString(obj.working_tree_revision),
    index_version: asString(obj.index_version),
    active_index_version: asString(obj.active_index_version),
    content_sha256: asString(obj.content_sha256),
    body_sha256: asString(obj.body_sha256),
    compile: normalizeWikiEditCompile(obj.compile),
    commit: normalizeWikiEditCommit(obj.commit),
    sync,
    branch: asString(obj.branch),
    pull_request_required: typeof obj.pull_request_required === "boolean" ? obj.pull_request_required : false,
    warnings,
  };
}

async function parseErrorResponse(response: Response): Promise<ApiClientError> {
  let payload: unknown = null;
  const contentType = response.headers.get("content-type") || "";
  try {
    if (contentType.includes("application/json")) {
      payload = await response.json();
    } else {
      const text = await response.text();
      payload = text ? { detail: text } : null;
    }
  } catch {
    payload = null;
  }

  const obj = asObject(payload);
  let message = `请求失败（HTTP ${response.status}）`;

  if (typeof obj.detail === "string" && obj.detail.trim()) {
    message = obj.detail.trim();
  } else if (Array.isArray(obj.detail)) {
    const parts = obj.detail.map((entry) => {
      const e = asObject(entry);
      const loc = Array.isArray(e.loc) ? e.loc.join(".") : "";
      const msg = asString(e.msg) ?? "取值无效";
      return loc ? `${loc}: ${msg}` : msg;
    });
    if (parts.length > 0) message = parts.join("; ");
  } else if (typeof obj.error === "string" && obj.error.trim()) {
    message = obj.error.trim();
  } else if (typeof obj.message === "string" && obj.message.trim()) {
    message = obj.message.trim();
  }

  const rawDetails = obj.details;
  const details =
    rawDetails && typeof rawDetails === "object" && !Array.isArray(rawDetails)
      ? (rawDetails as JsonObject)
      : null;

  return new ApiClientError(message, {
    status: response.status,
    stage: asString(obj.stage ?? obj.error_stage),
    code: asString(obj.error_code ?? obj.code),
    file: asString(obj.file),
    field: asString(obj.field),
    details,
  });
}

export class WikiApiClient {
  private readonly baseUrl: string;
  private readonly apiPrefix: string;
  private readonly fetchImpl: typeof fetch;

  constructor(options: { baseUrl?: string; apiPrefix?: string; fetchImpl?: typeof fetch } = {}) {
    this.baseUrl = (options.baseUrl ?? import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/+$/, "");
    this.apiPrefix = (options.apiPrefix ?? import.meta.env.VITE_API_PREFIX ?? "/api").replace(/\/+$/, "");
    this.fetchImpl = options.fetchImpl ?? fetch.bind(globalThis);
  }

  private url(path: string): string {
    const cleanPath = path.startsWith("/") ? path : `/${path}`;
    return `${this.baseUrl}${this.apiPrefix}${cleanPath}`;
  }

  private async requestJson(path: string, init?: RequestInit): Promise<unknown> {
    let response: Response;
    try {
      response = await this.fetchImpl(this.url(path), init);
    } catch (err) {
      const reason = err instanceof Error ? err.message : String(err);
      throw new ApiClientError(
        `无法连接本地后端 API（${this.url(path)}）：${reason}。请确认 FastAPI 服务已启动。`,
        { status: 0, stage: "network", code: "BACKEND_UNREACHABLE" },
      );
    }
    if (!response.ok) {
      throw await parseErrorResponse(response);
    }
    return response.json();
  }

  async getStatus(): Promise<SystemStatus> {
    try {
      const raw = asObject(await this.requestJson("/status"));
      const activeIndex = normalizeIndexMetadata(raw.active_index ?? raw.index ?? raw.index_metadata);
      const topLevelSyncStatus = asString(raw.sync_status ?? raw.status)?.toLowerCase() ?? "";
      const hasTopLevelSyncFields =
        raw.sync_status !== undefined ||
        raw.target_revision !== undefined ||
        raw.active_revision !== undefined ||
        raw.run_id !== undefined ||
        ["idle", "running", "succeeded", "failed", "uninitialized"].includes(topLevelSyncStatus);
      const syncObj = raw.sync
        ? normalizeSyncRun(raw.sync, activeIndex)
        : hasTopLevelSyncFields
          ? normalizeSyncRun({ ...raw, status: raw.sync_status ?? raw.status }, activeIndex)
          : normalizeSyncRun({ status: "unknown" }, activeIndex);
      const history = asArray(raw.sync_history ?? raw.history).map((item) => normalizeSyncRun(item));
      return {
        service_status: asString(raw.service_status ?? raw.status) ?? "ok",
        reachable: true,
        active_index: activeIndex,
        sync: syncObj,
        sync_history: history,
        config_warnings: asArray(raw.config_warnings ?? raw.warnings).map(String),
        connection_error: null,
      };
    } catch (primaryErr) {
      if (primaryErr instanceof ApiClientError && primaryErr.status === 404) {
        // 针对分别提供 /sync/status 与 /health 的后端进行兜底探测。
        try {
          const syncRaw = asObject(await this.requestJson("/sync/status"));
          const activeIndex = normalizeIndexMetadata(syncRaw.active_index ?? syncRaw.index_metadata);
          return {
            service_status: "ok",
            reachable: true,
            active_index: activeIndex,
            sync: normalizeSyncRun(syncRaw.sync ?? syncRaw, activeIndex),
            sync_history: asArray(syncRaw.history ?? syncRaw.sync_history).map((item) =>
              normalizeSyncRun(item),
            ),
            config_warnings: asArray(syncRaw.config_warnings).map(String),
            connection_error: null,
          };
        } catch (fallbackErr) {
          return this.offlineStatus(fallbackErr);
        }
      }
      return this.offlineStatus(primaryErr);
    }
  }

  private offlineStatus(err: unknown): SystemStatus {
    const message = err instanceof Error ? err.message : String(err);
    return {
      service_status: "offline",
      reachable: false,
      active_index: {},
      sync: { status: "unknown" },
      sync_history: [],
      config_warnings: [],
      connection_error: message,
    };
  }

  async askQuestion(submission: QuerySubmission): Promise<AnswerResponse> {
    const apiMode =
      submission.mode === "vector_rag" || submission.mode === "vector_baseline"
        ? "vector_baseline"
        : submission.mode === "compare"
          ? "compare"
          : "wiki";
    const approach = apiMode === "vector_baseline" ? "vector_rag" : "wiki_ssot";
    const payload: Record<string, unknown> = {
      question: submission.question.trim(),
      mode: apiMode,
      approach,
      include_comparison: apiMode === "compare",
    };
    if (submission.userRole) {
      payload.user_role = submission.userRole;
    }

    try {
      const raw = await this.requestJson("/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      return normalizeAnswerResponse(raw);
    } catch (err) {
      if (err instanceof ApiClientError && err.status === 404) {
        const raw = await this.requestJson("/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        return normalizeAnswerResponse(raw);
      }
      throw err;
    }
  }

  async listImports(limit = 50): Promise<ImportJobRecord[]> {
    const raw = await this.requestJson(`/imports?limit=${encodeURIComponent(String(limit))}`);
    if (Array.isArray(raw)) return raw.map(normalizeImportJob);
    const obj = asObject(raw);
    return asArray(obj.items ?? obj.imports ?? obj.jobs).map(normalizeImportJob);
  }

  async listWikiPages(options: {
    query?: string;
    pageType?: string;
    limit?: number;
  } = {}): Promise<WikiPagesResponse> {
    const params = new URLSearchParams();
    params.set("query", options.query?.trim() ?? "");
    params.set("page_type", options.pageType?.trim() ?? "");
    params.set("limit", String(options.limit ?? 50));
    const raw = await this.requestJson(`/wiki/pages?${params.toString()}`);
    if (Array.isArray(raw)) {
      return normalizeWikiPagesResponse({ items: raw });
    }
    return normalizeWikiPagesResponse(raw);
  }

  async getWikiPage(pageId: string): Promise<WikiPageDetail> {
    const id = pageId.trim();
    if (!id) {
      throw new ApiClientError("缺少页面标识（page_id），无法加载知识库页面。", {
        status: 400,
        stage: "validation",
        code: "MISSING_PAGE_ID",
      });
    }
    const raw = await this.requestJson(`/wiki/page?page_id=${encodeURIComponent(id)}`);
    return normalizeWikiPageDetail(raw);
  }

  async saveWikiPage(input: WikiSavePageInput): Promise<WikiEditResponse> {
    const pageId = input.pageId.trim();
    if (!pageId) {
      throw new ApiClientError("缺少页面标识（page_id），无法保存知识库页面。", {
        status: 400,
        stage: "validation",
        code: "MISSING_PAGE_ID",
      });
    }
    const payload: Record<string, unknown> = {
      page_id: pageId,
      body: input.body,
      sync: Boolean(input.sync),
    };
    const message = input.commitMessage?.trim();
    if (message) payload.commit_message = message;
    const expectedSha = input.expectedSha256?.trim();
    if (expectedSha) payload.expected_sha256 = expectedSha;
    const raw = await this.requestJson("/wiki/page", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    return normalizeWikiEditResponse(raw);
  }

  async syncWikiPage(input: WikiSyncPageInput): Promise<WikiEditResponse> {
    const pageId = input.pageId.trim();
    if (!pageId) {
      throw new ApiClientError("缺少页面标识（page_id），无法同步知识库页面到活动索引。", {
        status: 400,
        stage: "validation",
        code: "MISSING_PAGE_ID",
      });
    }
    const message = input.commitMessage?.trim();
    const payload: Record<string, unknown> = { page_id: pageId };
    if (message) payload.commit_message = message;
    try {
      const raw = await this.requestJson("/wiki/page/sync", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      return normalizeWikiEditResponse(raw);
    } catch (err) {
      // 旧版后端仅提供路径形式的同步路由。路由缺失时会表现为
      // 通用 404（而不是 NOT_FOUND / NO_ACTIVE_INDEX）。
      if (
        err instanceof ApiClientError &&
        err.status === 404 &&
        err.code !== "NOT_FOUND" &&
        err.code !== "NO_ACTIVE_INDEX"
      ) {
        const segments = pageId
          .split("/")
          .filter((segment) => segment.length > 0)
          .map((segment) => encodeURIComponent(segment))
          .join("/");
        const pathPayload: Record<string, unknown> = {};
        if (message) pathPayload.commit_message = message;
        const raw = await this.requestJson(`/wiki/page/${segments}/sync`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(pathPayload),
        });
        return normalizeWikiEditResponse(raw);
      }
      throw err;
    }
  }

  async getActiveOntology(): Promise<OntologyActiveResponse> {
    const raw = await this.requestJson("/ontology/active");
    return normalizeOntologyActiveResponse(raw);
  }

  async listOntologyCandidates(): Promise<OntologyCandidateListResponse> {
    const raw = await this.requestJson("/ontology/candidates");
    return normalizeOntologyCandidateList(raw);
  }

  async listImportedSources(): Promise<ImportedSource[]> {
    const raw = asObject(await this.requestJson("/imports/sources"));
    return asArray(raw.items)
      .map((entry) => asObject(entry))
      .map((entry) => ({
        source_id: asString(entry.source_id) ?? "",
        title: asString(entry.title) ?? asString(entry.source_id) ?? "未命名资料",
        imported_at: asString(entry.imported_at),
        parse_status: asString(entry.parse_status),
        chunk_count: typeof entry.chunk_count === "number" ? entry.chunk_count : 0,
      }))
      .filter((source) => source.source_id);
  }

  async createOntologyUpdateDraft(ontologyId?: string): Promise<OntologyCandidate> {
    const id = ontologyId?.trim();
    const path = id
      ? `/ontology/candidates/${encodeURIComponent(id)}/revise`
      : "/ontology/active/draft";
    const raw = await this.requestJson(path, { method: "POST" });
    return normalizeOntologyCandidate(raw);
  }

  async generateOntology(scenario: string, sourceIds: string[], name?: string): Promise<OntologyCandidate> {
    const trimmed = scenario.trim();
    if (!trimmed) {
      throw new ApiClientError("请输入业务场景描述后再生成候选本体。", {
        status: 400,
        stage: "validation",
        code: "MISSING_SCENARIO",
        field: "scenario",
      });
    }
    if (sourceIds.length === 0) {
      throw new ApiClientError("请选择至少一份已导入资料。", {
        status: 400,
        stage: "validation",
        code: "MISSING_SOURCE_IDS",
        field: "source_ids",
      });
    }
    const payload: Record<string, unknown> = { scenario: trimmed, source_ids: sourceIds };
    if (name?.trim()) payload.name = name.trim();
    const raw = await this.requestJson("/ontology/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    return normalizeOntologyCandidate(raw);
  }

  async updateOntologyCandidate(
    ontologyId: string,
    input: OntologyCandidateUpdateInput,
  ): Promise<OntologyCandidate> {
    const id = ontologyId.trim();
    if (!id) {
      throw new ApiClientError("缺少本体标识（ontology_id），无法保存候选本体。", {
        status: 400,
        stage: "validation",
        code: "MISSING_ONTOLOGY_ID",
        field: "ontology_id",
      });
    }
    const raw = await this.requestJson(`/ontology/candidates/${encodeURIComponent(id)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(input),
    });
    return normalizeOntologyCandidate(raw);
  }

  async approveOntologyCandidate(ontologyId: string, apply = true): Promise<OntologyCandidate> {
    const id = ontologyId.trim();
    if (!id) {
      throw new ApiClientError("缺少本体标识（ontology_id），无法批准候选本体。", {
        status: 400,
        stage: "validation",
        code: "MISSING_ONTOLOGY_ID",
        field: "ontology_id",
      });
    }
    const raw = await this.requestJson(`/ontology/candidates/${encodeURIComponent(id)}/approve`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ apply }),
    });
    return normalizeOntologyCandidate(raw);
  }

  async uploadFile(file: File, metadata: Partial<UploadMetadata> = {}): Promise<ImportJobRecord> {
    if (!isSupportedUploadFile(file.name)) {
      throw new ApiClientError(
        `不支持的文件类型“${file.name}”。支持的格式：${ACCEPTED_UPLOAD_EXTENSIONS.join("、")}。`,
        { status: 400, stage: "validation", code: "UNSUPPORTED_FILE_TYPE", file: file.name },
      );
    }

    const effectiveFrom = metadata.effective_from?.trim() || "";
    const effectiveTo = metadata.effective_to?.trim() || "";
    const dateRangeError = validateEffectiveDateRange(effectiveFrom, effectiveTo);
    if (dateRangeError) {
      throw new ApiClientError(dateRangeError, {
        status: 400,
        stage: "validation",
        code: "INVALID_DATE_RANGE",
        file: file.name,
        field: "effective_to",
      });
    }

    const formData = new FormData();
    formData.append("file", file);
    if (metadata.title?.trim()) formData.append("title", metadata.title.trim());
    if (metadata.issuing_authority?.trim()) {
      formData.append("issuing_authority", metadata.issuing_authority.trim());
    }
    if (metadata.official_url?.trim()) formData.append("official_url", metadata.official_url.trim());
    if (metadata.publication_date?.trim()) {
      formData.append("publication_date", metadata.publication_date.trim());
    }
    if (effectiveFrom) {
      formData.append("effective_from", effectiveFrom);
    }
    if (effectiveTo) {
      formData.append("effective_to", effectiveTo);
    }
    formData.append("validity_status", metadata.validity_status?.trim() || "unknown");
    if (metadata.jurisdiction?.trim()) formData.append("jurisdiction", metadata.jurisdiction.trim());
    formData.append("auto_compile", String(metadata.auto_compile ?? true));

    const raw = await this.requestJson("/import/upload", {
      method: "POST",
      body: formData,
    });
    return normalizeImportJob(raw);
  }

  async retryImport(jobId: string): Promise<ImportJobRecord> {
    const raw = await this.requestJson(`/imports/${encodeURIComponent(jobId)}/retry`, {
      method: "POST",
    });
    return normalizeImportJob(raw);
  }

  async retrySync(): Promise<SystemStatus> {
    const raw = asObject(await this.requestJson("/sync/retry", { method: "POST" }));
    const next = await this.getStatus();
    const postHistory = asArray(raw.history ?? raw.sync_history).map((item) => normalizeSyncRun(item));
    if (next.sync_history.length === 0 && postHistory.length > 0) {
      return { ...next, sync_history: postHistory };
    }
    return next;
  }

  async runSync(revision?: string): Promise<SystemStatus> {
    const raw = asObject(
      await this.requestJson("/sync/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(revision ? { revision } : {}),
      }),
    );
    const next = await this.getStatus();
    const postHistory = asArray(raw.history ?? raw.sync_history).map((item) => normalizeSyncRun(item));
    if (next.sync_history.length === 0 && postHistory.length > 0) {
      return { ...next, sync_history: postHistory };
    }
    return next;
  }
}

export const defaultApiClient = new WikiApiClient();
