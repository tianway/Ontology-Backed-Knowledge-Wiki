import { useState } from "react";
import type { AnswerClaim, AnswerResponse, CaseAnalysis } from "../types";
import {
  isInactiveValidityStatus,
  isUnknownValidityStatus,
  recordedValidityStatusBadgeClass,
} from "../validity";
import { EvidenceCard } from "./EvidenceCard";
import { safeExternalUrl, validityLabel } from "../display";

const NOTICE_KIND_LABELS: Record<string, string> = {
  conflict: "来源冲突",
  unknown_validity: "效力未知",
  insufficient_evidence: "证据不足",
  unsupported_claim: "结论缺乏支持",
  evidence_gap: "证据缺口",
  historical_query: "历史版本查询",
};

const CLAIM_SECTION_LABELS: Record<string, string> = {
  applicable_basis: "适用依据",
  key_facts: "关键事实",
  facts_to_verify: "需核实事实",
  procedure_requirements: "程序要求",
  available_courses_of_action: "可选处置方式",
  concrete_steps: "具体步骤",
  general: "一般结论",
};

function noticeKindLabel(kind: string): string {
  const key = kind.trim().toLowerCase();
  return NOTICE_KIND_LABELS[key] ?? kind;
}

interface AnswerViewProps {
  answer: AnswerResponse;
  title?: string;
}

const CASE_SECTIONS: Array<{ key: keyof CaseAnalysis; label: string; highlight?: boolean }> = [
  { key: "applicable_basis", label: "适用法律依据" },
  { key: "key_facts", label: "关键事实" },
  { key: "facts_to_verify", label: "需核实的事实", highlight: true },
  { key: "procedure_requirements", label: "程序要求" },
  { key: "available_courses_of_action", label: "可选处置方式" },
  { key: "concrete_steps", label: "具体步骤" },
];

export function statusBadge(status: AnswerResponse["status"]): { label: string; className: string } {
  switch (status) {
    case "answered":
      return { label: "有证据支持", className: "chip chip-ok" };
    case "answered_with_caveats":
      return { label: "已回答（含注意事项）", className: "chip chip-warn" };
    case "conflict":
      return { label: "检测到来源冲突", className: "chip chip-danger" };
    case "insufficient_evidence":
      return { label: "证据不足", className: "chip chip-warn" };
    case "error":
      return { label: "错误", className: "chip chip-danger" };
  }
}

function isVectorBaseline(approach: string): boolean {
  const normalized = approach.trim().toLowerCase();
  return (
    normalized === "vector_rag" ||
    normalized === "vector_baseline" ||
    normalized === "vector" ||
    normalized === "rag_baseline"
  );
}

function isHistoricalAnswer(answer: AnswerResponse): boolean {
  const noticeHistoricalDate =
    answer.validity_notice && answer.validity_notice.startsWith("historical_as_of_")
      ? answer.validity_notice.slice("historical_as_of_".length) || null
      : null;
  return Boolean(
    answer.historical_query ||
      answer.legal_version_mode === "historical" ||
      noticeHistoricalDate,
  );
}

function allAnswerClaims(answer: AnswerResponse): AnswerClaim[] {
  if (!answer.case_analysis) return answer.claims;
  return [
    ...answer.claims,
    ...CASE_SECTIONS.flatMap(({ key }) => answer.case_analysis?.[key] ?? []),
  ];
}

function answerHasUnknownValidity(answer: AnswerResponse): boolean {
  const claims = allAnswerClaims(answer);
  return (
    answer.validity_notice === "unknown_validity" ||
    answer.notices.some((n) => n.kind === "unknown_validity") ||
    claims.some(
      (c) =>
        c.confidence?.toLowerCase() === "unknown_validity" ||
        (c.supported &&
          c.evidence.length > 0 &&
          ((Boolean(c.validity_status) && isUnknownValidityStatus(c.validity_status)) ||
            c.evidence.some(
              (ev) =>
                ev.validity?.determination?.toLowerCase() === "unknown" ||
                (!ev.validity?.determination &&
                  Boolean(ev.validity?.status) &&
                  isUnknownValidityStatus(ev.validity?.status)),
            ))),
    )
  );
}

export function versionBadge(answer: AnswerResponse): { label: string; className: string } {
  const noticeHistoricalDate =
    answer.validity_notice && answer.validity_notice.startsWith("historical_as_of_")
      ? answer.validity_notice.slice("historical_as_of_".length) || null
      : null;
  const isHistorical = isHistoricalAnswer(answer);
  const displayDate = answer.query_date || noticeHistoricalDate;
  const hasUnknownValidity = answerHasUnknownValidity(answer);

  if (isHistorical) {
    if (answer.status === "error" || answer.status === "conflict") {
      return {
        label: displayDate ? `历史时点：${displayDate}` : "历史版本查询",
        className: "chip chip-danger",
      };
    }
    const isDegraded =
      answer.status === "insufficient_evidence" ||
      answer.status === "answered_with_caveats" ||
      hasUnknownValidity;
    return {
      label: displayDate ? `历史时点：${displayDate}` : "历史版本查询",
      className: isDegraded ? "chip chip-warn" : "chip chip-neutral",
    };
  }
  if (answer.status === "error") {
    return { label: "效力不可用", className: "chip chip-danger" };
  }
  const claims = allAnswerClaims(answer);
  const hasSupportedClaim = claims.some((c) => c.supported && c.evidence.length > 0);
  const hasNoEvidence =
    (claims.length === 0 && answer.citations.length === 0) ||
    (claims.length > 0 && !hasSupportedClaim);
  if (
    answer.status === "insufficient_evidence" ||
    answer.validity_notice === "insufficient_evidence" ||
    hasNoEvidence
  ) {
    return { label: "效力未经核实", className: "chip chip-warn" };
  }
  if (answer.status === "conflict" || answer.validity_notice === "conflict") {
    return { label: "法律依据存在冲突", className: "chip chip-danger" };
  }
  if (hasUnknownValidity) {
    return {
      label: displayDate ? `效力未知（${displayDate}）` : "效力未知",
      className: "chip chip-warn",
    };
  }
  const allEvidence = [...answer.citations, ...claims.flatMap((c) => c.evidence)];
  const hasNonEffectiveEvidence = allEvidence.some(
    (ev) =>
      ev.validity?.determination?.toLowerCase() === "not_in_force" ||
      (ev.validity?.determination?.toLowerCase() !== "in_force" &&
        isInactiveValidityStatus(ev.validity?.status)),
  );
  if (hasNonEffectiveEvidence) {
    return { label: "包含非现行有效依据", className: "chip chip-danger" };
  }
  return {
    label: displayDate
      ? `现行有效（${displayDate}）`
      : "现行有效版本",
    className: "chip chip-neutral",
  };
}

function ClaimCard({
  claim,
  defaultExpanded,
  isHistorical,
}: {
  claim: AnswerClaim;
  defaultExpanded: boolean;
  isHistorical: boolean;
}) {
  const [expanded, setExpanded] = useState(defaultExpanded);
  const hasEvidence = claim.evidence.length > 0;
  const isSupported = claim.supported && hasEvidence;
  const isScenarioPremise = claim.section === "key_facts" && !hasEvidence && !claim.requires_verification;
  const confidence = claim.confidence?.toLowerCase() ?? null;
  const isConflict = confidence === "conflict";
  const lowerValidity = claim.validity_status?.toLowerCase() ?? null;
  const hasExplicitInForce = claim.evidence.some(
    (ev) => ev.validity?.determination?.toLowerCase() === "in_force",
  );
  const isNotInForce =
    hasEvidence &&
    (claim.evidence.some((ev) => ev.validity?.determination?.toLowerCase() === "not_in_force") ||
      (!isHistorical &&
        !hasExplicitInForce &&
        (isInactiveValidityStatus(claim.validity_status) ||
          claim.evidence.some((ev) => isInactiveValidityStatus(ev.validity?.status)))));
  const isUnknownValidity =
    confidence === "unknown_validity" ||
    (Boolean(lowerValidity) && isUnknownValidityStatus(lowerValidity)) ||
    claim.evidence.some(
      (ev) =>
        ev.validity?.determination?.toLowerCase() === "unknown" ||
        (!ev.validity?.determination && Boolean(ev.validity?.status) && isUnknownValidityStatus(ev.validity?.status)),
    );
  const showValidityChip =
    isSupported &&
    Boolean(claim.validity_status) &&
    !(isUnknownValidity && isUnknownValidityStatus(claim.validity_status));

  return (
    <div
      className={`claim-card ${(!isSupported && !isScenarioPremise) || isConflict || isNotInForce ? "claim-unsupported" : ""} ${claim.requires_verification ? "claim-verify" : ""}`}
      data-testid="answer-claim"
    >
      <div className="claim-header">
        <div className="claim-badges">
          <span className="claim-id">{claim.claim_id}</span>
          {claim.section && <span className="chip chip-neutral">{CLAIM_SECTION_LABELS[claim.section] ?? claim.section}</span>}
          {isConflict ? (
            <span className="chip chip-danger">
              {hasEvidence ? `存在冲突（${claim.evidence.length}）` : "存在冲突（无证据）"}
            </span>
          ) : isScenarioPremise ? (
            <span className="chip chip-neutral">题设前提</span>
          ) : !isSupported ? (
            claim.requires_verification ? (
              <>
                <span className="chip chip-warn">需核实</span>
                <span className="chip chip-neutral">
                  {hasEvidence ? `仅作背景参考（${claim.evidence.length}）` : "无证据"}
                </span>
              </>
            ) : (
              <span className="chip chip-danger">无证据支持 / 存在缺口</span>
            )
          ) : isNotInForce ? (
            <span className="chip chip-danger">非现行有效（{claim.evidence.length}）</span>
          ) : isUnknownValidity ? (
            <span className="chip chip-warn">效力未知（{claim.evidence.length}）</span>
          ) : claim.requires_verification || confidence === "partial" ? (
            <span className="chip chip-warn">部分支持 / 需核实（{claim.evidence.length}）</span>
          ) : (
            <span className="chip chip-ok">有证据（{claim.evidence.length}）</span>
          )}
          {isConflict && claim.requires_verification && (
            <span className="chip chip-warn">需核实事实</span>
          )}
          {showValidityChip && claim.validity_status && (
            <span className={recordedValidityStatusBadgeClass(claim.validity_status)}>
              效力：{validityLabel(claim.validity_status)}
            </span>
          )}
        </div>
        {hasEvidence && (
          <button
            type="button"
            className="btn btn-ghost btn-xs"
            onClick={() => setExpanded((prev) => !prev)}
            aria-expanded={expanded}
          >
            {expanded ? "收起证据" : `展开证据（${claim.evidence.length}）`}
          </button>
        )}
      </div>

      <p className="claim-text">{claim.text}</p>

      {!hasEvidence && claim.requires_verification && (
        <p className="claim-verify-note">
          需对照原始材料核实该事实；当前未附来源引用。
        </p>
      )}

      {!hasEvidence && !claim.requires_verification && !isScenarioPremise && (
        <p className="claim-warning">
          该结论未附直接来源引用，在匹配到原文之前请视为未经核实。
        </p>
      )}

      {hasEvidence && !isSupported && !claim.requires_verification && (
        <p className="claim-warning">
          所附材料不能为该结论提供可追溯的一手来源支持，在匹配到原始法条之前请视为未经核实。
        </p>
      )}

      {isSupported && isNotInForce && (
        <p className="claim-warning">
          所引用的法律条款在查询日期并非现行有效，依赖该结论前请核实当前适用的规定。
        </p>
      )}

      {expanded && hasEvidence && (
        <div className="claim-evidence-list">
          {claim.evidence.map((ev, idx) => (
            <EvidenceCard key={ev.evidence_id || ev.chunk_id || idx} evidence={ev} index={idx} />
          ))}
        </div>
      )}
    </div>
  );
}

export function AnswerView({ answer, title }: AnswerViewProps) {
  const badge = statusBadge(answer.status);
  const version = versionBadge(answer);
  const isHistorical = isHistoricalAnswer(answer);
  const showHistoricalUnknownChip = isHistorical && answerHasUnknownValidity(answer);
  const approachLabel = isVectorBaseline(answer.approach)
    ? "向量 RAG 基线"
    : "Wiki 单一事实来源";
  const conflictsWithPositions = (answer.conflicts ?? []).filter((c) => c.positions.length > 0);

  return (
    <section className="card answer-panel" aria-label={title || "回答结果"}>
      <div className="answer-header">
        <div>
          {title && <p className="eyebrow">{title}</p>}
          <div className="answer-title-row">
            <span className="chip chip-primary">{approachLabel}</span>
            <span className={badge.className}>{badge.label}</span>
            <span className={version.className}>{version.label}</span>
            {showHistoricalUnknownChip && (
              <span className="chip chip-warn">效力未知</span>
            )}
          </div>
        </div>

        <div className="answer-provenance" data-testid="answer-index-provenance">
          <span>
            <strong>索引：</strong><code>{answer.index_metadata.index_version || "未记录"}</code>
          </span>
          <span>
            <strong>Wiki 修订：</strong>{" "}
            <code>{answer.index_metadata.wiki_revision || "未记录"}</code>
          </span>
          {answer.index_metadata.ontology_version && (
            <span>
              <strong>本体版本：</strong><code>{answer.index_metadata.ontology_version}</code>
            </span>
          )}
          {answer.model?.model && (
            <span>
              <strong>模型：</strong><code>{answer.model.model}</code>
            </span>
          )}
        </div>
      </div>

      <div className="answer-summary">
        <h3>完整回答</h3>
        <p>{answer.summary || "未返回回答内容。"}</p>
      </div>

      {answer.error && (
        <div className="alert alert-error" role="alert">
          <strong>回答错误：</strong>{answer.error}
        </div>
      )}

      {answer.notices.length > 0 && (
        <div className="notice-stack" aria-label="效力与不确定性提示">
          {answer.notices.map((notice, idx) => (
            <div
              key={`${notice.kind}-${idx}`}
              className={`alert ${notice.kind === "conflict" ? "alert-error" : "alert-warn"}`}
              role="note"
            >
              <strong>{noticeKindLabel(notice.kind)}：</strong>{notice.message}
            </div>
          ))}
        </div>
      )}

      {conflictsWithPositions.length > 0 && (
        <div className="conflicts-block" data-testid="answer-conflicts">
          <h3>冲突来源观点</h3>
          {conflictsWithPositions.map((conflict, idx) => (
            <div key={`${conflict.topic}-${idx}`} className="conflict-card">
              <p className="conflict-heading">
                <strong>{conflict.topic}:</strong> {conflict.description}
              </p>
              <ul className="conflict-positions">
                {conflict.positions.map((pos, posIdx) => (
                  <li key={posIdx} className="conflict-position-item">
                    <div className="conflict-position-meta">
                      <strong>{pos.regulation_name || "来源"}</strong>
                      {pos.provision_number && (
                        <span className="chip chip-primary">{pos.provision_number}</span>
                      )}
                      {pos.effective_date && (
                        <span className="chip chip-neutral">生效日期：{pos.effective_date}</span>
                      )}
                      {safeExternalUrl(pos.source_url) && (
                        <a
                          href={safeExternalUrl(pos.source_url) ?? undefined}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="evidence-link"
                        >
                          官方来源 ↗
                        </a>
                      )}
                    </div>
                    {pos.statement && <p className="conflict-position-text">{pos.statement}</p>}
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      )}

      {answer.case_analysis && (
        <div className="case-analysis-block" data-testid="case-analysis">
          <h3>案例情境分析</h3>
          <div className="case-grid">
            {CASE_SECTIONS.map(({ key, label, highlight }) => {
              const items = answer.case_analysis?.[key] ?? [];
              return (
                <div
                  key={key}
                  className={`case-section ${highlight ? "case-section-verify" : ""}`}
                >
                  <h4>{label}</h4>
                  {items.length === 0 ? (
                    <p className="muted-note">本节暂无记录内容。</p>
                  ) : (
                    <div className="case-section-claims">
                      {items.map((claim, idx) => (
                        <ClaimCard
                          key={claim.claim_id || `${key}-${idx}`}
                          claim={claim}
                          defaultExpanded={false}
                          isHistorical={isHistorical}
                        />
                      ))}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      <div className="claims-block">
        <h3>证据与结论（{answer.claims.length}）</h3>
        {answer.claims.length === 0 ? (
          <p className="muted-note">
            未返回结构化结论。请查看下方的引用来源列表，或检查检索状态。
          </p>
        ) : (
          <div className="claims-list">
            {answer.claims.map((claim, idx) => (
              <ClaimCard
                key={claim.claim_id || idx}
                claim={claim}
                defaultExpanded={idx < 3}
                isHistorical={isHistorical}
              />
            ))}
          </div>
        )}
      </div>

      {answer.citations.length > 0 && (
        <details className="all-citations-details">
          <summary>全部引用来源（{answer.citations.length}）</summary>
          <div className="claim-evidence-list">
            {answer.citations.map((ev, idx) => (
              <EvidenceCard key={ev.evidence_id || ev.chunk_id || idx} evidence={ev} index={idx} />
            ))}
          </div>
        </details>
      )}

      <footer className="retrieval-footer">
        <span>
          <strong>检索通道：</strong>{" "}
          {answer.retrieval.channels_used.length > 0
            ? answer.retrieval.channels_used.join(" → ")
            : "未记录"}
        </span>
        <span>
          <strong>命中：</strong>概念 {answer.retrieval.concept_hits} · 图谱{" "}
          {answer.retrieval.graph_hits} · 混合 {answer.retrieval.hybrid_hits} · 向量{" "}
          {answer.retrieval.vector_hits}
        </span>
        {answer.retrieval.wiki_pages_used && answer.retrieval.wiki_pages_used.length > 0 && (
          <span data-testid="wiki-pages-used">
            <strong>命中的 Wiki 页面：</strong>
            {answer.retrieval.wiki_pages_used.join("、")}
          </span>
        )}
        {typeof answer.retrieval.latency_ms === "number" && (
          <span>
            <strong>耗时：</strong>{Math.round(answer.retrieval.latency_ms)} 毫秒
          </span>
        )}
      </footer>
    </section>
  );
}
