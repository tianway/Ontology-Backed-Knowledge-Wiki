import { useState } from "react";
import type { AnswerClaim, AnswerResponse, CaseAnalysis } from "../types";
import {
  isInactiveValidityStatus,
  isUnknownValidityStatus,
  recordedValidityStatusBadgeClass,
} from "../validity";
import { EvidenceCard } from "./EvidenceCard";

interface AnswerViewProps {
  answer: AnswerResponse;
  title?: string;
}

const CASE_SECTIONS: Array<{ key: keyof CaseAnalysis; label: string; highlight?: boolean }> = [
  { key: "applicable_basis", label: "Applicable Legal Basis" },
  { key: "key_facts", label: "Key Facts" },
  { key: "facts_to_verify", label: "Facts Requiring Verification", highlight: true },
  { key: "procedure_requirements", label: "Procedure Requirements" },
  { key: "available_courses_of_action", label: "Available Courses of Action" },
  { key: "concrete_steps", label: "Concrete Steps" },
];

function statusBadge(status: AnswerResponse["status"]): { label: string; className: string } {
  switch (status) {
    case "answered":
      return { label: "Supported", className: "chip chip-ok" };
    case "answered_with_caveats":
      return { label: "Answered with caveats", className: "chip chip-warn" };
    case "conflict":
      return { label: "Source conflict detected", className: "chip chip-danger" };
    case "insufficient_evidence":
      return { label: "Insufficient evidence", className: "chip chip-warn" };
    case "error":
      return { label: "Error", className: "chip chip-danger" };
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

function versionBadge(answer: AnswerResponse): { label: string; className: string } {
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
        label: displayDate ? `Historical as of ${displayDate}` : "Historical version query",
        className: "chip chip-danger",
      };
    }
    const isDegraded =
      answer.status === "insufficient_evidence" ||
      answer.status === "answered_with_caveats" ||
      hasUnknownValidity;
    return {
      label: displayDate ? `Historical as of ${displayDate}` : "Historical version query",
      className: isDegraded ? "chip chip-warn" : "chip chip-neutral",
    };
  }
  if (answer.status === "error") {
    return { label: "Validity unavailable", className: "chip chip-danger" };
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
    return { label: "Validity unverified", className: "chip chip-warn" };
  }
  if (answer.status === "conflict" || answer.validity_notice === "conflict") {
    return { label: "Conflicting legal basis", className: "chip chip-danger" };
  }
  if (hasUnknownValidity) {
    return {
      label: displayDate ? `Validity unknown (${displayDate})` : "Validity unknown",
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
    return { label: "Contains non-effective basis", className: "chip chip-danger" };
  }
  return {
    label: displayDate
      ? `Current effective (${displayDate})`
      : "Current effective version",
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
      className={`claim-card ${!isSupported || isConflict || isNotInForce ? "claim-unsupported" : ""} ${claim.requires_verification ? "claim-verify" : ""}`}
      data-testid="answer-claim"
    >
      <div className="claim-header">
        <div className="claim-badges">
          <span className="claim-id">{claim.claim_id}</span>
          {claim.section && <span className="chip chip-neutral">{claim.section}</span>}
          {isConflict ? (
            <span className="chip chip-danger">
              {hasEvidence ? `Conflict (${claim.evidence.length})` : "Conflict (no evidence)"}
            </span>
          ) : !isSupported ? (
            claim.requires_verification ? (
              <>
                <span className="chip chip-warn">Requires verification</span>
                <span className="chip chip-neutral">
                  {hasEvidence ? `Context only (${claim.evidence.length})` : "No evidence"}
                </span>
              </>
            ) : (
              <span className="chip chip-danger">Unsupported / gap</span>
            )
          ) : isNotInForce ? (
            <span className="chip chip-danger">Not in force ({claim.evidence.length})</span>
          ) : isUnknownValidity ? (
            <span className="chip chip-warn">Unknown validity ({claim.evidence.length})</span>
          ) : claim.requires_verification || confidence === "partial" ? (
            <span className="chip chip-warn">Partial / verify ({claim.evidence.length})</span>
          ) : (
            <span className="chip chip-ok">Evidenced ({claim.evidence.length})</span>
          )}
          {isConflict && claim.requires_verification && (
            <span className="chip chip-warn">Verify fact</span>
          )}
          {showValidityChip && claim.validity_status && (
            <span className={recordedValidityStatusBadgeClass(claim.validity_status)}>
              Validity: {claim.validity_status}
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
            {expanded ? "Hide evidence" : `Show evidence (${claim.evidence.length})`}
          </button>
        )}
      </div>

      <p className="claim-text">{claim.text}</p>

      {!hasEvidence && claim.requires_verification && (
        <p className="claim-verify-note">
          Requires factual verification against original materials; no source citation attached.
        </p>
      )}

      {!hasEvidence && !claim.requires_verification && (
        <p className="claim-warning">
          No direct source citation attached to this claim. Treat as unverified until matched to original text.
        </p>
      )}

      {hasEvidence && !isSupported && !claim.requires_verification && (
        <p className="claim-warning">
          Attached item(s) do not provide traceable primary-source support for this claim. Treat as unverified until matched to an original legal provision.
        </p>
      )}

      {isSupported && isNotInForce && (
        <p className="claim-warning">
          Cited legal provision is not in force for the requested date. Verify current applicable provisions before relying on this claim.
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
    ? "Vector RAG Baseline"
    : "Wiki-as-SSOT";
  const conflictsWithPositions = (answer.conflicts ?? []).filter((c) => c.positions.length > 0);

  return (
    <section className="card answer-panel" aria-label={title || "Answer result"}>
      <div className="answer-header">
        <div>
          {title && <p className="eyebrow">{title}</p>}
          <div className="answer-title-row">
            <span className="chip chip-primary">{approachLabel}</span>
            <span className={badge.className}>{badge.label}</span>
            <span className={version.className}>{version.label}</span>
            {showHistoricalUnknownChip && (
              <span className="chip chip-warn">Validity unknown</span>
            )}
          </div>
        </div>

        <div className="answer-provenance" data-testid="answer-index-provenance">
          <span>
            <strong>Index:</strong> <code>{answer.index_metadata.index_version || "unrecorded"}</code>
          </span>
          <span>
            <strong>Wiki Rev:</strong>{" "}
            <code>{answer.index_metadata.wiki_revision || "unrecorded"}</code>
          </span>
          {answer.index_metadata.ontology_version && (
            <span>
              <strong>Ontology:</strong> <code>{answer.index_metadata.ontology_version}</code>
            </span>
          )}
          {answer.model?.model && (
            <span>
              <strong>Model:</strong> <code>{answer.model.model}</code>
            </span>
          )}
        </div>
      </div>

      {answer.error && (
        <div className="alert alert-error" role="alert">
          <strong>Answer error:</strong> {answer.error}
        </div>
      )}

      {answer.notices.length > 0 && (
        <div className="notice-stack" aria-label="Validity and uncertainty notices">
          {answer.notices.map((notice, idx) => (
            <div
              key={`${notice.kind}-${idx}`}
              className={`alert ${notice.kind === "conflict" ? "alert-error" : "alert-warn"}`}
              role="note"
            >
              <strong>{notice.kind.replace(/_/g, " ").toUpperCase()}:</strong> {notice.message}
            </div>
          ))}
        </div>
      )}

      {conflictsWithPositions.length > 0 && (
        <div className="conflicts-block" data-testid="answer-conflicts">
          <h3>Conflicting Source Positions</h3>
          {conflictsWithPositions.map((conflict, idx) => (
            <div key={`${conflict.topic}-${idx}`} className="conflict-card">
              <p className="conflict-heading">
                <strong>{conflict.topic}:</strong> {conflict.description}
              </p>
              <ul className="conflict-positions">
                {conflict.positions.map((pos, posIdx) => (
                  <li key={posIdx} className="conflict-position-item">
                    <div className="conflict-position-meta">
                      <strong>{pos.regulation_name || "Source"}</strong>
                      {pos.provision_number && (
                        <span className="chip chip-primary">{pos.provision_number}</span>
                      )}
                      {pos.effective_date && (
                        <span className="chip chip-neutral">Effective {pos.effective_date}</span>
                      )}
                      {pos.source_url && (
                        <a
                          href={pos.source_url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="evidence-link"
                        >
                          Official source ↗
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

      <div className="answer-summary">
        <h3>Summary</h3>
        <p>{answer.summary || "No summary text returned."}</p>
      </div>

      {answer.case_analysis && (
        <div className="case-analysis-block" data-testid="case-analysis">
          <h3>Case Scenario Analysis</h3>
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
                    <p className="muted-note">No items recorded for this section.</p>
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
        <h3>Claim-Level Evidence ({answer.claims.length})</h3>
        {answer.claims.length === 0 ? (
          <p className="muted-note">
            No structured claims were returned. Inspect the citations list below or check retrieval status.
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
          <summary>All cited sources ({answer.citations.length})</summary>
          <div className="claim-evidence-list">
            {answer.citations.map((ev, idx) => (
              <EvidenceCard key={ev.evidence_id || ev.chunk_id || idx} evidence={ev} index={idx} />
            ))}
          </div>
        </details>
      )}

      <footer className="retrieval-footer">
        <span>
          <strong>Channels:</strong>{" "}
          {answer.retrieval.channels_used.length > 0
            ? answer.retrieval.channels_used.join(" → ")
            : "none recorded"}
        </span>
        <span>
          <strong>Hits:</strong> concept {answer.retrieval.concept_hits} · graph{" "}
          {answer.retrieval.graph_hits} · hybrid {answer.retrieval.hybrid_hits} · vector{" "}
          {answer.retrieval.vector_hits}
        </span>
        {typeof answer.retrieval.latency_ms === "number" && (
          <span>
            <strong>Latency:</strong> {Math.round(answer.retrieval.latency_ms)} ms
          </span>
        )}
      </footer>
    </section>
  );
}
