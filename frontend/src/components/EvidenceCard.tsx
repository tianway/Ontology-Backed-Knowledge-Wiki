import type { EvidenceItem } from "../types";
import { determinationBadgeClass, recordedValidityStatusBadgeClass } from "../validity";

interface EvidenceCardProps {
  evidence: EvidenceItem;
  index: number;
}

export function EvidenceCard({ evidence, index }: EvidenceCardProps) {
  const title = evidence.regulation_name || evidence.source_title || evidence.source_id || "Unnamed source";
  const determination = evidence.validity?.determination;
  const recordedStatus = evidence.validity?.status;

  return (
    <article className="evidence-card" data-testid="evidence-card">
      <div className="evidence-header">
        <div className="evidence-title-row">
          <span className="evidence-index">[{index + 1}]</span>
          <strong className="evidence-title">{title}</strong>
          {evidence.provision_number && (
            <span className="chip chip-primary">{evidence.provision_number}</span>
          )}
          {determination && (
            <span className={determinationBadgeClass(determination)}>
              Determination: {determination}
            </span>
          )}
          {recordedStatus && (
            <span className={recordedValidityStatusBadgeClass(recordedStatus)}>
              Status: {recordedStatus}
            </span>
          )}
        </div>

        <div className="evidence-links">
          {evidence.official_url && (
            <a
              href={evidence.official_url}
              target="_blank"
              rel="noopener noreferrer"
              className="evidence-link"
            >
              Official source ↗
            </a>
          )}
          {evidence.wiki_page && (
            <code className="wiki-path-pill" title="Git Markdown Wiki page">
              {evidence.wiki_page}
            </code>
          )}
        </div>
      </div>

      <div className="evidence-meta">
        {evidence.location_text && (
          <span>
            <strong>Location:</strong> {evidence.location_text}
          </span>
        )}
        {evidence.issuing_authority && (
          <span>
            <strong>Authority:</strong> {evidence.issuing_authority}
          </span>
        )}
        {evidence.validity?.effective_from && (
          <span>
            <strong>Effective from:</strong> {evidence.validity.effective_from}
          </span>
        )}
        {evidence.validity?.effective_to && (
          <span>
            <strong>Effective to (exclusive):</strong> {evidence.validity.effective_to}
          </span>
        )}
        {evidence.validity?.as_of && (
          <span>
            <strong>As of:</strong> {evidence.validity.as_of}
          </span>
        )}
        {evidence.retrieval_channel && (
          <span>
            <strong>Channel:</strong> {evidence.retrieval_channel}
          </span>
        )}
        {evidence.source_id && (
          <span>
            <strong>Source ID:</strong> <code>{evidence.source_id}</code>
          </span>
        )}
      </div>

      {evidence.validity?.note && (
        <p className="evidence-validity-note">Validity note: {evidence.validity.note}</p>
      )}

      {evidence.excerpt ? (
        <blockquote className="evidence-excerpt">{evidence.excerpt}</blockquote>
      ) : (
        <p className="muted-note">No verbatim excerpt returned for this citation.</p>
      )}
    </article>
  );
}
