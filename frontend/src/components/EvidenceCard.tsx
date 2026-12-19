import type { EvidenceItem } from "../types";
import { determinationBadgeClass, recordedValidityStatusBadgeClass } from "../validity";
import { safeExternalUrl, validityLabel } from "../display";

const DETERMINATION_LABELS: Record<string, string> = {
  in_force: "现行有效",
  not_in_force: "非现行有效",
  unknown: "未知",
};

function determinationLabel(value?: string | null): string {
  const key = (value ?? "").trim().toLowerCase();
  if (!key) return "未知";
  return DETERMINATION_LABELS[key] ?? value ?? key;
}

interface EvidenceCardProps {
  evidence: EvidenceItem;
  index: number;
}

export function EvidenceCard({ evidence, index }: EvidenceCardProps) {
  const title = evidence.regulation_name || evidence.source_title || evidence.source_id || "未命名来源";
  const officialUrl = safeExternalUrl(evidence.official_url);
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
              效力判定：{determinationLabel(determination)}
            </span>
          )}
          {recordedStatus && (
            <span className={recordedValidityStatusBadgeClass(recordedStatus)}>
              效力状态：{validityLabel(recordedStatus)}
            </span>
          )}
        </div>

        <div className="evidence-links">
          {officialUrl && (
            <a
              href={officialUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="evidence-link"
            >
              官方来源 ↗
            </a>
          )}
          {evidence.wiki_page && (
            <code className="wiki-path-pill" title="知识 Wiki Markdown 页面">
              {evidence.wiki_page}
            </code>
          )}
        </div>
      </div>

      <div className="evidence-meta">
        {evidence.location_text && (
          <span>
            <strong>位置：</strong>{evidence.location_text}
          </span>
        )}
        {evidence.issuing_authority && (
          <span>
            <strong>发布机关：</strong>{evidence.issuing_authority}
          </span>
        )}
        {evidence.validity?.effective_from && (
          <span>
            <strong>生效起始日期：</strong>{evidence.validity.effective_from}
          </span>
        )}
        {evidence.validity?.effective_to && (
          <span>
            <strong>失效日期（不含当日）：</strong>{evidence.validity.effective_to}
          </span>
        )}
        {evidence.validity?.as_of && (
          <span>
            <strong>查询时点：</strong>{evidence.validity.as_of}
          </span>
        )}
        {evidence.retrieval_channel && (
          <span>
            <strong>检索通道：</strong>{evidence.retrieval_channel}
          </span>
        )}
        {evidence.source_id && (
          <span>
            <strong>来源编号：</strong><code>{evidence.source_id}</code>
          </span>
        )}
      </div>

      {evidence.validity?.note && (
        <p className="evidence-validity-note">效力说明：{evidence.validity.note}</p>
      )}

      {evidence.excerpt ? (
        <blockquote className="evidence-excerpt">{evidence.excerpt}</blockquote>
      ) : (
        <p className="muted-note">该引用未返回原文摘录。</p>
      )}
    </article>
  );
}
