import type { SystemStatus } from "../types";

interface StatusBarProps {
  status: SystemStatus | null;
  loading: boolean;
  onRefresh: () => void;
  onOpenSyncTab: () => void;
}

function formatShortRev(rev?: string | null): string {
  if (!rev) return "not indexed";
  return rev.length > 10 ? rev.slice(0, 10) : rev;
}

export function StatusBar({ status, loading, onRefresh, onOpenSyncTab }: StatusBarProps) {
  const reachable = status?.reachable ?? false;
  const syncStatus = status?.sync.status ?? "unknown";
  const indexVersion = status?.active_index.index_version ?? "—";
  const wikiRev = formatShortRev(status?.active_index.wiki_revision ?? status?.sync.active_revision);
  const ontologyVer = status?.active_index.ontology_version;
  const docCount = status?.active_index.document_count;
  const hasActiveIndex = Boolean(
    status?.active_index.index_version ||
      status?.active_index.wiki_revision ||
      status?.sync.active_revision,
  );
  const previousIndexActive = hasActiveIndex && status?.sync.previous_index_preserved !== false;

  const badgeClass =
    !status && loading
      ? "badge badge-info"
      : !reachable
        ? "badge badge-error"
        : syncStatus === "failed"
          ? previousIndexActive
            ? "badge badge-warn"
            : "badge badge-error"
          : syncStatus === "running"
            ? "badge badge-info"
            : syncStatus === "uninitialized" ||
                syncStatus === "unknown" ||
                (syncStatus === "idle" && !hasActiveIndex)
              ? "badge badge-warn"
              : "badge badge-ok";

  const statusLabel =
    !status && loading
      ? "Checking status…"
      : !reachable
        ? "Backend offline"
        : syncStatus === "failed"
          ? previousIndexActive
            ? "Sync failed (previous index active)"
            : "Sync failed (no active index)"
          : syncStatus === "running"
            ? "Syncing index…"
            : syncStatus === "uninitialized" || (syncStatus === "idle" && !hasActiveIndex)
              ? "Index uninitialized"
              : syncStatus === "unknown"
                ? "Index status unknown"
                : "Index ready";

  return (
    <header className="topbar">
      <div className="brand">
        <img src="/icon.svg" alt="" className="brand-icon" />
        <div>
          <h1>Ontology-Backed Knowledge Wiki</h1>
          <p className="brand-subtitle">
            Local POC · Git Markdown SSOT · Claim-Level Legal &amp; Procedural Evidence
          </p>
        </div>
      </div>

      <div className="status-strip" aria-label="Index and sync status">
        <button
          type="button"
          className={badgeClass}
          onClick={onOpenSyncTab}
          title="View sync details and history"
        >
          <span className="status-dot" aria-hidden="true" />
          {statusLabel}
        </button>

        <div className="meta-pill" title="Active index version">
          <span className="meta-label">Index</span>
          <code>{indexVersion}</code>
        </div>

        <div className="meta-pill" title="Active Wiki Git revision">
          <span className="meta-label">Wiki Rev</span>
          <code>{wikiRev}</code>
        </div>

        {ontologyVer && (
          <div className="meta-pill" title="Ontology schema version">
            <span className="meta-label">Ontology</span>
            <code>{ontologyVer}</code>
          </div>
        )}

        {typeof docCount === "number" && (
          <div className="meta-pill" title="Indexed source documents">
            <span className="meta-label">Sources</span>
            <code>{docCount}</code>
          </div>
        )}

        <button
          type="button"
          className="btn btn-ghost btn-sm"
          onClick={onRefresh}
          disabled={loading}
          aria-label="Refresh system status"
        >
          {loading ? "Refreshing…" : "Refresh"}
        </button>
      </div>
    </header>
  );
}
