import { FormEvent, useState } from "react";
import type { SyncRunRecord, SystemStatus } from "../types";

interface SyncPanelProps {
  status: SystemStatus | null;
  loading: boolean;
  onRefresh: () => void;
  onRetrySync: () => Promise<void>;
  onRunSync: (revision?: string) => Promise<void>;
}

function syncBadgeClass(status: SyncRunRecord["status"], hasActiveIndex = true): string {
  switch (status) {
    case "succeeded":
      return "chip chip-ok";
    case "idle":
      return hasActiveIndex ? "chip chip-ok" : "chip chip-warn";
    case "running":
      return "chip chip-primary";
    case "failed":
      return "chip chip-danger";
    default:
      return "chip chip-warn";
  }
}

export function SyncPanel({
  status,
  loading,
  onRefresh,
  onRetrySync,
  onRunSync,
}: SyncPanelProps) {
  const [revisionInput, setRevisionInput] = useState("");
  const [busyAction, setBusyAction] = useState<"retry" | "run" | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const sync = status?.sync;
  const active = status?.active_index;
  const hasActiveIndex = Boolean(
    active?.index_version || active?.wiki_revision || sync?.active_revision,
  );
  const previousIndexActive = hasActiveIndex && sync?.previous_index_preserved !== false;

  async function handleRetry() {
    setActionError(null);
    setBusyAction("retry");
    try {
      await onRetrySync();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Sync retry failed.");
    } finally {
      setBusyAction(null);
    }
  }

  async function handleRun(event: FormEvent) {
    event.preventDefault();
    setActionError(null);
    setBusyAction("run");
    try {
      await onRunSync(revisionInput.trim() || undefined);
      setRevisionInput("");
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Sync trigger failed.");
    } finally {
      setBusyAction(null);
    }
  }

  return (
    <div className="panel-stack">
      <section className="card">
        <div className="card-header-row">
          <div>
            <h2>Git-Triggered Index Synchronization</h2>
            <p className="muted-note">
              Derived graph and vector projections publish atomically only after both succeed.
              Wiki editing remains in Git Markdown pull requests; failed syncs keep the previous
              complete index active.
            </p>
          </div>
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={onRefresh}
            disabled={loading}
          >
            {loading ? "Refreshing…" : "Refresh status"}
          </button>
        </div>

        {status && !status.reachable && status.connection_error && (
          <div className="alert alert-error" role="alert">
            <strong>Backend unreachable:</strong> {status.connection_error}
          </div>
        )}

        {status?.config_warnings && status.config_warnings.length > 0 && (
          <div className="alert alert-warn" role="note">
            <strong>Configuration notices:</strong>
            <ul className="compact-list">
              {status.config_warnings.map((w, idx) => (
                <li key={idx}>{w}</li>
              ))}
            </ul>
          </div>
        )}

        <div className="status-cards-grid">
          <div className="stat-box">
            <span className="stat-label">Active Index Version</span>
            <code className="stat-value">{active?.index_version || "uninitialized"}</code>
            <span className="stat-sub">
              Built: {active?.built_at || "—"}
            </span>
          </div>

          <div className="stat-box">
            <span className="stat-label">Active Wiki Revision</span>
            <code className="stat-value">
              {active?.wiki_revision || sync?.active_revision || "—"}
            </code>
            <span className="stat-sub">
              Ontology: {active?.ontology_version || "—"}
            </span>
          </div>

          <div className="stat-box">
            <span className="stat-label">Projection Stores</span>
            <div className="stat-value-text">
              Graph: <code>{active?.graph_store || "—"}</code> · Vector:{" "}
              <code>{active?.vector_store || "—"}</code>
            </div>
            <span className="stat-sub">
              Sources: {active?.document_count ?? "—"} · Wiki pages:{" "}
              {active?.wiki_page_count ?? "—"}
            </span>
          </div>

          <div className="stat-box">
            <span className="stat-label">Last Sync State</span>
            <div>
              <span className={syncBadgeClass(sync?.status ?? "unknown", hasActiveIndex)}>
                {sync?.status ?? "unknown"}
              </span>
            </div>
            <span className="stat-sub">
              Target rev: <code>{sync?.target_revision || "—"}</code>
            </span>
          </div>
        </div>

        {sync?.status === "failed" && (
          <div className="alert alert-error" role="alert" data-testid="sync-failure-alert">
            <div className="alert-row">
              <div>
                <strong>
                  Sync failed for revision <code>{sync.target_revision || "unknown"}</code>:
                </strong>{" "}
                {sync.error_summary || "No error summary recorded by backend."}
                {previousIndexActive ? (
                  <div className="cell-sub">
                    Previous complete index (
                    <code>{active?.index_version || active?.wiki_revision || sync.active_revision}</code>
                    ) remains active for queries.
                  </div>
                ) : (
                  <div className="cell-sub">
                    No previous active index is available; queries require a successful sync.
                  </div>
                )}
              </div>
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={handleRetry}
                disabled={busyAction !== null}
              >
                {busyAction === "retry" ? "Retrying…" : "Retry Failed Sync"}
              </button>
            </div>
          </div>
        )}

        <form onSubmit={handleRun} className="inline-form">
          <label className="field inline-grow">
            <span className="field-label">Trigger local sync for merged Git revision</span>
            <input
              type="text"
              value={revisionInput}
              onChange={(e) => setRevisionInput(e.target.value)}
              placeholder="Leave blank for HEAD, or enter a merged commit SHA (e.g. f3ffb4d)"
              disabled={busyAction !== null}
            />
          </label>
          <button type="submit" className="btn btn-secondary" disabled={busyAction !== null}>
            {busyAction === "run" ? "Running sync…" : "Run Sync"}
          </button>
        </form>

        {actionError && (
          <div className="alert alert-error" role="alert">
            <strong>Sync command error:</strong> {actionError}
          </div>
        )}
      </section>

      <section className="card">
        <h3>Sync Run History</h3>
        {!status || status.sync_history.length === 0 ? (
          <p className="muted-note">No sync runs reported yet by the backend.</p>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Target Revision</th>
                  <th>Status</th>
                  <th>Started</th>
                  <th>Finished</th>
                  <th>Error / Notes</th>
                </tr>
              </thead>
              <tbody>
                {status.sync_history.map((run, idx) => (
                  <tr key={run.run_id || `${run.target_revision}-${idx}`}>
                    <td>
                      <code>{run.target_revision || "—"}</code>
                    </td>
                    <td>
                      <span className={syncBadgeClass(run.status)}>{run.status}</span>
                    </td>
                    <td>{run.started_at || "—"}</td>
                    <td>{run.finished_at || "—"}</td>
                    <td>{run.error_summary || "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
