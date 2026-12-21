import { FormEvent, useState } from "react";
import type { SyncRunRecord, SystemStatus } from "../types";

interface SyncPanelProps {
  status: SystemStatus | null;
  loading: boolean;
  onRefresh: () => void;
  onRetrySync: () => Promise<void>;
  onRunSync: (revision?: string) => Promise<void>;
}

const SYNC_STATUS_LABELS: Record<string, string> = {
  idle: "空闲",
  running: "运行中",
  succeeded: "成功",
  failed: "失败",
  uninitialized: "未初始化",
  unknown: "未知",
};

function syncStatusLabel(status?: string | null): string {
  const value = (status ?? "").trim().toLowerCase();
  if (!value) return "未知";
  return SYNC_STATUS_LABELS[value] ?? status ?? value;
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
      setActionError(err instanceof Error ? err.message : "重试同步失败。");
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
      setActionError(err instanceof Error ? err.message : "触发同步失败。");
    } finally {
      setBusyAction(null);
    }
  }

  return (
    <div className="panel-stack">
      <section className="card">
        <div className="card-header-row">
          <div>
            <h2>同步知识 Wiki 索引</h2>
            <p className="muted-note">
              Wiki 页面修改提交后，在这里同步图谱与向量索引；同步失败时继续沿用上一版索引。
            </p>
          </div>
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={onRefresh}
            disabled={loading}
          >
            {loading ? "刷新中…" : "刷新状态"}
          </button>
        </div>

        {status && !status.reachable && status.connection_error && (
          <div className="alert alert-error" role="alert">
            <strong>后端无法连接：</strong>{status.connection_error}
          </div>
        )}

        {status?.config_warnings && status.config_warnings.length > 0 && (
          <div className="alert alert-warn" role="note">
            <strong>配置提示：</strong>
            <ul className="compact-list">
              {status.config_warnings.map((w, idx) => (
                <li key={idx}>{w}</li>
              ))}
            </ul>
          </div>
        )}

        <div className="status-cards-grid">
          <div className="stat-box">
            <span className="stat-label">活动索引版本</span>
            <code className="stat-value">{active?.index_version || "未初始化"}</code>
            <span className="stat-sub">
              构建时间：{active?.built_at || "—"}
            </span>
          </div>

          <div className="stat-box">
            <span className="stat-label">活动 Wiki 修订</span>
            <code className="stat-value">
              {active?.wiki_revision || sync?.active_revision || "—"}
            </code>
            <span className="stat-sub">
              本体版本：{active?.ontology_version || "—"}
            </span>
          </div>

          <div className="stat-box">
            <span className="stat-label">投影存储</span>
            <div className="stat-value-text">
              图存储：<code>{active?.graph_store || "—"}</code> · 向量存储：{" "}
              <code>{active?.vector_store || "—"}</code>
            </div>
            <span className="stat-sub">
              来源文档：{active?.document_count ?? "—"} · Wiki 页面：{" "}
              {active?.wiki_page_count ?? "—"}
            </span>
          </div>

          <div className="stat-box">
            <span className="stat-label">最近同步状态</span>
            <div>
              <span className={syncBadgeClass(sync?.status ?? "unknown", hasActiveIndex)}>
                {syncStatusLabel(sync?.status)}
              </span>
            </div>
            <span className="stat-sub">
              目标修订：<code>{sync?.target_revision || "—"}</code>
            </span>
          </div>
        </div>

        {sync?.status === "failed" && (
          <div className="alert alert-error" role="alert" data-testid="sync-failure-alert">
            <div className="alert-row">
              <div>
                <strong>
                  同步修订 <code>{sync.target_revision || "未知"}</code> 失败：
                </strong>{" "}
                {sync.error_summary || "后端未记录错误摘要。"}
                {previousIndexActive ? (
                  <div className="cell-sub">
                    上一版完整索引（
                    <code>{active?.index_version || active?.wiki_revision || sync.active_revision}</code>
                    ）继续生效并可正常查询。
                  </div>
                ) : (
                  <div className="cell-sub">
                    当前没有可用的上一版活动索引；需成功同步后才能进行查询。
                  </div>
                )}
              </div>
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={handleRetry}
                disabled={busyAction !== null}
              >
                {busyAction === "retry" ? "正在重试…" : "重试失败的同步"}
              </button>
            </div>
          </div>
        )}

        <form onSubmit={handleRun} className="inline-form">
          <label className="field inline-grow">
            <span className="field-label">为已合并的 Git 修订触发本地同步</span>
            <input
              type="text"
              value={revisionInput}
              onChange={(e) => setRevisionInput(e.target.value)}
              placeholder="留空表示 HEAD，或输入已合并的提交 SHA（例如 f3ffb4d）"
              disabled={busyAction !== null}
            />
          </label>
          <button type="submit" className="btn btn-secondary" disabled={busyAction !== null}>
            {busyAction === "run" ? "正在执行同步…" : "执行同步"}
          </button>
        </form>

        {actionError && (
          <div className="alert alert-error" role="alert">
            <strong>同步命令错误：</strong>{actionError}
          </div>
        )}
      </section>

      <section className="card">
        <h3>同步运行历史</h3>
        {!status || status.sync_history.length === 0 ? (
          <p className="muted-note">后端尚未报告任何同步运行记录。</p>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>目标修订</th>
                  <th>状态</th>
                  <th>开始时间</th>
                  <th>结束时间</th>
                  <th>错误 / 备注</th>
                </tr>
              </thead>
              <tbody>
                {status.sync_history.map((run, idx) => (
                  <tr key={run.run_id || `${run.target_revision}-${idx}`}>
                    <td>
                      <code>{run.target_revision || "—"}</code>
                    </td>
                    <td>
                      <span className={syncBadgeClass(run.status)}>{syncStatusLabel(run.status)}</span>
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
