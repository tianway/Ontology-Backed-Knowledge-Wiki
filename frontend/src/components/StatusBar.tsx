import type { SystemStatus } from "../types";

interface StatusBarProps {
  status: SystemStatus | null;
  scenarioOntologyVersion?: string | null;
  loading: boolean;
  onRefresh: () => void;
  onOpenSyncTab: () => void;
}

function formatShortRev(rev?: string | null): string {
  if (!rev) return "尚未索引";
  return rev.length > 10 ? rev.slice(0, 10) : rev;
}

export function StatusBar({
  status,
  scenarioOntologyVersion,
  loading,
  onRefresh,
  onOpenSyncTab,
}: StatusBarProps) {
  const reachable = status?.reachable ?? false;
  const syncStatus = status?.sync.status ?? "unknown";
  const indexVersion = status?.active_index.index_version ?? "—";
  const wikiRev = formatShortRev(status?.active_index.wiki_revision ?? status?.sync.active_revision);
  const coreOntologyVersion = status?.active_index.ontology_version;
  const activeScenarioVersion = scenarioOntologyVersion?.trim() || null;
  const ontologyVer = activeScenarioVersion ?? coreOntologyVersion;
  const ontologyLabel = activeScenarioVersion ? "场景本体" : "核心本体";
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
      ? "正在检查状态…"
      : !reachable
        ? "后端离线"
        : syncStatus === "failed"
          ? previousIndexActive
            ? "同步失败（沿用上一版索引）"
            : "同步失败（无活动索引）"
          : syncStatus === "running"
            ? "正在同步索引…"
            : syncStatus === "uninitialized" || (syncStatus === "idle" && !hasActiveIndex)
              ? "索引未初始化"
              : syncStatus === "unknown"
                ? "索引状态未知"
                : "索引就绪";

  return (
    <>
      <header className="topbar">
        <div className="brand">
          <img src="/icon.svg" alt="" className="brand-icon" />
          <div>
            <h1>本体驱动知识 Wiki</h1>
            <p className="brand-en">本体驱动的知识库</p>
          </div>
        </div>

        <div className="status-strip" aria-label="索引与同步状态">
          <button
            type="button"
            className={badgeClass}
            onClick={onOpenSyncTab}
            title="查看同步详情与历史记录"
          >
            <span className="status-dot" aria-hidden="true" />
            {statusLabel}
          </button>

          <div className="meta-pill" title="活动索引版本">
            <span className="meta-label">索引</span>
            <code>{indexVersion}</code>
          </div>

          <div className="meta-pill" title="活动 Wiki Git 修订">
            <span className="meta-label">Wiki 修订</span>
            <code>{wikiRev}</code>
          </div>

          {ontologyVer && (
            <div
              className="meta-pill"
              title={
                activeScenarioVersion
                  ? `当前生效场景本体 v${activeScenarioVersion}（核心结构 v${coreOntologyVersion ?? "未知"}）`
                  : "当前核心本体结构版本"
              }
              data-testid="ontology-version-pill"
            >
              <span className="meta-label">{ontologyLabel}</span>
              <code>{ontologyVer}</code>
            </div>
          )}

          {typeof docCount === "number" && (
            <div className="meta-pill" title="已索引来源文档数">
              <span className="meta-label">来源</span>
              <code>{docCount}</code>
            </div>
          )}

          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={onRefresh}
            disabled={loading}
            aria-label="刷新系统状态"
          >
            {loading ? "刷新中…" : "刷新"}
          </button>
        </div>
      </header>

      <section
        className="product-value-strip"
        aria-label="本体驱动知识 Wiki 的特点"
        data-testid="product-value-strip"
      >
        <div className="product-value-item">
          <strong>本体建模</strong>
          <span>实体、属性与关系显式呈现</span>
        </div>
        <div className="product-value-item">
          <strong>知识治理</strong>
          <span>Wiki 可编辑，审核后版本生效</span>
        </div>
        <div className="product-value-item">
          <strong>证据检索</strong>
          <span>图谱与向量协同，结论可追溯</span>
        </div>
        <div className="product-value-item">
          <strong>效果对比</strong>
          <span>同题并排对照传统向量 RAG</span>
        </div>
      </section>
    </>
  );
}
