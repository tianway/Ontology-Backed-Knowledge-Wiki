import { useCallback, useEffect, useState, type FormEvent } from "react";
import { ApiClientError, defaultApiClient, errorMessage, type KnowledgeApi } from "./api";
import { AuthGate } from "./components/AuthGate";
import { CandidatesPanel } from "./components/CandidatesPanel";
import { DocumentsPanel } from "./components/DocumentsPanel";
import { OntologyPanel } from "./components/OntologyPanel";
import { PublishPanel } from "./components/PublishPanel";
import { QueryPanel } from "./components/QueryPanel";
import { WikiPanel } from "./components/WikiPanel";
import type { KbDetail, StatusResponse } from "./types";

type TabId = "overview" | "documents" | "ontology" | "candidates" | "wiki" | "publish" | "query";

const TABS: Array<{ id: TabId; label: string }> = [
  { id: "overview", label: "概览" },
  { id: "documents", label: "资料" },
  { id: "ontology", label: "本体" },
  { id: "candidates", label: "候选审核" },
  { id: "wiki", label: "Wiki" },
  { id: "publish", label: "发布与回滚" },
  { id: "query", label: "问答" },
];

const STATE_LABELS: Record<string, string> = {
  uninitialized: "未初始化",
  published: "已发布",
  building: "构建中",
  failed: "构建失败",
};

const ROLE_LABELS: Record<string, string> = {
  owner: "所有者",
  editor: "编辑者",
  reviewer: "审核者",
  reader: "读者",
};

function stateLabel(state?: string): string {
  if (!state) return "未知";
  return STATE_LABELS[state] ?? state;
}

function roleLabel(role?: string): string {
  if (!role) return "";
  return ROLE_LABELS[role] ?? role;
}

interface AppProps {
  apiClient?: KnowledgeApi;
}

function OverviewPanel({ detail }: { detail: KbDetail }) {
  const types = detail.draft.ontology?.types?.length ?? 0;
  const relations = detail.draft.ontology?.relations?.length ?? 0;
  return (
    <section className="panel" aria-label="概览">
      <div className="panel-heading">
        <div>
          <h2>概览</h2>
          <p className="muted">查看当前知识库草稿、本体与活动版本的概况。</p>
        </div>
      </div>
      <div className="stat-grid">
        <div className="stat-card"><span>已导入资料</span><strong>{detail.draft.documents.length}</strong></div>
        <div className="stat-card"><span>实体类型</span><strong>{types}</strong></div>
        <div className="stat-card"><span>关系定义</span><strong>{relations}</strong></div>
        <div className="stat-card"><span>草稿实体</span><strong>{detail.draft.graph.entities.length}</strong></div>
        <div className="stat-card"><span>草稿关系</span><strong>{detail.draft.graph.relations.length}</strong></div>
        <div className="stat-card"><span>Wiki 页面</span><strong>{detail.draft.pages.length}</strong></div>
        <div className="stat-card"><span>本体版本</span><strong>{detail.draft.ontology_version ? "已审核" : "未审核"}</strong></div>
        <div className="stat-card"><span>发布版本</span><strong>{detail.versions.length}</strong></div>
      </div>
      <div className="hint-box">
        <strong>使用流程</strong>
        <ol>
          <li>在“资料”中上传自有文档并查看解析状态。</li>
          <li>在“本体”中定义类型、属性与关系，保存草稿并审核生成版本。</li>
          <li>在“候选审核”中逐项确认实体与关系候选。</li>
          <li>在“Wiki”中维护带来源引用的知识页面。</li>
          <li>在“发布与回滚”中发布草稿，必要时回滚到历史版本。</li>
          <li>在“问答”中提问，并从回答引用定位到资料版本与字符区间。</li>
        </ol>
      </div>
    </section>
  );
}

export function App({ apiClient = defaultApiClient }: AppProps) {
  const [token, setToken] = useState(() => apiClient.getToken());
  const [status, setStatus] = useState<StatusResponse | null>(null);
  const [statusLoading, setStatusLoading] = useState(false);
  const [statusError, setStatusError] = useState<string | null>(null);

  const [selectedKbId, setSelectedKbId] = useState<string | null>(null);
  const [detail, setDetail] = useState<KbDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState<string | null>(null);
  const [tab, setTab] = useState<TabId>("overview");

  const [newKbName, setNewKbName] = useState("");
  const [creatingKb, setCreatingKb] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);
  const [showCreate, setShowCreate] = useState(false);

  const handleUnauthorized = useCallback(() => {
    apiClient.setToken("");
    setToken("");
    setStatus(null);
    setDetail(null);
    setSelectedKbId(null);
  }, [apiClient]);

  const refreshStatus = useCallback(async () => {
    setStatusLoading(true);
    setStatusError(null);
    try {
      const next = await apiClient.getStatus();
      setStatus(next);
      setSelectedKbId((prev) =>
        prev && next.libraries.some((library) => library.id === prev)
          ? prev
          : next.libraries[0]?.id ?? null,
      );
    } catch (err) {
      if (err instanceof ApiClientError && err.status === 401) {
        handleUnauthorized();
        return;
      }
      setStatusError(errorMessage(err));
    } finally {
      setStatusLoading(false);
    }
  }, [apiClient, handleUnauthorized]);

  const loadKb = useCallback(
    async (kbId: string | null) => {
      if (!kbId) {
        setDetail(null);
        return;
      }
      setDetailLoading(true);
      setDetailError(null);
      try {
        const next = await apiClient.getKb(kbId);
        setDetail(next);
      } catch (err) {
        if (err instanceof ApiClientError && err.status === 401) {
          handleUnauthorized();
          return;
        }
        setDetailError(errorMessage(err));
      } finally {
        setDetailLoading(false);
      }
    },
    [apiClient, handleUnauthorized],
  );

  useEffect(() => {
    if (token) void refreshStatus();
  }, [token, refreshStatus]);

  useEffect(() => {
    void loadKb(selectedKbId);
  }, [selectedKbId, loadKb]);

  const handleChanged = useCallback(async () => {
    if (selectedKbId) await loadKb(selectedKbId);
    await refreshStatus();
  }, [selectedKbId, loadKb, refreshStatus]);

  async function handleCreateKb(event: FormEvent) {
    event.preventDefault();
    const name = newKbName.trim();
    if (!name) {
      setCreateError("请输入知识库名称。");
      return;
    }
    setCreatingKb(true);
    setCreateError(null);
    try {
      const created = await apiClient.createKb(name);
      setNewKbName("");
      setShowCreate(false);
      await refreshStatus();
      setSelectedKbId(created.id);
      setTab("overview");
    } catch (err) {
      setCreateError(errorMessage(err));
    } finally {
      setCreatingKb(false);
    }
  }

  function handleAuthenticated(value: string) {
    apiClient.setToken(value);
    setToken(value);
    setStatusError(null);
  }

  function handleSwitchToken() {
    apiClient.setToken("");
    setToken("");
    setStatus(null);
    setStatusError(null);
    setDetail(null);
    setDetailError(null);
    setSelectedKbId(null);
    setTab("overview");
  }

  if (!token) {
    return <AuthGate onAuthenticated={handleAuthenticated} />;
  }

  const libraries = status?.libraries ?? [];

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">KB</span>
          <div>
            <h1>知识工作台</h1>
            <p>按知识库管理资料、本体、候选、Wiki 与发布版本</p>
          </div>
        </div>
        <div className="header-actions">
          {status ? <span className="badge">服务状态：{stateLabel(status.state)}</span> : null}
          <button
            type="button"
            className="ghost small"
            onClick={() => void refreshStatus()}
            disabled={statusLoading}
          >
            {statusLoading ? "刷新中…" : "刷新状态"}
          </button>
          <button type="button" className="ghost small" onClick={handleSwitchToken}>
            更换令牌
          </button>
        </div>
      </header>

      {statusError ? (
        <div className="banner error-text" role="alert">
          加载状态失败：{statusError}
          <button type="button" className="ghost small" onClick={() => void refreshStatus()}>
            重试
          </button>
        </div>
      ) : null}

      {statusLoading && !status ? <div className="loading">加载中…</div> : null}

      {status && libraries.length === 0 ? (
        <main className="empty-state">
          <div className="empty-card">
            <h2>还没有知识库</h2>
            <p>当前安装为空。创建知识库后，上传自己的资料并定义本体。</p>
            <form className="create-form" onSubmit={handleCreateKb}>
              <label className="field">
                <span>知识库名称</span>
                <input
                  aria-label="知识库名称"
                  value={newKbName}
                  onChange={(event) => setNewKbName(event.target.value)}
                  placeholder="输入知识库名称"
                />
              </label>
              {createError ? <p className="error-text" role="alert">{createError}</p> : null}
              <button className="primary" type="submit" disabled={creatingKb}>
                {creatingKb ? "创建中…" : "创建知识库"}
              </button>
            </form>
          </div>
        </main>
      ) : null}

      {status && libraries.length > 0 ? (
        <div className="workspace">
          <aside className="sidebar" aria-label="知识库列表">
            <div className="sidebar-head">
              <h2>知识库</h2>
              <button type="button" className="ghost small" onClick={() => setShowCreate((v) => !v)}>
                {showCreate ? "收起" : "新建"}
              </button>
            </div>
            {showCreate ? (
              <form className="create-form compact" onSubmit={handleCreateKb}>
                <label className="field">
                  <span>新知识库名称</span>
                  <input
                    aria-label="新知识库名称"
                    value={newKbName}
                    onChange={(event) => setNewKbName(event.target.value)}
                    placeholder="输入名称"
                  />
                </label>
                {createError ? <p className="error-text" role="alert">{createError}</p> : null}
                <button className="primary small" type="submit" disabled={creatingKb}>
                  {creatingKb ? "创建中…" : "创建"}
                </button>
              </form>
            ) : null}
            <ul className="nav-list">
              {libraries.map((library) => (
                <li key={library.id}>
                  <button
                    type="button"
                    className={library.id === selectedKbId ? "nav-item active" : "nav-item"}
                    onClick={() => {
                      setSelectedKbId(library.id);
                      setTab("overview");
                    }}
                  >
                    <span>{library.name}</span>
                    <small>{stateLabel(library.state)}</small>
                  </button>
                </li>
              ))}
            </ul>
          </aside>

          <main className="main-area">
            {detailLoading && !detail ? <div className="loading">加载知识库…</div> : null}
            {detailError ? (
              <div className="banner error-text" role="alert">
                加载知识库失败：{detailError}
                <button type="button" className="ghost small" onClick={() => void loadKb(selectedKbId)}>
                  重试
                </button>
              </div>
            ) : null}

            {detail ? (
              <>
                <div className="kb-header">
                  <div>
                    <h2>{detail.name}</h2>
                    <p className="muted">
                      知识库标识：<span className="mono">{detail.id}</span>
                      {detail.role ? ` · 角色：${roleLabel(detail.role)}` : ""}
                    </p>
                  </div>
                  <div className="status-chips">
                    <span className="badge">{stateLabel(detail.state)}</span>
                    <span className="badge">
                      {detail.active ? `活动版本：${detail.active}` : "未发布"}
                    </span>
                    <span className="badge">{detail.role === "reader" ? "发布修订" : "草稿修订"}：{detail.revision}</span>
                  </div>
                </div>

                <nav className="tab-bar" aria-label="工作台导航">
                  {TABS.filter((item) => detail.role !== "reader" || ["overview", "wiki", "query"].includes(item.id)).map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      className={tab === item.id ? "tab active" : "tab"}
                      aria-current={tab === item.id ? "page" : undefined}
                      onClick={() => setTab(item.id)}
                    >
                      {item.label}
                    </button>
                  ))}
                </nav>

                {tab === "overview" ? <OverviewPanel detail={detail} /> : null}
                {tab === "documents" ? (
                  <DocumentsPanel
                    apiClient={apiClient}
                    kbId={detail.id}
                    documents={detail.draft.documents}
                    jobs={detail.jobs}
                    onChanged={handleChanged}
                  />
                ) : null}
                {tab === "ontology" ? (
                  <OntologyPanel
                    key={detail.id}
                    apiClient={apiClient}
                    kbId={detail.id}
                    detail={detail}
                    onChanged={handleChanged}
                  />
                ) : null}
                {tab === "candidates" ? (
                  <CandidatesPanel
                    apiClient={apiClient}
                    kbId={detail.id}
                    revision={detail.revision}
                    ontologyVersion={detail.draft.ontology_version}
                    jobs={detail.jobs}
                    onChanged={handleChanged}
                  />
                ) : null}
                {tab === "wiki" ? (
                  <WikiPanel
                    apiClient={apiClient}
                    kbId={detail.id}
                    revision={detail.revision}
                    readOnly={detail.role === "reader"}
                    onChanged={handleChanged}
                  />
                ) : null}
                {tab === "publish" ? (
                  <PublishPanel
                    apiClient={apiClient}
                    kbId={detail.id}
                    detail={detail}
                    onChanged={handleChanged}
                  />
                ) : null}
                {tab === "query" ? <QueryPanel apiClient={apiClient} kbId={detail.id} /> : null}
              </>
            ) : null}
          </main>
        </div>
      ) : null}
    </div>
  );
}
