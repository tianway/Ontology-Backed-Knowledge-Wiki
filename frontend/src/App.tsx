import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { ApiClientError, defaultApiClient, errorMessage, isAbortError, type KnowledgeApi } from "./api";
import { AuthGate } from "./components/AuthGate";
import { CandidatesPanel } from "./components/CandidatesPanel";
import { DocumentsPanel } from "./components/DocumentsPanel";
import { OntologyPanel } from "./components/OntologyPanel";
import { PublishPanel } from "./components/PublishPanel";
import { QueryPanel } from "./components/QueryPanel";
import { createWikiSessionSnapshot, WikiPanel, type WikiSessionSnapshot } from "./components/WikiPanel";
import { canEditContent } from "./permissions";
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

function OverviewPanel({ detail, onNavigate }: { detail: KbDetail; onNavigate: (tab: TabId) => void }) {
  const types = detail.draft.ontology?.types?.length ?? 0;
  const relations = detail.draft.ontology?.relations?.length ?? 0;
  return (
    <section className="overview" aria-label="概览">
      <div className="overview-heading">
        <div>
          <h2>知识库状态</h2>
          <p className="muted">查看内容规模与下一步工作。</p>
        </div>
        <button className="primary" type="button" onClick={() => onNavigate("documents")}>添加资料</button>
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
      <div className="overview-lower">
        <section className="overview-tasks" aria-labelledby="overview-tasks-title">
          <div className="section-heading">
            <div><h3 id="overview-tasks-title">继续完善知识库</h3><p className="muted">按顺序完成关键步骤，让内容进入可检索状态。</p></div>
          </div>
          <button className="task-row" type="button" onClick={() => onNavigate("documents")}>
            <span className="task-index">1</span>
            <span className="task-copy">
              <strong>导入资料</strong>
              <small>{detail.draft.documents.length ? detail.draft.documents.length + " 份资料已添加" : "添加资料并查看解析状态"}</small>
            </span>
            <span className="task-arrow" aria-hidden="true">›</span>
          </button>
          <button className="task-row" type="button" onClick={() => onNavigate("ontology")}>
            <span className={detail.draft.ontology_version ? "task-index complete" : "task-index"}>
              {detail.draft.ontology_version ? "✓" : "2"}
            </span>
            <span className="task-copy">
              <strong>定义并审核本体</strong>
              <small>{detail.draft.ontology_version ? types + " 种实体类型 · " + relations + " 种关系" : "设定知识结构与关系"}</small>
            </span>
            <span className="task-arrow" aria-hidden="true">›</span>
          </button>
          <button className="task-row" type="button" onClick={() => onNavigate("candidates")}>
            <span className="task-index">3</span>
            <span className="task-copy">
              <strong>审核候选</strong>
              <small>确认从资料中识别出的实体与关系</small>
            </span>
            <span className="task-arrow" aria-hidden="true">›</span>
          </button>
          <button className="task-row" type="button" onClick={() => onNavigate("wiki")}>
            <span className={detail.draft.pages.length ? "task-index complete" : "task-index"}>
              {detail.draft.pages.length ? "✓" : "4"}
            </span>
            <span className="task-copy">
              <strong>维护 Wiki 页面</strong>
              <small>{detail.draft.pages.length ? detail.draft.pages.length + " 篇页面草稿" : "整理带来源引用的知识页面"}</small>
            </span>
            <span className="task-arrow" aria-hidden="true">›</span>
          </button>
          <button className="task-row" type="button" onClick={() => onNavigate("publish")}>
            <span className={detail.active ? "task-index complete" : "task-index"}>
              {detail.active ? "✓" : "5"}
            </span>
            <span className="task-copy">
              <strong>发布知识版本</strong>
              <small>{detail.active ? "当前活动版本 " + detail.active : "发布后即可使用知识问答"}</small>
            </span>
            <span className="task-arrow" aria-hidden="true">›</span>
          </button>
        </section>
        <section className="overview-next" aria-labelledby="overview-next-title">
          <h3 id="overview-next-title">当前版本</h3>
          <p className="muted">知识问答基于已发布版本检索，并保留回答证据位置。</p>
          <div className="version-summary">
            <span className={detail.active ? "version-dot active" : "version-dot"} />
            <div>
              <strong>{detail.active ? "版本 " + detail.active : "尚未发布"}</strong>
              <small>{detail.active ? "活动版本可用于问答" : "发布草稿以启用问答"}</small>
            </div>
          </div>
          <button
            type="button"
            className="secondary-action"
            onClick={() => onNavigate(detail.active ? "query" : "publish")}
          >
            {detail.active ? "打开知识问答" : "检查发布状态"}<span aria-hidden="true">→</span>
          </button>
        </section>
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
  const [deletingKb, setDeletingKb] = useState(false);
  const [deletingKbId, setDeletingKbId] = useState<string | null>(null);
  const [deleteKbError, setDeleteKbError] = useState<string | null>(null);

  const kbAbortRef = useRef<AbortController | null>(null);
  const kbSeqRef = useRef(0);
  const statusAbortRef = useRef<AbortController | null>(null);
  const statusSeqRef = useRef(0);
  const wikiSessionsRef = useRef(new Map<string, WikiSessionSnapshot>());

  const getWikiSession = useCallback((kbId: string, baseRevision: number): WikiSessionSnapshot => {
    const map = wikiSessionsRef.current;
    let snapshot = map.get(kbId);
    if (!snapshot) {
      snapshot = createWikiSessionSnapshot(baseRevision);
      map.set(kbId, snapshot);
    }
    return snapshot;
  }, []);

  const handleUnauthorized = useCallback(() => {
    kbAbortRef.current?.abort();
    statusAbortRef.current?.abort();
    apiClient.setToken("");
    setToken("");
    setStatus(null);
    setDetail(null);
    setSelectedKbId(null);
  }, [apiClient]);

  useEffect(() => {
    return () => {
      kbAbortRef.current?.abort();
      statusAbortRef.current?.abort();
    };
  }, []);

  const refreshStatus = useCallback(async () => {
    statusAbortRef.current?.abort();
    const seq = ++statusSeqRef.current;
    const controller = new AbortController();
    statusAbortRef.current = controller;
    setStatusLoading(true);
    setStatusError(null);
    try {
      const next = await apiClient.getStatus(controller.signal);
      if (controller.signal.aborted || seq !== statusSeqRef.current) return;
      setStatus(next);
      setSelectedKbId((prev) =>
        prev && next.libraries.some((library) => library.id === prev)
          ? prev
          : next.libraries[0]?.id ?? null,
      );
    } catch (err) {
      if (isAbortError(err) || controller.signal.aborted || seq !== statusSeqRef.current) return;
      if (err instanceof ApiClientError && err.status === 401) {
        handleUnauthorized();
        return;
      }
      setStatusError(errorMessage(err));
    } finally {
      if (seq === statusSeqRef.current) setStatusLoading(false);
    }
  }, [apiClient, handleUnauthorized]);

  const loadKb = useCallback(
    async (kbId: string | null) => {
      kbAbortRef.current?.abort();
      const seq = ++kbSeqRef.current;
      if (!kbId) {
        setDetail(null);
        setDetailLoading(false);
        return;
      }
      const controller = new AbortController();
      kbAbortRef.current = controller;
      setDetailLoading(true);
      setDetailError(null);
      try {
        const next = await apiClient.getKb(kbId, controller.signal);
        if (controller.signal.aborted || seq !== kbSeqRef.current) return;
        setDetail(next);
      } catch (err) {
        if (isAbortError(err) || controller.signal.aborted || seq !== kbSeqRef.current) return;
        if (err instanceof ApiClientError && err.status === 401) {
          handleUnauthorized();
          return;
        }
        setDetailError(errorMessage(err));
      } finally {
        if (seq === kbSeqRef.current) setDetailLoading(false);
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

  async function handleDeleteKb(kbId: string) {
    setDeleteKbError(null);
    setDeletingKb(true);
    try {
      const revision = detail?.id === kbId ? detail.revision : undefined;
      await apiClient.deleteKb(kbId, revision);
      setDeletingKbId(null);
      setDetail(null);
      setSelectedKbId(null);
      await refreshStatus();
    } catch (err) {
      setDeleteKbError(errorMessage(err));
    } finally {
      setDeletingKb(false);
    }
  }

  async function handleAuthenticated(account: string, password: string) {
    const value = await apiClient.login(account, password);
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
            退出登录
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
            {detailLoading && (!detail || detail.id !== selectedKbId) ? <div className="loading">加载知识库…</div> : null}
            {detailError ? (
              <div className="banner error-text" role="alert">
                加载知识库失败：{detailError}
                <button type="button" className="ghost small" onClick={() => void loadKb(selectedKbId)}>
                  重试
                </button>
              </div>
            ) : null}

            {detail && detail.id === selectedKbId ? (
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
                    {detail.role === "owner" ? (
                      <button
                        type="button"
                        className="danger-link"
                        onClick={() => {
                          setDeletingKbId(detail.id);
                          setDeleteKbError(null);
                        }}
                      >删除知识库</button>
                    ) : null}
                  </div>
                </div>

                {deletingKbId === detail.id ? (
                  <section className="kb-delete-confirm" aria-label="确认删除知识库">
                    <div>
                      <h3>永久删除“{detail.name}”</h3>
                      <p>该操作会删除资料、草稿、知识图谱和所有已发布版本，无法恢复。</p>
                      {deleteKbError ? <p className="error-text" role="alert">{deleteKbError}</p> : null}
                    </div>
                    <div className="button-row">
                      <button type="button" className="ghost small" disabled={deletingKb} onClick={() => setDeletingKbId(null)}>取消</button>
                      <button type="button" className="danger-action" disabled={deletingKb} onClick={() => void handleDeleteKb(detail.id)}>
                        {deletingKb ? "删除中…" : "永久删除知识库"}
                      </button>
                    </div>
                  </section>
                ) : null}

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

                {tab === "overview" ? <OverviewPanel detail={detail} onNavigate={setTab} /> : null}
                {tab === "documents" ? (
                  <DocumentsPanel
                    apiClient={apiClient}
                    kbId={detail.id}
                    role={detail.role ?? "reader"}
                    revision={detail.revision}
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
                    role={detail.role ?? "reader"}
                    revision={detail.revision}
                    ontologyVersion={detail.draft.ontology_version}
                    jobs={detail.jobs}
                    onChanged={handleChanged}
                  />
                ) : null}
                {tab === "wiki" ? (
                  <WikiPanel
                    key={detail.id}
                    apiClient={apiClient}
                    kbId={detail.id}
                    revision={detail.revision}
                    readOnly={!canEditContent(detail.role)}
                    graph={detail.draft.graph}
                    session={getWikiSession(detail.id, detail.revision)}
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
