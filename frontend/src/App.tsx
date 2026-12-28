import { lazy, Suspense, useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { ArrowRight, ChevronRight, LogOut, Plus, RefreshCw, X } from "lucide-react";
import { ApiClientError, defaultApiClient, errorMessage, isAbortError, type KnowledgeApi } from "./api";
import { AuthGate } from "./components/AuthGate";
import { ConfirmDialog } from "./components/ConfirmDialog";
import { buildKbPath, useHashOrHistoryRoute, type TabId } from "./hooks/useHashOrHistoryRoute";
import { canEditContent } from "./permissions";
import type { KbDetail, StatusResponse } from "./types";
import { createWikiSessionSnapshot, type WikiSessionSnapshot } from "./wikiSession";

const DocumentsPanel = lazy(() =>
  import("./components/DocumentsPanel").then((m) => ({ default: m.DocumentsPanel })),
);
const OntologyPanel = lazy(() =>
  import("./components/OntologyPanel").then((m) => ({ default: m.OntologyPanel })),
);
const CandidatesPanel = lazy(() =>
  import("./components/CandidatesPanel").then((m) => ({ default: m.CandidatesPanel })),
);
const WikiPanel = lazy(() =>
  import("./components/WikiPanel").then((m) => ({ default: m.WikiPanel })),
);
const PublishPanel = lazy(() =>
  import("./components/PublishPanel").then((m) => ({ default: m.PublishPanel })),
);
const QueryPanel = lazy(() =>
  import("./components/QueryPanel").then((m) => ({ default: m.QueryPanel })),
);

const TABS: Array<{ id: TabId; label: string }> = [
  { id: "overview", label: "概览" },
  { id: "documents", label: "资料" },
  { id: "ontology", label: "本体" },
  { id: "candidates", label: "候选审核" },
  { id: "wiki", label: "Wiki" },
  { id: "publish", label: "发布与回滚" },
  { id: "query", label: "问答" },
];

const PENDING_ROUTE_KEY = "kb_pending_route";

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
        <div className="stat-card"><span>草稿实体</span><strong>{detail.draft.graph.entities.length}</strong></div>
        <div className="stat-card"><span>草稿关系</span><strong>{detail.draft.graph.relations.length}</strong></div>
        <div className="stat-card"><span>Wiki 页面</span><strong>{detail.draft.pages.length}</strong></div>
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
            <span className="task-arrow"><ChevronRight size={16} strokeWidth={1.5} aria-hidden="true" /></span>
          </button>
          <button className="task-row" type="button" onClick={() => onNavigate("ontology")}>
            <span className={detail.draft.ontology_version ? "task-index complete" : "task-index"}>
              {detail.draft.ontology_version ? "✓" : "2"}
            </span>
            <span className="task-copy">
              <strong>定义并审核本体</strong>
              <small>{detail.draft.ontology_version ? types + " 种实体类型 · " + relations + " 种关系" : "设定知识结构与关系"}</small>
            </span>
            <span className="task-arrow"><ChevronRight size={16} strokeWidth={1.5} aria-hidden="true" /></span>
          </button>
          <button className="task-row" type="button" onClick={() => onNavigate("candidates")}>
            <span className="task-index">3</span>
            <span className="task-copy">
              <strong>审核候选</strong>
              <small>确认从资料中识别出的实体与关系</small>
            </span>
            <span className="task-arrow"><ChevronRight size={16} strokeWidth={1.5} aria-hidden="true" /></span>
          </button>
          <button className="task-row" type="button" onClick={() => onNavigate("wiki")}>
            <span className={detail.draft.pages.length ? "task-index complete" : "task-index"}>
              {detail.draft.pages.length ? "✓" : "4"}
            </span>
            <span className="task-copy">
              <strong>维护 Wiki 页面</strong>
              <small>{detail.draft.pages.length ? detail.draft.pages.length + " 篇页面草稿" : "整理带来源引用的知识页面"}</small>
            </span>
            <span className="task-arrow"><ChevronRight size={16} strokeWidth={1.5} aria-hidden="true" /></span>
          </button>
          <button className="task-row" type="button" onClick={() => onNavigate("publish")}>
            <span className={detail.active ? "task-index complete" : "task-index"}>
              {detail.active ? "✓" : "5"}
            </span>
            <span className="task-copy">
              <strong>发布知识版本</strong>
              <small>{detail.active ? "当前活动版本 " + detail.active : "发布后即可使用知识问答"}</small>
            </span>
            <span className="task-arrow"><ChevronRight size={16} strokeWidth={1.5} aria-hidden="true" /></span>
          </button>
        </section>
        <section className="overview-next" aria-labelledby="overview-next-title">
          <h3 id="overview-next-title">当前版本</h3>
          <p className="muted">知识问答基于已发布版本检索，并保留回答证据位置。</p>
          <div className="version-summary">
            <span className={detail.active ? "version-dot active" : "version-dot"} />
            <div>
              <strong>{detail.active ? "版本 " + detail.active : "尚未发布"}</strong>
              <small>
                {detail.draft.ontology_version ? `本体版本 ${detail.draft.ontology_version}` : "本体版本未审核"}
                {" · "}
                {detail.active ? "活动版本可用于问答" : "发布草稿以启用问答"}
              </small>
            </div>
          </div>
          <button
            type="button"
            className="secondary-action"
            onClick={() => onNavigate(detail.active ? "query" : "publish")}
          >
            {detail.active ? "打开知识问答" : "检查发布状态"}<ArrowRight size={16} strokeWidth={1.5} aria-hidden="true" />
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

  const { kbId: routeKbId, tab, navigate } = useHashOrHistoryRoute();
  const [detail, setDetail] = useState<KbDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState<string | null>(null);

  const [newKbName, setNewKbName] = useState("");
  const [creatingKb, setCreatingKb] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);
  const [showCreate, setShowCreate] = useState(false);
  const [kbPendingDelete, setKbPendingDelete] = useState<{ id: string; name: string; revision: number } | null>(null);
  const [deletingKb, setDeletingKb] = useState(false);
  const [deleteKbError, setDeleteKbError] = useState<string | null>(null);

  const kbAbortRef = useRef<AbortController | null>(null);
  const kbSeqRef = useRef(0);
  const statusAbortRef = useRef<AbortController | null>(null);
  const statusSeqRef = useRef(0);
  const wikiSessionsRef = useRef(new Map<string, WikiSessionSnapshot>());
  const activeTabRef = useRef<HTMLAnchorElement | null>(null);

  const libraries = status?.libraries ?? [];
  const selectedKbId = routeKbId ?? libraries[0]?.id ?? null;
  const visibleTabs = TABS.filter(
    (item) => detail?.role !== "reader" || ["overview", "wiki", "query"].includes(item.id),
  );
  const activeTab: TabId = visibleTabs.some((item) => item.id === tab) ? tab : "overview";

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

  // 未登录时保持原目标 URL 不变并缓存，登录成功后恢复
  useEffect(() => {
    if (token) return;
    if (window.location.pathname.startsWith("/kb/")) {
      try {
        window.sessionStorage.setItem(
          PENDING_ROUTE_KEY,
          window.location.pathname + window.location.search,
        );
      } catch {
        // sessionStorage 不可用时仅依赖当前地址栏 URL
      }
    }
  }, [token]);

  // 默认 "/" 重定向到第一个可用知识库的 overview；无可用库时回到 "/"
  useEffect(() => {
    if (!token || !status) return;
    if (libraries.length === 0) {
      if (window.location.pathname !== "/") {
        window.history.replaceState(null, "", "/");
        window.dispatchEvent(new Event("popstate"));
      }
      return;
    }
    if (!routeKbId || !libraries.some((library) => library.id === routeKbId)) {
      navigate(libraries[0].id, "overview", { replace: true });
    }
  }, [token, status, libraries, routeKbId, navigate]);

  // 角色无权访问的 section 直达 URL 重定向到首个可用 Tab（replaceState）
  useEffect(() => {
    if (!token || !detail || detail.id !== selectedKbId) return;
    const allowedTabs = TABS.filter(
      (item) => detail.role !== "reader" || ["overview", "wiki", "query"].includes(item.id),
    );
    if (!allowedTabs.some((item) => item.id === tab)) {
      navigate(detail.id, allowedTabs[0].id, { replace: true });
    }
  }, [token, detail, selectedKbId, tab, navigate]);

  useEffect(() => {
    if (!token) {
      document.title = "登录 - 知识工作台";
    } else if (detail) {
      const label = TABS.find((item) => item.id === activeTab)?.label ?? "概览";
      document.title = `${label} · ${detail.name} - 知识工作台`;
    } else {
      document.title = "知识工作台";
    }
  }, [token, detail, activeTab]);

  // 窄屏横向滚动导航栏中保持选中项可见；jsdom 无 scrollIntoView 需判空
  useEffect(() => {
    activeTabRef.current?.scrollIntoView?.({
      inline: "nearest",
      block: "nearest",
      container: "nearest",
    } as ScrollIntoViewOptions);
  }, [activeTab, selectedKbId]);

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
      navigate(created.id, "overview");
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
      const revision = kbPendingDelete?.id === kbId ? kbPendingDelete.revision : detail?.revision;
      await apiClient.deleteKb(kbId, revision);
      setKbPendingDelete(null);
      setDetail(null);
      window.history.replaceState(null, "", "/");
      window.dispatchEvent(new Event("popstate"));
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
    try {
      const pending = window.sessionStorage.getItem(PENDING_ROUTE_KEY);
      if (pending) {
        window.sessionStorage.removeItem(PENDING_ROUTE_KEY);
        if (pending.startsWith("/kb/") && window.location.pathname + window.location.search !== pending) {
          window.history.replaceState(null, "", pending);
          window.dispatchEvent(new Event("popstate"));
        }
      }
    } catch {
      // 忽略 sessionStorage 读取异常
    }
  }

  function handleSwitchToken() {
    apiClient.setToken("");
    setToken("");
    setStatus(null);
    setStatusError(null);
    setDetail(null);
    setDetailError(null);
    try {
      window.sessionStorage.removeItem(PENDING_ROUTE_KEY);
    } catch {
      // 忽略存储异常
    }
    window.history.replaceState(null, "", "/");
    window.dispatchEvent(new Event("popstate"));
  }

  if (!token) {
    return <AuthGate onAuthenticated={handleAuthenticated} />;
  }

  return (
    <div className="app-shell">
      <a href="#main-content" className="skip-link">跳到主内容</a>
      <aside className="sidebar" aria-label="知识库列表">
        <div className="side-brand">
          <span className="brand-mark" aria-hidden="true">
            <svg viewBox="0 0 24 24" width="20" height="20" focusable="false">
              <path d="M12 2.5c.7 5.4 3.1 8.8 8.5 9.5-5.4.7-7.8 4.1-8.5 9.5-.7-5.4-3.1-8.8-8.5-9.5 5.4-.7 7.8-4.1 8.5-9.5Z" fill="currentColor" />
            </svg>
          </span>
          <h1>知识工作台</h1>
        </div>
        <button
          type="button"
          className="new-btn"
          aria-expanded={showCreate}
          onClick={() => setShowCreate((v) => !v)}
        >
          <span>新建</span>
          {showCreate ? (
            <X size={16} strokeWidth={1.5} aria-hidden="true" />
          ) : (
            <Plus size={16} strokeWidth={1.5} aria-hidden="true" />
          )}
        </button>
        {showCreate ? (
          <form className="create-form compact" noValidate onSubmit={handleCreateKb}>
            <label className="field">
              <span>新知识库名称</span>
              <input
                aria-label="新知识库名称"
                required
                aria-invalid={createError ? true : undefined}
                aria-describedby={createError ? "sidebar-create-error" : undefined}
                value={newKbName}
                onChange={(event) => setNewKbName(event.target.value)}
                placeholder="输入名称"
              />
            </label>
            {createError ? <p id="sidebar-create-error" className="error-text" role="alert">{createError}</p> : null}
            <button className="primary small" type="submit" disabled={creatingKb}>
              {creatingKb ? "创建中…" : "创建"}
            </button>
          </form>
        ) : null}
        <div className="side-group">
          <div className="side-label">知识库</div>
          <ul className="nav-list">
            {libraries.map((library) => (
              <li key={library.id}>
                <button
                  type="button"
                  className={library.id === selectedKbId ? "nav-item active" : "nav-item"}
                  aria-current={library.id === selectedKbId ? "true" : undefined}
                  onClick={() => navigate(library.id, "overview")}
                >
                  <span>{library.name}</span>
                  <small>{stateLabel(library.state)}</small>
                </button>
              </li>
            ))}
          </ul>
        </div>
        <div className="side-foot">
          <span className="avatar" aria-hidden="true">管</span>
          <div className="who"><b>管理员</b><span>已认证</span></div>
          <button
            type="button"
            className="logout-btn"
            aria-label="退出登录"
            title="退出登录"
            onClick={handleSwitchToken}
          >
            <LogOut size={16} strokeWidth={1.5} aria-hidden="true" />
            <span>退出</span>
          </button>
        </div>
      </aside>

      <div className="main-shell">
        <header className="app-header">
          <div className="crumb">
            <span>知识库</span>
            <span className="divider" aria-hidden="true">/</span>
            <b>{detail?.name ?? "概览"}</b>
          </div>
          <div className="spacer" />
          {status && status.state !== "published" ? (
            <span className="badge badge-warn">服务状态：{stateLabel(status.state)}</span>
          ) : null}
          <button
            type="button"
            className="tb-btn"
            onClick={() => void refreshStatus()}
            disabled={statusLoading}
          >
            <RefreshCw size={16} strokeWidth={1.5} aria-hidden="true" />
            {statusLoading ? "刷新中…" : "刷新状态"}
          </button>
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
          <main className="empty-state" id="main-content" tabIndex={-1}>
            <div className="empty-card">
              <h2>还没有知识库</h2>
              <p>当前安装为空。创建知识库后，上传自己的资料并定义本体。</p>
              <form className="create-form" noValidate onSubmit={handleCreateKb}>
                <label className="field">
                  <span>知识库名称</span>
                  <input
                    aria-label="知识库名称"
                    required
                    aria-invalid={createError ? true : undefined}
                    aria-describedby={createError ? "empty-create-error" : undefined}
                    value={newKbName}
                    onChange={(event) => setNewKbName(event.target.value)}
                    placeholder="输入知识库名称"
                  />
                </label>
                {createError ? <p id="empty-create-error" className="error-text" role="alert">{createError}</p> : null}
                <button className="primary" type="submit" disabled={creatingKb}>
                  {creatingKb ? "创建中…" : "创建知识库"}
                </button>
              </form>
            </div>
          </main>
        ) : null}

        {status && libraries.length > 0 ? (
          <>
            {detail ? (
              <nav className="tab-bar" aria-label="工作台导航">
                {visibleTabs.map((item) => (
                  <a
                    key={item.id}
                    ref={activeTab === item.id ? activeTabRef : undefined}
                    href={buildKbPath(detail.id, item.id)}
                    className={activeTab === item.id ? "tab active" : "tab"}
                    aria-current={activeTab === item.id ? "page" : undefined}
                    onClick={(event) => {
                      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return;
                      event.preventDefault();
                      navigate(detail.id, item.id);
                    }}
                  >
                    {item.label}
                  </a>
                ))}
              </nav>
            ) : null}

            <main className="main-area" id="main-content" tabIndex={-1}>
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
                        {` · ${detail.role === "reader" ? "发布修订" : "草稿修订"}：${detail.revision}`}
                      </p>
                    </div>
                    <div className="status-chips">
                      <span className="badge">{stateLabel(detail.state)}</span>
                      <span className="badge">
                        {detail.active ? `活动版本：${detail.active}` : "未发布"}
                      </span>
                      {detail.role === "owner" ? (
                        <button
                          type="button"
                          className="danger-link"
                          onClick={() => {
                            setDeleteKbError(null);
                            setKbPendingDelete({ id: detail.id, name: detail.name, revision: detail.revision });
                          }}
                        >删除知识库</button>
                      ) : null}
                    </div>
                  </div>

                  <Suspense fallback={<div className="loading">加载面板…</div>}>
                    {activeTab === "overview" ? (
                      <OverviewPanel
                        detail={detail}
                        onNavigate={(nextTab) => {
                          if (visibleTabs.some((item) => item.id === nextTab)) navigate(detail.id, nextTab);
                        }}
                      />
                    ) : null}
                    {activeTab === "documents" ? (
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
                    {activeTab === "ontology" ? (
                      <OntologyPanel
                        key={detail.id}
                        apiClient={apiClient}
                        kbId={detail.id}
                        detail={detail}
                        onChanged={handleChanged}
                      />
                    ) : null}
                    {activeTab === "candidates" ? (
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
                    {activeTab === "wiki" ? (
                      <WikiPanel
                        key={detail.id}
                        apiClient={apiClient}
                        kbId={detail.id}
                        revision={detail.revision}
                        readOnly={!canEditContent(detail.role)}
                        graph={detail.draft.graph}
                        documents={detail.draft.documents}
                        session={getWikiSession(detail.id, detail.revision)}
                        onChanged={handleChanged}
                      />
                    ) : null}
                    {activeTab === "publish" ? (
                      <PublishPanel
                        apiClient={apiClient}
                        kbId={detail.id}
                        detail={detail}
                        onChanged={handleChanged}
                      />
                    ) : null}
                    {activeTab === "query" ? <QueryPanel apiClient={apiClient} kbId={detail.id} /> : null}
                  </Suspense>
                </>
              ) : null}
            </main>
          </>
        ) : null}
      </div>

      <ConfirmDialog
        open={kbPendingDelete !== null}
        title={`永久删除“${kbPendingDelete?.name ?? ""}”`}
        confirmLabel={deletingKb ? "删除中…" : "永久删除知识库"}
        danger
        busy={deletingKb}
        onConfirm={() => {
          if (kbPendingDelete) void handleDeleteKb(kbPendingDelete.id);
        }}
        onCancel={() => {
          if (!deletingKb) setKbPendingDelete(null);
        }}
      >
        <p>该操作会删除资料、草稿、知识图谱和所有已发布版本，无法恢复。</p>
        {deleteKbError ? <p className="error-text" role="alert">{deleteKbError}</p> : null}
      </ConfirmDialog>
    </div>
  );
}
