import { useCallback, useEffect, useRef, useState } from "react";
import { ApiClientError, errorMessage, isAbortError, type KnowledgeApi } from "../api";
import type { DocumentRecord, GraphDraft, WikiEvidence, WikiPage } from "../types";

export interface WikiFormDraft {
  title: string;
  body: string;
  evidence: WikiEvidence[];
}

/** 跨 Tab / 跨知识库保留的 Wiki 未保存会话快照（由 App 按 kbId 持有，非响应式可变对象） */
export interface WikiSessionSnapshot {
  selectedId: string | null;
  currentRevision: number;
  /** 仅记录存在未保存修改的页面草稿，键为页面 id */
  forms: Record<string, WikiFormDraft>;
  /** 本地新建但尚未保存到服务端的页面 */
  extraPages: WikiPage[];
}

export function createWikiSessionSnapshot(revision = 0): WikiSessionSnapshot {
  return { selectedId: null, currentRevision: revision, forms: {}, extraPages: [] };
}

interface WikiPanelProps {
  apiClient: KnowledgeApi;
  kbId: string;
  revision: number;
  readOnly?: boolean;
  graph?: GraphDraft;
  documents?: DocumentRecord[];
  session?: WikiSessionSnapshot;
  onChanged: () => Promise<void> | void;
}

function newPageId(): string {
  return `page-${Date.now().toString(36)}-${Math.floor(Math.random() * 10000)}`;
}

function cloneEvidence(items?: WikiEvidence[]): WikiEvidence[] {
  return (items ?? []).map((item) => ({ ...item }));
}

function ConfirmedKnowledgeSummary({ graph }: { graph?: GraphDraft }) {
  const entities = graph?.entities ?? [];
  const relations = graph?.relations ?? [];
  const claims = graph?.claims ?? [];

  return (
    <section className="wiki-auto-summary" aria-label="已确认知识摘要">
      <div className="section-heading">
        <div>
          <h3>已确认知识摘要</h3>
          <p className="muted">候选审核后自动更新，发布时随当前草稿一起固定。</p>
        </div>
        <span className="badge">{entities.length} 个实体 · {relations.length} 个关系 · {claims.length} 条断言</span>
      </div>
      {entities.length === 0 && relations.length === 0 && claims.length === 0 ? (
        <p className="empty-hint">确认候选后，这里会自动呈现实体、关系和断言。</p>
      ) : (
        <div className="wiki-auto-summary-stats">
          <div><strong>{entities.length}</strong><span>实体</span></div>
          <div><strong>{relations.length}</strong><span>关系</span></div>
          <div><strong>{claims.length}</strong><span>断言</span></div>
        </div>
      )}
    </section>
  );
}

export function WikiPanel({
  apiClient,
  kbId,
  revision,
  readOnly = false,
  graph,
  documents = [],
  session,
  onChanged,
}: WikiPanelProps) {
  const initialSelectedId = session?.selectedId ?? null;
  const initialForm = initialSelectedId ? session?.forms[initialSelectedId] : undefined;

  const [pages, setPages] = useState<WikiPage[]>(() => session?.extraPages ?? []);
  const [currentRevision, setCurrentRevision] = useState(() => session?.currentRevision || revision);
  const [selectedId, setSelectedId] = useState<string | null>(initialSelectedId);
  const [title, setTitle] = useState(initialForm?.title ?? "");
  const [body, setBody] = useState(initialForm?.body ?? "");
  const [evidence, setEvidence] = useState<WikiEvidence[]>(() => cloneEvidence(initialForm?.evidence));
  const [dirtyForms, setDirtyForms] = useState<Record<string, WikiFormDraft>>(() => ({ ...(session?.forms ?? {}) }));
  const [extraPages, setExtraPages] = useState<WikiPage[]>(() => session?.extraPages ?? []);
  const [reloadNonce, setReloadNonce] = useState(0);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [conflict, setConflict] = useState(false);
  const [docId, setDocId] = useState("");
  const [bodyView, setBodyView] = useState<"source" | "reading">("source");
  const [location, setLocation] = useState("");
  const [quote, setQuote] = useState("");

  const forceReloadRef = useRef(false);
  const selectedIdRef = useRef(selectedId);
  const currentRevisionRef = useRef(currentRevision);
  const dirtyFormsRef = useRef(dirtyForms);
  const extraPagesRef = useRef(extraPages);
  selectedIdRef.current = selectedId;
  currentRevisionRef.current = currentRevision;
  dirtyFormsRef.current = dirtyForms;
  extraPagesRef.current = extraPages;

  const dirty = Boolean(selectedId && dirtyForms[selectedId]);
  const baseRevisionOutdated = dirty && revision !== currentRevision;

  // 将当前编辑会话同步到 App 持有的快照，卸载后切回可恢复
  useEffect(() => {
    if (!session) return;
    session.selectedId = selectedId;
    session.currentRevision = currentRevision;
    session.forms = dirtyForms;
    session.extraPages = extraPages;
  }, [session, selectedId, currentRevision, dirtyForms, extraPages]);

  // 浏览器刷新 / 关闭标签页保护
  useEffect(() => {
    if (!dirty) return;
    const handleBeforeUnload = (event: BeforeUnloadEvent) => {
      event.preventDefault();
      event.returnValue = "";
    };
    window.addEventListener("beforeunload", handleBeforeUnload);
    return () => window.removeEventListener("beforeunload", handleBeforeUnload);
  }, [dirty]);

  // 数据拉取只在知识库或主动刷新时触发；revision 变化不重置编辑器
  useEffect(() => {
    let cancelled = false;
    const controller = new AbortController();
    const force = forceReloadRef.current;
    forceReloadRef.current = false;
    setLoading(true);
    apiClient
      .getPages(kbId, controller.signal)
      .then((result) => {
        if (cancelled) return;
        const mergedExtra = extraPagesRef.current.filter(
          (extra) => !result.pages.some((page) => page.id === extra.id),
        );
        const nextPages = [...result.pages, ...mergedExtra];
        setPages(nextPages);
        if (typeof result.revision === "number") {
          setCurrentRevision(result.revision);
          currentRevisionRef.current = result.revision;
        }
        const prevSelected = selectedIdRef.current;
        const nextSelectedId =
          prevSelected && nextPages.some((page) => page.id === prevSelected)
            ? prevSelected
            : nextPages[0]?.id ?? null;
        setSelectedId(nextSelectedId);

        if (!nextSelectedId) {
          setTitle("");
          setBody("");
          setEvidence([]);
          return;
        }
        const target = nextPages.find((page) => page.id === nextSelectedId) as WikiPage;
        const existingDraft = dirtyFormsRef.current[nextSelectedId];
        if (force && existingDraft) {
          setDirtyForms((prev) => {
            if (!(nextSelectedId in prev)) return prev;
            const next = { ...prev };
            delete next[nextSelectedId];
            return next;
          });
        }
        if (existingDraft && !force) {
          setTitle(existingDraft.title);
          setBody(existingDraft.body);
          setEvidence(cloneEvidence(existingDraft.evidence));
        } else {
          setTitle(target.title);
          setBody(target.body);
          setEvidence(cloneEvidence(target.evidence));
        }
        if (force) {
          setConflict(false);
          setError(null);
          setNotice("已重新加载最新草稿。");
        }
      })
      .catch((err) => {
        if (cancelled || isAbortError(err)) return;
        setError(errorMessage(err));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [apiClient, kbId, reloadNonce]);

  const applyDraftToForm = useCallback((draft: WikiFormDraft) => {
    setTitle(draft.title);
    setBody(draft.body);
    setEvidence(cloneEvidence(draft.evidence));
  }, []);

  function handleSelectPage(page: WikiPage) {
    const unsaved = dirtyFormsRef.current[page.id];
    setSelectedId(page.id);
    if (unsaved) {
      applyDraftToForm(unsaved);
    } else {
      applyDraftToForm({ title: page.title, body: page.body, evidence: page.evidence ?? [] });
    }
    setConflict(false);
    setError(null);
  }

  function recordDirtyForm(next: Partial<WikiFormDraft>) {
    if (!selectedId || readOnly) return;
    const merged: WikiFormDraft = {
      title: next.title ?? title,
      body: next.body ?? body,
      evidence: next.evidence ?? evidence,
    };
    setDirtyForms((prev) => ({ ...prev, [selectedId]: merged }));
  }

  function handleTitleChange(value: string) {
    setTitle(value);
    recordDirtyForm({ title: value });
  }

  function handleBodyChange(value: string) {
    setBody(value);
    recordDirtyForm({ body: value });
  }

  function startNewPage() {
    if (readOnly) return;
    const page: WikiPage = { id: newPageId(), title: "", body: "", evidence: [] };
    setPages((prev) => [...prev, page]);
    setExtraPages((prev) => [...prev, page]);
    setSelectedId(page.id);
    setTitle("");
    setBody("");
    setEvidence([]);
    setDirtyForms((prev) => ({ ...prev, [page.id]: { title: "", body: "", evidence: [] } }));
    setConflict(false);
    setError(null);
    setNotice("已新建页面草稿，填写后保存。");
  }

  function addEvidence() {
    if (!docId.trim()) {
      setError("请填写证据文档标识。");
      return;
    }
    setError(null);
    const nextEvidence = [
      ...evidence,
      {
        document_id: docId.trim(),
        location: location.trim() || undefined,
        quote: quote.trim() || undefined,
      },
    ];
    setEvidence(nextEvidence);
    recordDirtyForm({ evidence: nextEvidence });
    setDocId("");
    setLocation("");
    setQuote("");
  }

  function handleManualRefresh() {
    setNotice(null);
    setReloadNonce((value) => value + 1);
  }

  function handleReloadLatest() {
    forceReloadRef.current = true;
    setReloadNonce((value) => value + 1);
  }

  async function handleSave() {
    if (readOnly) return;
    if (!selectedId) {
      setError("请先选择或新建页面。");
      return;
    }
    setSaving(true);
    setError(null);
    setNotice(null);
    const page: WikiPage = {
      id: selectedId,
      title: title.trim() || "未命名页面",
      body,
      evidence,
    };
    const basePages = pages.filter(
      (item) => item.id === selectedId || !extraPages.some((extra) => extra.id === item.id),
    );
    const merged = basePages.some((item) => item.id === selectedId)
      ? basePages.map((item) => (item.id === selectedId ? page : item))
      : [...basePages, page];
    try {
      const result = await apiClient.savePages(kbId, currentRevision, merged);
      const savedPage = result.pages.find((item) => item.id === selectedId) ?? page;
      setPages(result.pages);
      const nextRev = typeof result.revision === "number" ? result.revision : currentRevision + 1;
      setCurrentRevision(nextRev);
      currentRevisionRef.current = nextRev;
      setExtraPages((prev) => prev.filter((extra) => extra.id !== selectedId));
      setDirtyForms((prev) => {
        if (!(selectedId in prev)) return prev;
        const next = { ...prev };
        delete next[selectedId];
        return next;
      });
      setTitle(savedPage.title);
      setBody(savedPage.body);
      setEvidence(cloneEvidence(savedPage.evidence));
      setConflict(false);
      setNotice("页面草稿已保存。");
      await onChanged();
    } catch (err) {
      if (err instanceof ApiClientError && err.status === 409) {
        setConflict(true);
        setError(
          `草稿已被其他操作更新${
            err.currentRevision !== null ? `（服务端最新修订 ${err.currentRevision}）` : ""
          }。本地未保存修改已保留，请手动重新加载最新草稿后再保存。`,
        );
      } else {
        setError(errorMessage(err));
      }
    } finally {
      setSaving(false);
    }
  }

  return (
    <section className="panel" aria-label="Wiki 维护">
      <div className="panel-heading">
        <div>
          <h2>Wiki</h2>
          <p className="muted">维护带来源引用的知识页面。页面草稿会随知识版本一起发布。</p>
        </div>
        <div className="button-row">
          <button type="button" className="ghost" onClick={handleManualRefresh} disabled={loading}>
            {loading ? "加载中…" : "刷新页面"}
          </button>
          {!readOnly ? <button type="button" onClick={startNewPage}>新建页面</button> : null}
        </div>
      </div>

      {readOnly ? (
        <p className="hint-text">当前角色仅可查看 Wiki 页面，编辑与保存需所有者或编辑者权限。</p>
      ) : null}
      {error ? <p id="wiki-panel-error" className="error-text" role="alert">{error}</p> : null}
      {conflict ? (
        <div className="button-row">
          <button type="button" className="ghost small" onClick={handleReloadLatest} disabled={loading}>
            重新加载最新草稿
          </button>
        </div>
      ) : null}
      {notice ? <p className="notice-text" role="status">{notice}</p> : null}
      {dirty ? (
        <p className="hint-text">
          {baseRevisionOutdated
            ? "知识库基准修订已更新（当前表单有未保存修改）"
            : "当前表单有未保存修改，切换视图或刷新页面后仍可继续编辑。"}
        </p>
      ) : null}
      <ConfirmedKnowledgeSummary graph={graph} />

      <div className="wiki-layout">
        <aside className="wiki-list" aria-label="页面列表">
          <h3>页面（{pages.length}）</h3>
          {pages.length === 0 ? (
            <p className="empty-hint">尚无 Wiki 页面，点击“新建页面”开始维护。</p>
          ) : (
            <ul className="nav-list">
              {pages.map((page) => (
                <li key={page.id}>
                  <button
                    type="button"
                    className={page.id === selectedId ? "nav-item active" : "nav-item"}
                    onClick={() => handleSelectPage(page)}
                  >
                    <span>{page.title || "未命名页面"}</span>
                    <small className="mono">{page.id}</small>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </aside>

        <div className="wiki-editor">
          {selectedId ? (
            <>
              <label className="field">
                <span>页面标题</span>
                <input
                  readOnly={readOnly}
                  aria-label="页面标题"
                  required
                  value={title}
                  onChange={(event) => handleTitleChange(event.target.value)}
                  placeholder="输入页面标题"
                />
              </label>
              {readOnly ? (
                <div className="button-row wiki-body-view-bar" role="group" aria-label="正文显示方式">
                  <button type="button" className={bodyView === "source" ? "small" : "ghost small"} aria-pressed={bodyView === "source"} onClick={() => setBodyView("source")}>正文源码</button>
                  <button type="button" className={bodyView === "reading" ? "small" : "ghost small"} aria-pressed={bodyView === "reading"} onClick={() => setBodyView("reading")}>阅读视图</button>
                </div>
              ) : null}
              {readOnly && bodyView === "reading" ? (
                <div className="wiki-plain-text" aria-label="页面阅读视图">{body || "（空白页面）"}</div>
              ) : (
                <label className="field">
                  <span>页面正文</span>
                  <textarea
                    readOnly={readOnly}
                    aria-label="页面正文"
                    className="body-editor"
                    value={body}
                    onChange={(event) => handleBodyChange(event.target.value)}
                    placeholder="使用 Markdown 编写页面内容"
                  />
                </label>
              )}

              <div className="evidence-editor">
                <h3>来源引用（{evidence.length}）</h3>
                {evidence.length === 0 ? (
                  <p className="empty-hint">此页面暂无来源引用。</p>
                ) : (
                  <ul className="card-list compact">
                    {evidence.map((item, index) => (
                      <li key={`${item.document_id}-${index}`} className="item-card">
                        <div className="item-card-head">
                          <strong className="mono">{item.document_id}</strong>
                          {!readOnly ? <button
                            type="button"
                            className="ghost small"
                            onClick={() => {
                              const nextEvidence = evidence.filter((_, i) => i !== index);
                              setEvidence(nextEvidence);
                              recordDirtyForm({ evidence: nextEvidence });
                            }}
                          >
                            移除
                          </button> : null}
                        </div>
                        {item.location ? <p className="muted">位置：{item.location}</p> : null}
                        {item.quote ? <blockquote>{item.quote}</blockquote> : null}
                      </li>
                    ))}
                  </ul>
                )}
                {!readOnly ? <div className="evidence-form">
                  <label className="field">
                    <span>证据文档标识</span>
                    <input
                      aria-label="证据文档标识"
                      list="wiki-doc-ids"
                      required
                      aria-invalid={error === "请填写证据文档标识。" ? true : undefined}
                      aria-describedby={error === "请填写证据文档标识。" ? "wiki-panel-error" : undefined}
                      value={docId}
                      onChange={(event) => setDocId(event.target.value)}
                      placeholder="选择或输入文档标识"
                    />
                    <datalist id="wiki-doc-ids">
                      {documents.map((doc) => (
                        <option key={doc.id} value={doc.id}>
                          {doc.title || doc.filename || doc.id}（{doc.id}）
                        </option>
                      ))}
                    </datalist>
                  </label>
                  <label className="field">
                    <span>证据位置</span>
                    <input
                      aria-label="证据位置"
                      value={location}
                      onChange={(event) => setLocation(event.target.value)}
                      placeholder="页/段/字符区间"
                    />
                  </label>
                  <label className="field">
                    <span>证据摘录</span>
                    <input
                      aria-label="证据摘录"
                      value={quote}
                      onChange={(event) => setQuote(event.target.value)}
                      placeholder="原文摘录"
                    />
                  </label>
                  <button type="button" className="ghost" onClick={addEvidence}>添加证据引用</button>
                </div> : null}
              </div>

              {!readOnly ? <div className="button-row">
                <button type="button" className="primary" onClick={() => void handleSave()} disabled={saving}>
                  {saving ? "保存中…" : "保存页面草稿"}
                </button>
                <span className="muted">当前基准修订：{currentRevision}</span>
              </div> : null}
            </>
          ) : (
            <p className="empty-hint">选择左侧页面进行编辑，或新建页面。</p>
          )}
        </div>
      </div>
    </section>
  );
}
