import { useCallback, useEffect, useState } from "react";
import { errorMessage, type KnowledgeApi } from "../api";
import type { GraphDraft, WikiEvidence, WikiPage } from "../types";

interface WikiPanelProps {
  apiClient: KnowledgeApi;
  kbId: string;
  revision: number;
  readOnly?: boolean;
  graph?: GraphDraft;
  onChanged: () => Promise<void> | void;
}

function newPageId(): string {
  return `page-${Date.now().toString(36)}-${Math.floor(Math.random() * 10000)}`;
}

function graphLabel(value: unknown, fallback: string): string {
  return typeof value === "string" && value.trim() ? value : fallback;
}

function ConfirmedKnowledgeSummary({ graph }: { graph?: GraphDraft }) {
  const entities = graph?.entities ?? [];
  const relations = graph?.relations ?? [];
  const claims = graph?.claims ?? [];
  const entityNames = new Map(
    entities.map((entity) => [String(entity.id ?? ""), graphLabel(entity.name ?? entity.label, String(entity.id ?? "实体"))]),
  );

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
        <div className="wiki-auto-summary-grid">
          <div>
            <h4>实体</h4>
            {entities.length === 0 ? <p className="muted">暂无已确认实体</p> : (
              <ul className="wiki-summary-list">
                {entities.map((entity, index) => {
                  const id = String(entity.id ?? `entity-${index + 1}`);
                  return <li key={id}><strong>{graphLabel(entity.name ?? entity.label, id)}</strong><span>{graphLabel(entity.type, "未分类")}</span></li>;
                })}
              </ul>
            )}
          </div>
          <div>
            <h4>关系</h4>
            {relations.length === 0 ? <p className="muted">暂无已确认关系</p> : (
              <ul className="wiki-summary-list">
                {relations.map((relation, index) => {
                  const id = String(relation.id ?? `relation-${index + 1}`);
                  const source = String(relation.source ?? "?");
                  const target = String(relation.target ?? "?");
                  return <li key={id}><strong>{entityNames.get(source) ?? source} → {entityNames.get(target) ?? target}</strong><span>{graphLabel(relation.kind ?? relation.relation, id)}</span></li>;
                })}
              </ul>
            )}
          </div>
          <div>
            <h4>断言</h4>
            {claims.length === 0 ? <p className="muted">暂无已确认断言</p> : (
              <ul className="wiki-summary-list">
                {claims.map((claim, index) => {
                  const id = String(claim.id ?? `claim-${index + 1}`);
                  return <li key={id}><strong>{graphLabel(claim.text ?? claim.statement, id)}</strong></li>;
                })}
              </ul>
            )}
          </div>
        </div>
      )}
    </section>
  );
}

export function WikiPanel({ apiClient, kbId, revision, readOnly = false, graph, onChanged }: WikiPanelProps) {
  const [pages, setPages] = useState<WikiPage[]>([]);
  const [currentRevision, setCurrentRevision] = useState(revision);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [title, setTitle] = useState("");
  const [body, setBody] = useState("");
  const [evidence, setEvidence] = useState<WikiEvidence[]>([]);
  const [docId, setDocId] = useState("");
  const [location, setLocation] = useState("");
  const [quote, setQuote] = useState("");
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const selectPage = useCallback((page: WikiPage) => {
    setSelectedId(page.id);
    setTitle(page.title);
    setBody(page.body);
    setEvidence(page.evidence ?? []);
  }, []);

  const loadPages = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const result = await apiClient.getPages(kbId);
      setPages(result.pages);
      setCurrentRevision(result.revision ?? revision);
      if (result.pages.length > 0) {
        const stillThere = result.pages.find((page) => page.id === selectedId);
        selectPage(stillThere ?? result.pages[0]);
      } else {
        setSelectedId(null);
        setTitle("");
        setBody("");
        setEvidence([]);
      }
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  }, [apiClient, kbId, revision, selectedId, selectPage]);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    apiClient
      .getPages(kbId)
      .then((result) => {
        if (cancelled) return;
        setPages(result.pages);
        setCurrentRevision(result.revision ?? revision);
        if (result.pages.length > 0) {
          const first = result.pages[0];
          setSelectedId(first.id);
          setTitle(first.title);
          setBody(first.body);
          setEvidence(first.evidence ?? []);
        }
      })
      .catch((err) => {
        if (!cancelled) setError(errorMessage(err));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [apiClient, kbId, revision]);

  function startNewPage() {
    const page: WikiPage = { id: newPageId(), title: "", body: "", evidence: [] };
    setPages((prev) => [...prev, page]);
    setSelectedId(page.id);
    setTitle("");
    setBody("");
    setEvidence([]);
    setError(null);
    setNotice("已新建页面草稿，填写后保存。");
  }

  function addEvidence() {
    if (!docId.trim()) {
      setError("请填写证据文档标识。");
      return;
    }
    setError(null);
    setEvidence((prev) => [
      ...prev,
      {
        document_id: docId.trim(),
        location: location.trim() || undefined,
        quote: quote.trim() || undefined,
      },
    ]);
    setDocId("");
    setLocation("");
    setQuote("");
  }

  async function handleSave() {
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
    const merged = pages.some((item) => item.id === selectedId)
      ? pages.map((item) => (item.id === selectedId ? page : item))
      : [...pages, page];
    try {
      const result = await apiClient.savePages(kbId, currentRevision, merged);
      setPages(result.pages);
      setCurrentRevision(result.revision ?? currentRevision + 1);
      setNotice("页面草稿已保存。");
      await onChanged();
    } catch (err) {
      setError(errorMessage(err));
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
          <button type="button" className="ghost" onClick={() => void loadPages()} disabled={loading}>
            {loading ? "加载中…" : "刷新页面"}
          </button>
          {!readOnly ? <button type="button" onClick={startNewPage}>新建页面</button> : null}
        </div>
      </div>

      {error ? <p className="error-text" role="alert">{error}</p> : null}
      {notice ? <p className="notice-text" role="status">{notice}</p> : null}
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
                    onClick={() => selectPage(page)}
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
                  value={title}
                  onChange={(event) => setTitle(event.target.value)}
                  placeholder="输入页面标题"
                />
              </label>
              <label className="field">
                <span>页面正文</span>
                <textarea
                  readOnly={readOnly}
                  aria-label="页面正文"
                  className="body-editor"
                  value={body}
                  onChange={(event) => setBody(event.target.value)}
                  placeholder="使用 Markdown 编写页面内容"
                />
              </label>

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
                            onClick={() => setEvidence((prev) => prev.filter((_, i) => i !== index))}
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
                      value={docId}
                      onChange={(event) => setDocId(event.target.value)}
                      placeholder="文档标识"
                    />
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
