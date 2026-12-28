import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent, type ReactNode } from "react";
import { ArrowUp, Plus } from "lucide-react";
import { errorMessage, type KnowledgeApi } from "../api";
import type { EvidenceItem, PublishedSource, QueryBlock, QueryResponse } from "../types";

interface QueryPanelProps {
  apiClient: KnowledgeApi;
  kbId: string;
}

const ANSWER_STATUS_LABELS: Record<string, string> = {
  answered: "已回答",
  answered_with_caveats: "已回答（有提示）",
  insufficient_evidence: "证据不足",
  conflict: "证据冲突",
  uninitialized: "尚未发布",
  ok: "已回答",
  error: "回答失败",
};

function formatCharRange(item: EvidenceItem): string {
  if (item.charStart === undefined && item.charEnd === undefined) return "未标注";
  if (item.charStart !== undefined && item.charEnd !== undefined) {
    return `${item.charStart} - ${item.charEnd}`;
  }
  return String(item.charStart ?? item.charEnd);
}

function evidenceLocationLabel(item: EvidenceItem): string | undefined {
  if (item.location) return item.location;
  if (item.page !== undefined && item.page !== null) return `第 ${item.page} 页`;
  return undefined;
}

function stringList(value: unknown): string[] {
  return Array.isArray(value)
    ? value.filter((item): item is string => typeof item === "string")
    : [];
}

function recordList(value: unknown): Array<Record<string, unknown>> {
  return Array.isArray(value)
    ? value.filter(
        (item): item is Record<string, unknown> =>
          typeof item === "object" && item !== null && !Array.isArray(item),
      )
    : [];
}

const SOURCE_CONTEXT_CHARS = 1500;

function SourceViewer({ source }: { source: { text: string; title: string; start: number; end: number } }) {
  const [expanded, setExpanded] = useState(false);
  const preRef = useRef<HTMLPreElement | null>(null);
  const markRef = useRef<HTMLElement | null>(null);

  const totalLength = source.text.length;
  const safeStart = Math.min(Math.max(0, source.start), totalLength);
  const safeEnd = Math.min(Math.max(safeStart, source.end), totalLength);
  const viewStart = expanded ? 0 : Math.max(0, safeStart - SOURCE_CONTEXT_CHARS);
  const viewEnd = expanded ? totalLength : Math.min(totalLength, safeEnd + SOURCE_CONTEXT_CHARS);
  const canToggle = totalLength > SOURCE_CONTEXT_CHARS * 2;

  // 在 pre 容器内部滚动定位到 mark，不连带滚动外层页面
  useEffect(() => {
    const pre = preRef.current;
    const mark = markRef.current;
    if (!pre || !mark) return;
    const relativeTop =
      mark.getBoundingClientRect().top - pre.getBoundingClientRect().top + pre.scrollTop;
    pre.scrollTop = Math.max(0, relativeTop - pre.clientHeight / 2);
  }, [source, expanded]);

  return (
    <div className="source-viewer" aria-label="发布版本原文">
      <div className="source-viewer-head">
        <h4>{source.title}</h4>
        {canToggle ? (
          <button type="button" className="ghost small" onClick={() => setExpanded((value) => !value)}>
            {expanded ? "收起为上下文片段" : "展开全文"}
          </button>
        ) : null}
      </div>
      <pre ref={preRef}>
        {viewStart > 0 ? `…（前文省略 ${viewStart} 字符）…\n` : null}
        {source.text.slice(viewStart, safeStart)}
        <mark ref={markRef}>{source.text.slice(safeStart, safeEnd)}</mark>
        {source.text.slice(safeEnd, viewEnd)}
        {viewEnd < totalLength ? `\n…（后文省略 ${totalLength - viewEnd} 字符）…` : null}
      </pre>
    </div>
  );
}

export function QueryPanel({ apiClient, kbId }: QueryPanelProps) {
  const [question, setQuestion] = useState("");
  const [askedQuestion, setAskedQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [activeEvidence, setActiveEvidence] = useState<number | null>(null);
  const [source, setSource] = useState<{ text: string; title: string; start: number; end: number } | null>(null);
  const [loadingSource, setLoadingSource] = useState(false);
  const [sourceError, setSourceError] = useState<string | null>(null);
  const [suggestions, setSuggestions] = useState<string[]>([]);
  const sourceRequestRef = useRef(0);
  const sourceCacheRef = useRef(new Map<string, Promise<PublishedSource>>());

  useEffect(() => {
    let current = true;
    void apiClient.getQuerySuggestions(kbId).then(
      (questions) => {
        if (current) setSuggestions(questions);
      },
      () => {
        if (current) setSuggestions([]);
      },
    );
    return () => {
      current = false;
    };
  }, [apiClient, kbId]);

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    const trimmed = question.trim();
    if (!trimmed) {
      setError("请输入问题。");
      return;
    }
    setAsking(true);
    setError(null);
    try {
      const response = await apiClient.query(kbId, trimmed);
      sourceRequestRef.current += 1;
      setResult(response);
      setAskedQuestion(trimmed);
      setActiveEvidence(null);
      setSource(null);
      setSourceError(null);
      setLoadingSource(false);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setAsking(false);
    }
  }

  function selectEvidence(index: number) {
    sourceRequestRef.current += 1;
    setActiveEvidence(index);
    setSource(null);
    setSourceError(null);
    setLoadingSource(false);
  }

  async function openOriginal(item: EvidenceItem) {
    if (!result?.version || !item.sourceId || item.charStart == null || item.charEnd == null) return;
    const version = result.version;
    const requestId = sourceRequestRef.current + 1;
    sourceRequestRef.current = requestId;
    setLoadingSource(true);
    setSourceError(null);
    try {
      const cacheKey = `${kbId}:${version}:${item.sourceId}`;
      let cached = sourceCacheRef.current.get(cacheKey);
      if (!cached) {
        cached = apiClient.getPublishedSource(kbId, version, item.sourceId);
        sourceCacheRef.current.set(cacheKey, cached);
        cached.catch(() => {
          // 请求失败时清除缓存，下次点击可重试
          if (sourceCacheRef.current.get(cacheKey) === cached) {
            sourceCacheRef.current.delete(cacheKey);
          }
        });
      }
      const document = await cached;
      if (sourceRequestRef.current !== requestId) return;
      setSource({ text: document.text, title: document.title, start: item.charStart, end: item.charEnd });
    } catch (err) {
      if (sourceRequestRef.current !== requestId) return;
      setSourceError(errorMessage(err));
    } finally {
      if (sourceRequestRef.current === requestId) setLoadingSource(false);
    }
  }

  const selected =
    activeEvidence !== null && result ? result.evidence[activeEvidence] ?? null : null;

  const evidenceIndex = new Map<string, { item: EvidenceItem; index: number }>();
  result?.evidence.forEach((item, index) => {
    if (item.id) evidenceIndex.set(item.id, { item, index });
  });
  const blocks = result?.blocks ?? [];
  const hasSummaryBlock = blocks.some((block) => {
    const raw = block as Record<string, unknown>;
    return block.type === "summary" && typeof raw.text === "string" && raw.text.trim().length > 0;
  });

  function renderEvidenceRefs(ids: string[]): ReactNode {
    return ids.map((id) => {
      const match = evidenceIndex.get(id);
      if (!match) return null;
      return (
        <button
          type="button"
          className="evidence-ref"
          key={id}
          onClick={() => selectEvidence(match.index)}
        >
          {id}
        </button>
      );
    });
  }

  function renderTableBlock(
    blockType: "table" | "comparison",
    raw: Record<string, unknown>,
    blockKey: string,
  ): ReactNode {
    const columns = stringList(raw.columns);
    const rows = recordList(raw.rows).filter((row) =>
      stringList(row.evidence_ids).some((id) => evidenceIndex.has(id)),
    );
    if (columns.length === 0 || rows.length === 0) return null;
    const defaultTitle = blockType === "comparison" ? "对比要点" : "资料要点";
    const title = typeof raw.title === "string" && raw.title ? raw.title : defaultTitle;
    return (
      <div className={`answer-block ${blockType}-block`} key={blockKey} aria-label={defaultTitle}>
        <h4>{title}</h4>
        <div className="table-scroll" role="region" aria-label={`${title}数据表`} tabIndex={0}>
          <table className="block-table">
            <caption className="visually-hidden">{title}</caption>
            <thead>
              <tr>
                {columns.map((column, columnIndex) => (
                  <th key={`${column}-${columnIndex}`} scope="col">{column}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row, rowIndex) => {
                const cells = stringList(row.cells);
                const evidenceIds = stringList(row.evidence_ids).filter((id) => evidenceIndex.has(id));
                return (
                  <tr key={`row-${rowIndex}`}>
                    {columns.map((_, cellIndex) => (
                      <td key={`cell-${cellIndex}`}>
                        {cellIndex === columns.length - 1 && evidenceIds.length > 0
                          ? renderEvidenceRefs(evidenceIds)
                          : cells[cellIndex] ?? ""}
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    );
  }

  function renderBlock(block: QueryBlock, index: number): ReactNode {
    const raw = block as Record<string, unknown>;
    if (block.type === "summary") {
      const summaryText = typeof raw.text === "string" ? raw.text : "";
      if (!summaryText.trim()) return null;
      return (
        <p className="answer-text" key={`block-${index}`}>
          {summaryText}
        </p>
      );
    }
    if (block.type === "evidence") {
      const matched = stringList(raw.evidence_ids)
        .map((id) => evidenceIndex.get(id))
        .filter((entry): entry is { item: EvidenceItem; index: number } => Boolean(entry));
      if (matched.length === 0) return null;
      const title = typeof raw.title === "string" && raw.title ? raw.title : "引用证据";
      return (
        <div className="answer-block evidence-block" key={`block-${index}`} aria-label="结构化证据引用">
          <h4>{title}</h4>
          <ul className="block-evidence-list">
            {matched.map(({ item, index: evidenceIdx }) => (
              <li key={`${item.id ?? "evidence"}-${evidenceIdx}`}>
                <button
                  type="button"
                  className={activeEvidence === evidenceIdx ? "evidence-ref active" : "evidence-ref"}
                  aria-pressed={activeEvidence === evidenceIdx}
                  onClick={() => selectEvidence(evidenceIdx)}
                >
                  {item.id ? `${item.id} · ` : ""}
                  {item.documentTitle || item.documentId || `证据 ${evidenceIdx + 1}`}
                </button>
              </li>
            ))}
          </ul>
        </div>
      );
    }
    if (block.type === "graph_path") {
      const nodes = recordList(raw.nodes);
      const visibleEdges = recordList(raw.edges)
        .map((edge, edgeIndex) => ({
          edge,
          edgeIndex,
          evidenceIds: stringList(edge.evidence_ids).filter((id) => evidenceIndex.has(id)),
        }))
        .filter(({ evidenceIds }) => evidenceIds.length > 0);
      if (visibleEdges.length === 0) return null;
      const nodeNames = new Map<string, string>();
      for (const node of nodes) {
        const id = typeof node.id === "string" ? node.id : "";
        if (!id) continue;
        nodeNames.set(id, typeof node.name === "string" && node.name ? node.name : id);
      }
      const nodeLabel = (idValue: unknown, fallback: unknown) => {
        const id = typeof idValue === "string" ? idValue : "";
        if (id && nodeNames.has(id)) return nodeNames.get(id) as string;
        if (typeof fallback === "string" && fallback) return fallback;
        return id || "未命名实体";
      };
      const isNeighborhood = raw.scope === "neighborhood";
      const heading = isNeighborhood ? "关系邻域" : "关系路径";
      const note =
        typeof raw.note === "string" && raw.note
          ? raw.note
          : isNeighborhood
            ? "当前展示为命中实体的有界关系邻域，不代表两个实体之间的完整路径。"
            : undefined;
      return (
        <div className="answer-block graph-path-block" key={`block-${index}`} aria-label={heading}>
          <div className="item-card-head">
            <h4>{heading}</h4>
            {raw.truncated === true ? <span className="badge">结果已截断</span> : null}
          </div>
          {note ? <p className="muted graph-scope-note">{note}</p> : null}
          <ul className="graph-path-list">
            {visibleEdges.map(({ edge, edgeIndex, evidenceIds }) => {
              const sourceLabel = nodeLabel(edge.source, edge.source_name);
              const targetLabel = nodeLabel(edge.target, edge.target_name);
              const kind = typeof edge.kind === "string" && edge.kind ? edge.kind : "关系";
              return (
                <li key={typeof edge.id === "string" && edge.id ? edge.id : `edge-${edgeIndex}`}>
                  <span>{sourceLabel}</span>
                  <span className="muted">{` —${kind}→ `}</span>
                  <span>{targetLabel}</span>
                  {renderEvidenceRefs(evidenceIds)}
                </li>
              );
            })}
          </ul>
        </div>
      );
    }
    if (block.type === "table" || block.type === "comparison") {
      const blockType = block.type === "comparison" ? "comparison" : "table";
      return renderTableBlock(blockType, raw, `block-${index}`);
    }
    return null;
  }

  function handleComposerKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      event.currentTarget.form?.requestSubmit();
    }
  }

  const versionText = result?.version
    ? `绑定版本：${result.version}`
    : "未绑定发布版本";

  return (
    <section className="panel query-panel" aria-label="知识问答">
      <div className={result ? "query-wrap" : "query-wrap query-wrap-single"}>
        <div className="thread-column">
          {result ? (
            <div className="thread">
              {askedQuestion ? <div className="user-turn">{askedQuestion}</div> : null}
              <div className="assistant-turn answer-card" aria-label="回答">
                <div className="who">
                  <span className="assistant-spark" aria-hidden="true">
                    <svg viewBox="0 0 24 24" width="12" height="12" focusable="false">
                      <path d="M12 2.5c.7 5.4 3.1 8.8 8.5 9.5-5.4.7-7.8 4.1-8.5 9.5-.7-5.4-3.1-8.8-8.5-9.5 5.4-.7 7.8-4.1 8.5-9.5Z" fill="currentColor" />
                    </svg>
                  </span>
                  <span className="who-meta">
                    <span>{versionText}</span>
                    {result.status ? (
                      <span className="answer-status">{` · ${ANSWER_STATUS_LABELS[result.status] ?? result.status}`}</span>
                    ) : null}
                  </span>
                </div>
                <div className="answer-prose">
                  <h3>回答</h3>
                  {!hasSummaryBlock ? (
                    <p className="answer-text">{result.answer || "未返回回答内容。"}</p>
                  ) : null}
                  {blocks.map((block, index) => renderBlock(block, index))}
                </div>
                {result.evidence.length > 0 ? (
                  <div className="evidence-row" aria-label="来源引用">
                    {result.evidence.map((item, index) => (
                      <button
                        type="button"
                        key={item.id ?? `ref-${index}`}
                        className={activeEvidence === index ? "ev-chip active" : "ev-chip"}
                        aria-label={`定位引用 ${index + 1}`}
                        aria-pressed={activeEvidence === index}
                        onClick={() => selectEvidence(index)}
                      >
                        [{index + 1}] {item.id ?? `证据 ${index + 1}`}
                      </button>
                    ))}
                  </div>
                ) : null}
                {result.notices && result.notices.length > 0 ? (
                  <ul className="notice-list">
                    {result.notices.map((notice, index) => (
                      <li key={`${index}-${notice}`}>{notice}</li>
                    ))}
                  </ul>
                ) : null}
              </div>
            </div>
          ) : (
            <div className="query-empty">
              <h3>基于已发布知识版本提问</h3>
              <p>
                问答固定检索当前发布版本，不混入未发布草稿。回答中的每条引用都可以定位到具体资料的页、段与字符区间。
              </p>
            </div>
          )}

          <form className="composer" noValidate onSubmit={handleSubmit}>
            <div className="composer-top">
              <span className="composer-plus" aria-hidden="true">
                <Plus size={14} strokeWidth={1.5} />
              </span>
              <textarea
                aria-label="问题"
                required
                aria-invalid={error ? true : undefined}
                aria-describedby={error ? "query-panel-error" : undefined}
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                onKeyDown={handleComposerKeyDown}
                placeholder="继续提问，回答仅检索当前发布版本…"
                rows={2}
              />
            </div>
            {error ? <p id="query-panel-error" className="error-text" role="alert">{error}</p> : null}
            <div className="composer-bar">
              <span className="composer-meta">
                {result ? versionText : "绑定发布版本检索"} · {asking ? "正在检索证据…" : "Enter 发送，Shift + Enter 换行"}
              </span>
              <button
                type="submit"
                className="send-btn"
                aria-label="提问"
                title={asking ? "检索中…" : "提问"}
                disabled={asking}
              >
                <ArrowUp size={18} strokeWidth={2} aria-hidden="true" />
              </button>
            </div>
            {suggestions.length > 0 ? (
              <div className="c-suggestions" aria-label="候选问题">
                {suggestions.map((suggestion) => (
                  <button
                    type="button"
                    className="suggestion-chip query-suggestion"
                    key={suggestion}
                    onClick={() => setQuestion(suggestion)}
                  >
                    {suggestion}
                  </button>
                ))}
              </div>
            ) : null}
          </form>
        </div>

        {result ? (
          <aside className="evidence-section" aria-label="证据原文侧栏">
            <h3>引用证据（{result.evidence.length}）</h3>
            {result.evidence.length === 0 ? (
              <p className="empty-hint">
                当前回答没有可定位的证据。请确认已导入资料并发布知识版本。
              </p>
            ) : (
              <ul className="evidence-list">
                {result.evidence.map((item, index) => (
                  <li key={item.id ?? index}>
                    <button
                      type="button"
                      className={activeEvidence === index ? "evidence-card active" : "evidence-card"}
                      aria-pressed={activeEvidence === index}
                      onClick={() => selectEvidence(index)}
                    >
                      <strong>{item.documentTitle || item.documentId || `证据 ${index + 1}`}</strong>
                      {evidenceLocationLabel(item) ? (
                        <span className="muted">{evidenceLocationLabel(item)}</span>
                      ) : null}
                      {item.quote ? <span className="quote-preview">{item.quote}</span> : null}
                    </button>
                  </li>
                ))}
              </ul>
            )}

            {selected ? (
              <div className="locator-card" aria-label="证据定位">
                <h4>证据定位</h4>
                <dl className="meta-grid">
                  <div><dt>文档标识</dt><dd className="mono">{selected.documentId ?? "未标注"}</dd></div>
                  <div><dt>文档标题</dt><dd>{selected.documentTitle ?? "未标注"}</dd></div>
                  <div><dt>来源版本</dt><dd className="mono">{selected.version ?? "未标注"}</dd></div>
                  <div><dt>页码</dt><dd>{selected.page !== undefined && selected.page !== null ? String(selected.page) : "未标注"}</dd></div>
                  <div><dt>字符区间</dt><dd className="mono">{formatCharRange(selected)}</dd></div>
                  <div><dt>位置</dt><dd>{evidenceLocationLabel(selected) ?? "未标注"}</dd></div>
                </dl>
                {selected.quote ? (
                  <blockquote className="locator-quote">{selected.quote}</blockquote>
                ) : null}
                {selected.sourceId && selected.charStart != null && selected.charEnd != null ? (
                  <button type="button" disabled={loadingSource} onClick={() => void openOriginal(selected)}>
                    {loadingSource ? "正在打开原文…" : "打开发布版本原文"}
                  </button>
                ) : null}
                {sourceError ? <p className="error-text" role="alert">{sourceError}</p> : null}
                {source ? <SourceViewer source={source} /> : null}
              </div>
            ) : null}
          </aside>
        ) : null}
      </div>
    </section>
  );
}
