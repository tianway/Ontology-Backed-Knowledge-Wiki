import { useEffect, useState, type FormEvent } from "react";
import { errorMessage, type KnowledgeApi } from "../api";
import type { EvidenceItem, QueryResponse } from "../types";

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

export function QueryPanel({ apiClient, kbId }: QueryPanelProps) {
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [activeEvidence, setActiveEvidence] = useState<number | null>(null);
  const [source, setSource] = useState<{ text: string; title: string; start: number; end: number } | null>(null);
  const [loadingSource, setLoadingSource] = useState(false);
  const [sourceError, setSourceError] = useState<string | null>(null);
  const [suggestions, setSuggestions] = useState<string[]>([]);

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
      setResult(response);
      setActiveEvidence(null);
      setSource(null);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setAsking(false);
    }
  }

  async function openOriginal(item: EvidenceItem) {
    if (!result?.version || !item.sourceId || item.charStart == null || item.charEnd == null) return;
    setLoadingSource(true);
    setSourceError(null);
    try {
      const document = await apiClient.getPublishedSource(kbId, result.version, item.sourceId);
      setSource({ text: document.text, title: document.title, start: item.charStart, end: item.charEnd });
    } catch (err) {
      setSourceError(errorMessage(err));
    } finally {
      setLoadingSource(false);
    }
  }

  const selected =
    activeEvidence !== null && result ? result.evidence[activeEvidence] ?? null : null;

  return (
    <section className="panel" aria-label="知识问答">
      <div className="panel-heading">
        <div>
          <h2>问答</h2>
          <p className="muted">问答固定在一个发布版本上，回答中的引用可定位到具体资料的页、段与字符区间。</p>
        </div>
      </div>

      {suggestions.length > 0 ? (
        <div className="query-suggestions" aria-label="候选问题">
          <span>候选问题</span>
          <div>
            {suggestions.map((suggestion) => (
              <button
                type="button"
                className="query-suggestion"
                key={suggestion}
                onClick={() => setQuestion(suggestion)}
              >
                {suggestion}
              </button>
            ))}
          </div>
        </div>
      ) : null}

      <form className="query-form" onSubmit={handleSubmit}>
        <label className="field">
          <span>问题</span>
          <textarea
            aria-label="问题"
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            placeholder="输入要查询的问题"
            rows={3}
          />
        </label>
        <button className="primary" type="submit" disabled={asking}>
          {asking ? "检索中…" : "提问"}
        </button>
      </form>

      {error ? <p className="error-text" role="alert">{error}</p> : null}

      {result ? (
        <div className="answer-layout">
          <div className="answer-card" aria-label="回答">
            <div className="item-card-head">
              <h3>回答</h3>
              <div className="status-chips">
                {result.status ? (
                  <span className="badge">{ANSWER_STATUS_LABELS[result.status] ?? result.status}</span>
                ) : null}
                <span className="badge">
                  {result.version ? `绑定版本：${result.version}` : "未绑定发布版本"}
                </span>
              </div>
            </div>
            <p className="answer-text">{result.answer || "未返回回答内容。"}</p>
            {result.notices && result.notices.length > 0 ? (
              <ul className="notice-list">
                {result.notices.map((notice, index) => (
                  <li key={`${index}-${notice}`}>{notice}</li>
                ))}
              </ul>
            ) : null}
          </div>

          <div className="evidence-section">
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
                      onClick={() => setActiveEvidence(index)}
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
                {source ? (
                  <div className="source-viewer" aria-label="发布版本原文">
                    <h4>{source.title}</h4>
                    <pre>{source.text.slice(0, source.start)}<mark>{source.text.slice(source.start, source.end)}</mark>{source.text.slice(source.end)}</pre>
                  </div>
                ) : null}
              </div>
            ) : null}
          </div>
        </div>
      ) : null}
    </section>
  );
}
