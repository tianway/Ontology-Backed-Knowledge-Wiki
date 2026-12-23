import { useCallback, useEffect, useState } from "react";
import { errorMessage, type KnowledgeApi } from "../api";
import type { CandidateRecord, JobRecord } from "../types";

interface CandidatesPanelProps {
  apiClient: KnowledgeApi;
  kbId: string;
  revision: number;
  ontologyVersion: string | null;
  jobs: JobRecord[];
  onChanged: () => Promise<void> | void;
}

function kindLabel(candidate: CandidateRecord): string {
  const kind = (candidate.kind ?? "").toLowerCase();
  if (kind === "entity" || kind === "实体") return "实体候选";
  if (kind === "relation" || kind === "关系") return "关系候选";
  if (kind === "claim" || kind === "断言") return "断言候选";
  return candidate.kind || "候选";
}

function formatCharRange(item: {
  charStart?: number;
  charEnd?: number;
}): string | undefined {
  if (item.charStart !== undefined && item.charEnd !== undefined) {
    return `${item.charStart} - ${item.charEnd}`;
  }
  if (item.charStart !== undefined) return String(item.charStart);
  if (item.charEnd !== undefined) return String(item.charEnd);
  return undefined;
}

export function CandidatesPanel({
  apiClient,
  kbId,
  revision,
  ontologyVersion,
  jobs,
  onChanged,
}: CandidatesPanelProps) {
  const [candidates, setCandidates] = useState<CandidateRecord[]>([]);
  const [loading, setLoading] = useState(false);
  const [extracting, setExtracting] = useState(false);
  const [extractJobs, setExtractJobs] = useState<JobRecord[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [expandedEvidence, setExpandedEvidence] = useState<string | null>(null);

  useEffect(() => {
    setExtractJobs(
      jobs.filter(
        (job) => job.kind === "extract" && (job.state === "queued" || job.state === "building"),
      ),
    );
  }, [jobs]);

  const loadCandidates = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const list = await apiClient.listCandidates(kbId);
      setCandidates(list);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  }, [apiClient, kbId]);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    apiClient
      .listCandidates(kbId)
      .then((list) => {
        if (!cancelled) {
          setCandidates(list);
          setError(null);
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
  }, [apiClient, kbId]);

  async function handleExtract() {
    setExtracting(true);
    setError(null);
    setNotice(null);
    try {
      const result = await apiClient.extractCandidates(kbId, { revision, all: true });
      setExtractJobs(result.jobs ?? []);
      let cancelledAny = false;
      for (const queued of result.jobs ?? []) {
        let current = queued;
        while (current.state === "queued" || current.state === "building") {
          await new Promise((resolve) => window.setTimeout(resolve, 500));
          current = await apiClient.getJob(kbId, queued.id);
          setExtractJobs((jobs) => jobs.map((job) => job.id === current.id ? current : job));
        }
        if (current.state === "failed") throw new Error(current.error || "候选抽取失败");
        if (current.state === "cancelled") cancelledAny = true;
      }
      setNotice(cancelledAny ? "候选抽取任务已取消。" : "已为现有资料生成候选：新增 " + result.count + " 条。");
      await loadCandidates();
      await onChanged();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setExtracting(false);
    }
  }

  async function handleCancel(jobId: string) {
    setError(null);
    setNotice(null);
    try {
      await apiClient.cancelJob(kbId, jobId);
      setNotice("候选抽取任务已取消。");
      await onChanged();
    } catch (err) {
      setError(errorMessage(err));
    }
  }

  async function handleConfirm(candidate: CandidateRecord) {
    setBusyId(candidate.id);
    setError(null);
    setNotice(null);
    try {
      await apiClient.confirmCandidate(kbId, candidate.id, revision);
      setNotice(`候选 ${candidate.id} 已确认加入草稿。`);
      await loadCandidates();
      await onChanged();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusyId(null);
    }
  }

  const extractingDisabled = extracting || loading || !ontologyVersion;

  return (
    <section className="panel" aria-label="候选审核">
      <div className="panel-heading">
        <div>
          <h2>候选审核</h2>
          <p className="muted">机器识别的实体与关系先进入候选区，由人工确认后才写入知识草稿。</p>
        </div>
        <div className="button-row">
          <button
            type="button"
            className="primary"
            onClick={() => void handleExtract()}
            disabled={extractingDisabled}
            title={!ontologyVersion ? "请先定义并审核通过本体版本" : undefined}
          >
            {extracting ? "生成中…" : "为现有资料生成候选"}
          </button>
          <button type="button" onClick={() => void loadCandidates()} disabled={loading}>
            {loading ? "加载中…" : "刷新候选"}
          </button>
        </div>
      </div>
      {!ontologyVersion ? (
        <p className="hint-text">请先在“本体”中定义并审核通过本体版本，再为现有资料生成候选。</p>
      ) : null}

      {error ? <p className="error-text" role="alert">{error}</p> : null}
      {notice ? <p className="notice-text" role="status">{notice}</p> : null}
      {extractJobs.some((job) => job.state === "queued" || job.state === "building") ? (
        <ul className="card-list" aria-label="候选抽取任务">
          {extractJobs.filter((job) => job.state === "queued" || job.state === "building").map((job) => (
            <li key={job.id} className="item-card">
              <div className="item-card-head">
                <strong>候选抽取</strong>
                <span className="badge">{job.state === "building" ? `处理中 · ${job.progress ?? 0}%` : "排队中"}</span>
              </div>
              <button type="button" onClick={() => void handleCancel(job.id)}>取消任务</button>
            </li>
          ))}
        </ul>
      ) : null}

      {candidates.length === 0 && !loading ? (
        <p className="empty-hint">暂无待审核候选。导入资料后可在此审核实体与关系候选。</p>
      ) : (
        <ul className="card-list">
          {candidates.map((candidate) => {
            const confirmed = candidate.status === "confirmed";
            return (
              <li key={candidate.id} className="item-card">
                <div className="item-card-head">
                  <strong>{candidate.label || candidate.name || candidate.id}</strong>
                  <div className="status-chips">
                    <span className="badge">{kindLabel(candidate)}</span>
                    {confirmed ? <span className="badge badge-ok">已确认</span> : null}
                  </div>
                </div>
                <dl className="meta-grid">
                  <div><dt>候选标识</dt><dd className="mono">{candidate.id}</dd></div>
                  {candidate.type ? <div><dt>类型</dt><dd>{candidate.type}</dd></div> : null}
                  {candidate.source || candidate.target ? (
                    <div>
                      <dt>关系端点</dt>
                      <dd>{candidate.source ?? "?"} → {candidate.target ?? "?"}</dd>
                    </div>
                  ) : null}
                  {typeof candidate.confidence === "number" ? (
                    <div><dt>置信度</dt><dd>{candidate.confidence.toFixed(2)}</dd></div>
                  ) : null}
                </dl>
                {candidate.properties && Object.keys(candidate.properties).length > 0 ? (
                  <pre className="inline-json">{JSON.stringify(candidate.properties, null, 2)}</pre>
                ) : null}
                {candidate.evidence && candidate.evidence.length > 0 ? (
                  <div className="evidence-links">
                    <span className="muted">原文引用（{candidate.evidence.length}）</span>
                    <ul>
                      {candidate.evidence.map((item, index) => {
                        const key = `${candidate.id}-${index}`;
                        const open = expandedEvidence === key;
                        const charRange = formatCharRange(item);
                        return (
                          <li key={key}>
                            <div className="evidence-item-head">
                              {item.documentId ? (
                                <span className="mono">{item.documentId}</span>
                              ) : null}
                              {item.location ? <span> · {item.location}</span> : null}
                              <button
                                type="button"
                                className="ghost small"
                                aria-expanded={open}
                                onClick={() => setExpandedEvidence(open ? null : key)}
                              >
                                {open ? "收起定位" : "定位原文"}
                              </button>
                            </div>
                            {item.quote ? <blockquote>{item.quote}</blockquote> : null}
                            {open ? (
                              <div className="locator-card" aria-label="候选证据定位">
                                <dl className="meta-grid">
                                  <div>
                                    <dt>文档标识</dt>
                                    <dd className="mono">{item.documentId ?? "未标注"}</dd>
                                  </div>
                                  {item.documentSha256 ? (
                                    <div>
                                      <dt>文档摘要</dt>
                                      <dd className="mono">{item.documentSha256.slice(0, 16)}</dd>
                                    </div>
                                  ) : null}
                                  <div><dt>位置</dt><dd>{item.location ?? "未标注"}</dd></div>
                                  <div>
                                    <dt>字符区间</dt>
                                    <dd className="mono">{charRange ?? "未标注"}</dd>
                                  </div>
                                </dl>
                                {item.quote ? (
                                  <blockquote className="locator-quote">{item.quote}</blockquote>
                                ) : null}
                              </div>
                            ) : null}
                          </li>
                        );
                      })}
                    </ul>
                  </div>
                ) : null}
                <div className="button-row">
                  <button
                    type="button"
                    className="primary"
                    disabled={busyId !== null || confirmed}
                    onClick={() => void handleConfirm(candidate)}
                  >
                    {busyId === candidate.id ? "确认中…" : confirmed ? "已确认" : "确认加入草稿"}
                  </button>
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
