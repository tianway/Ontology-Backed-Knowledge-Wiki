import { useCallback, useEffect, useRef, useState } from "react";
import { errorMessage, isAbortError, type KnowledgeApi } from "../api";
import { isPendingJobState, isTerminalJobState, useJobPolling } from "../hooks/useJobPolling";
import { canEditContent } from "../permissions";
import { ConfirmDialog } from "./ConfirmDialog";
import type { CandidateRecord, JobRecord } from "../types";

interface CandidatesPanelProps {
  apiClient: KnowledgeApi;
  kbId: string;
  revision: number;
  ontologyVersion: string | null;
  jobs: JobRecord[];
  role?: string;
  onChanged: () => Promise<void> | void;
}

function kindLabel(candidate: CandidateRecord): string {
  const kind = (candidate.kind ?? "").toLowerCase();
  if (kind === "entity" || kind === "实体") return "实体候选";
  if (kind === "relation" || kind === "关系") return "关系候选";
  if (kind === "claim" || kind === "断言") return "断言候选";
  return candidate.kind || "候选";
}

function isPending(job: JobRecord): boolean {
  return isPendingJobState(job.state);
}

function isPendingCandidate(candidate: CandidateRecord): boolean {
  return !candidate.status || candidate.status === "pending";
}

function resultRevision(result: unknown): number | undefined {
  if (typeof result !== "object" || result === null || !("revision" in result)) return undefined;
  const revision = (result as { revision?: unknown }).revision;
  return typeof revision === "number" ? revision : undefined;
}

function extractionStatus(job: JobRecord): string {
  if (job.state === "building") return "处理中 · " + (job.progress ?? 0) + "%";
  if (job.state === "queued") return "排队中";
  if (job.state === "completed") return "已完成";
  if (job.state === "cancelled") return "已取消";
  return "抽取失败";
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
  role = "reader",
  onChanged,
}: CandidatesPanelProps) {
  const canEdit = canEditContent(role);
  const [candidates, setCandidates] = useState<CandidateRecord[]>([]);
  const [loading, setLoading] = useState(false);
  const [extracting, setExtracting] = useState(false);
  const [extractJobs, setExtractJobs] = useState<JobRecord[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [selectedCandidateIds, setSelectedCandidateIds] = useState<string[]>([]);
  const [batchBusy, setBatchBusy] = useState(false);
  const [batchFailures, setBatchFailures] = useState<Record<string, string>>({});
  const [actingOnTask, setActingOnTask] = useState(false);
  const [expandedEvidence, setExpandedEvidence] = useState<string | null>(null);
  const [rejectTarget, setRejectTarget] = useState<CandidateRecord | null>(null);
  const [rejectReason, setRejectReason] = useState("");
  const [rejectBusy, setRejectBusy] = useState(false);
  const [rejectError, setRejectError] = useState<string | null>(null);
  const selectAllRef = useRef<HTMLInputElement | null>(null);

  const [batchJobIds, setBatchJobIds] = useState<string[]>([]);
  const batchJobIdsRef = useRef<string[]>([]);
  batchJobIdsRef.current = batchJobIds;

  const extractJobsRef = useRef<JobRecord[]>(extractJobs);
  extractJobsRef.current = extractJobs;

  // 合并 detail.jobs 中的抽取任务与本地刚提交的任务，任务状态以最新轮询结果为准
  useEffect(() => {
    const serverExtract = jobs.filter((job) => job.kind === "extract");
    setExtractJobs((current) => {
      const serverIds = new Set(serverExtract.map((job) => job.id));
      const localOnly = current.filter((job) => !serverIds.has(job.id));
      const next = [...serverExtract, ...localOnly];
      if (next.length === current.length && next.every((job, index) => job === current[index])) return current;
      return next;
    });
  }, [jobs]);

  const loadCandidates = useCallback(async (signal?: AbortSignal) => {
    setLoading(true);
    setError(null);
    try {
      const list = await apiClient.listCandidates(kbId, signal);
      setCandidates(list);
      setSelectedCandidateIds((current) => {
        const pendingIds = new Set(list.filter(isPendingCandidate).map((candidate) => candidate.id));
        const next = current.filter((id) => pendingIds.has(id));
        return next.length === current.length ? current : next;
      });
    } catch (err) {
      if (!isAbortError(err)) setError(errorMessage(err));
    } finally {
      if (!signal?.aborted) setLoading(false);
    }
  }, [apiClient, kbId]);

  useEffect(() => {
    const controller = new AbortController();
    void loadCandidates(controller.signal);
    return () => controller.abort();
  }, [loadCandidates, revision]);

  const handlePolledJobs = useCallback((updated: JobRecord[]) => {
    setExtractJobs((current) =>
      current.map((job) => updated.find((next) => next.id === job.id) ?? job),
    );
  }, []);

  useJobPolling({
    apiClient,
    kbId,
    pendingJobIds: extractJobs.filter(isPending).map((job) => job.id),
    onJobsUpdate: handlePolledJobs,
    onAllSettled: () => {
      if (batchJobIdsRef.current.length === 0) void loadCandidates();
    },
  });

  const completedBatchKeyRef = useRef("");
  const batchKey = batchJobIds.join(",");
  const batchAllTerminal = Boolean(
    batchJobIds.length > 0 &&
      batchJobIds.every((id) => {
        const job = extractJobs.find((item) => item.id === id);
        return job && isTerminalJobState(job.state);
      }),
  );

  // 本轮抽取的全部任务到达终态后统一刷新一次候选与知识库状态（依赖原始值避免重入）
  useEffect(() => {
    if (!batchAllTerminal || !batchKey || completedBatchKeyRef.current === batchKey) return;
    completedBatchKeyRef.current = batchKey;
    const tracked = batchJobIds
      .map((id) => extractJobsRef.current.find((job) => job.id === id))
      .filter((job): job is JobRecord => Boolean(job));
    let cancelled = false;
    (async () => {
      try {
        await loadCandidates();
        await onChanged();
        if (cancelled) return;
        const failed = tracked.find((job) => job.state === "failed" || job.state === "error");
        const cancelledAny = tracked.some((job) => job.state === "cancelled");
        const count = tracked.reduce((total, job) => total + (job.result?.count ?? 0), 0);
        if (failed) {
          setError(failed.error || "候选抽取失败");
        } else {
          setNotice(cancelledAny ? "候选抽取任务已取消。" : "已为现有资料生成候选：新增 " + count + " 条。");
        }
      } catch (err) {
        if (!cancelled && !isAbortError(err)) setError(errorMessage(err));
      } finally {
        if (!cancelled) setBatchJobIds([]);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [batchKey, batchAllTerminal, loadCandidates, onChanged]);

  async function handleExtract() {
    if (!canEdit) return;
    setExtracting(true);
    setError(null);
    setNotice(null);
    try {
      const result = await apiClient.extractCandidates(kbId, { revision, all: true });
      const queuedJobs = result.jobs ?? [];
      if (queuedJobs.length === 0) {
        await loadCandidates();
        await onChanged();
        setNotice("已为现有资料生成候选：新增 " + (result.count ?? 0) + " 条。");
        return;
      }
      setExtractJobs((current) => [
        ...queuedJobs,
        ...current.filter((job) => !queuedJobs.some((next) => next.id === job.id)),
      ]);
      if (queuedJobs.every((job) => isTerminalJobState(job.state))) {
        await loadCandidates();
        await onChanged();
        const count = queuedJobs.reduce((total, job) => total + (job.result?.count ?? 0), 0);
        setNotice("已为现有资料生成候选：新增 " + count + " 条。");
      } else {
        setBatchJobIds(queuedJobs.map((job) => job.id));
        setNotice("候选抽取任务已提交，正在后台处理…");
      }
    } catch (err) {
      if (!isAbortError(err)) setError(errorMessage(err));
    } finally {
      setExtracting(false);
    }
  }

  async function handleTaskAction(jobId: string, action: "cancel" | "retry") {
    setActingOnTask(true);
    setError(null);
    setNotice(null);
    try {
      if (action === "retry") {
        await apiClient.retryJob(kbId, jobId);
        setNotice("候选抽取任务已重新排队。");
      } else {
        await apiClient.cancelJob(kbId, jobId);
        setNotice("候选抽取任务已取消。");
      }
      await onChanged();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setActingOnTask(false);
    }
  }

  async function handleConfirm(candidate: CandidateRecord) {
    setBusyId(candidate.id);
    setError(null);
    setNotice(null);
    try {
      await apiClient.confirmCandidate(kbId, candidate.id, revision);
      setBatchFailures((current) => {
        if (!(candidate.id in current)) return current;
        const next = { ...current };
        delete next[candidate.id];
        return next;
      });
      setNotice(`候选 ${candidate.id} 已确认加入草稿。`);
      await loadCandidates();
      await onChanged();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusyId(null);
    }
  }

  async function handleBatchConfirm(targets: CandidateRecord[]) {
    if (targets.length === 0) return;
    setBatchBusy(true);
    setError(null);
    setNotice(null);
    const failures: Record<string, string> = {};
    const succeeded: string[] = [];
    let currentRevision = revision;

    for (const candidate of targets) {
      try {
        const result = await apiClient.confirmCandidate(kbId, candidate.id, currentRevision);
        currentRevision = resultRevision(result) ?? currentRevision;
        succeeded.push(candidate.id);
      } catch (err) {
        failures[candidate.id] = errorMessage(err);
      }
    }

    setBatchFailures((current) => {
      const next = { ...current };
      succeeded.forEach((id) => delete next[id]);
      Object.assign(next, failures);
      return next;
    });
    setSelectedCandidateIds(Object.keys(failures));
    await loadCandidates();
    try {
      await onChanged();
    } catch (err) {
      setError(errorMessage(err));
    }
    setNotice(
      Object.keys(failures).length === 0
        ? `已通过 ${succeeded.length} 条候选。`
        : `已通过 ${succeeded.length} 条候选，${Object.keys(failures).length} 条失败。`,
    );
    setBatchBusy(false);
  }

  useEffect(() => {
    if (selectAllRef.current) {
      selectAllRef.current.indeterminate = selectedCandidates.length > 0 && !allCandidatesSelected;
    }
  });

  async function handleRejectCandidate() {
    if (!rejectTarget) return;
    setRejectBusy(true);
    setRejectError(null);
    setNotice(null);
    try {
      const trimmedReason = rejectReason.trim();
      await apiClient.rejectCandidate(kbId, rejectTarget.id, revision, trimmedReason || undefined);
      setNotice(`候选 ${rejectTarget.id} 已拒绝。`);
      setRejectTarget(null);
      setRejectReason("");
      await loadCandidates();
      await onChanged();
    } catch (err) {
      setRejectError(errorMessage(err));
    } finally {
      setRejectBusy(false);
    }
  }

  const extractingDisabled = extracting || loading || !ontologyVersion;
  const visibleJobs = extractJobs;
  const pendingCandidates = candidates.filter(isPendingCandidate);
  const selectedCandidates = pendingCandidates.filter((candidate) => selectedCandidateIds.includes(candidate.id));
  const allCandidatesSelected = pendingCandidates.length > 0 && selectedCandidates.length === pendingCandidates.length;

  return (
    <section className="panel candidates-panel" aria-label="候选审核">
      <div className="panel-heading">
        <div>
          <h2>候选审核</h2>
          <p className="muted">机器识别的实体与关系先进入候选区，由人工确认后才写入知识草稿。</p>
        </div>
        <div className="button-row">
          {canEdit ? (
            <button
              type="button"
              className="primary"
              onClick={() => void handleExtract()}
              disabled={extractingDisabled}
              title={!ontologyVersion ? "请先定义并审核通过本体版本" : undefined}
            >
              {extracting ? "生成中…" : "为现有资料生成候选"}
            </button>
          ) : null}
          <button type="button" onClick={() => void loadCandidates()} disabled={loading}>
            {loading ? "加载中…" : "刷新候选"}
          </button>
        </div>
      </div>
      {!canEdit ? (
        <p className="hint-text">当前角色仅可查看候选，确认与生成候选操作需所有者或编辑者权限。</p>
      ) : !ontologyVersion ? (
        <p className="hint-text">请先在“本体”中定义并审核通过本体版本，再为现有资料生成候选。</p>
      ) : null}

      {error ? <p className="error-text" role="alert">{error}</p> : null}
      {notice ? <p className="notice-text" role="status">{notice}</p> : null}
      {visibleJobs.length > 0 ? (
        <ul className="card-list candidate-task-list" aria-label="候选抽取任务">
          {visibleJobs.map((job) => (
            <li key={job.id} className="item-card candidate-task-card">
              <div className="item-card-head">
                <strong>{job.filename ?? "候选抽取"}</strong>
                <span className="badge">{extractionStatus(job)}</span>
              </div>
              {job.error ? <p className="error-text">{job.error}</p> : null}
              {job.state === "completed" ? (
                <span className="muted">任务已完成</span>
              ) : canEdit && isPending(job) ? (
                <button type="button" disabled={actingOnTask} onClick={() => void handleTaskAction(job.id, "cancel")}>取消任务</button>
              ) : canEdit ? (
                <button type="button" disabled={actingOnTask} onClick={() => void handleTaskAction(job.id, "retry")}>重试抽取</button>
              ) : null}
            </li>
          ))}
        </ul>
      ) : null}

      {candidates.length === 0 && !loading ? (
        <p className="empty-hint">暂无待审核候选。导入资料后可在此审核实体与关系候选。</p>
      ) : (
        <>
        {canEdit && pendingCandidates.length > 0 ? (
          <div className="candidate-bulk-toolbar" aria-label="批量候选审核">
            <label className="candidate-select-all">
              <input
                ref={selectAllRef}
                type="checkbox"
                checked={allCandidatesSelected}
                onChange={(event) =>
                  setSelectedCandidateIds(event.target.checked ? pendingCandidates.map((candidate) => candidate.id) : [])
                }
                disabled={batchBusy}
                aria-label="全选待审核候选"
              />
              <span>全选待审核候选</span>
            </label>
            <span className="candidate-selection-count">已选 {selectedCandidates.length} / {pendingCandidates.length}</span>
            <div className="button-row">
              <button
                type="button"
                className="primary small"
                disabled={batchBusy || selectedCandidates.length === 0}
                onClick={() => void handleBatchConfirm(selectedCandidates)}
              >
                {batchBusy ? "处理中…" : "通过选中项"}
              </button>
              <button
                type="button"
                className="small"
                disabled={batchBusy || pendingCandidates.length === 0}
                onClick={() => void handleBatchConfirm(pendingCandidates)}
              >
                {batchBusy ? "处理中…" : "全部通过"}
              </button>
            </div>
          </div>
        ) : null}
        <ul className="card-list candidates-list">
          {candidates.map((candidate) => {
            const confirmed = candidate.status === "confirmed";
            const rejected = candidate.status === "rejected";
            const pending = isPendingCandidate(candidate);
            const selected = selectedCandidateIds.includes(candidate.id);
            return (
              <li key={candidate.id} className="item-card candidate-card">
                <div className="item-card-head">
                  <div className="candidate-title">
                    {canEdit && pending ? (
                      <input
                        type="checkbox"
                        checked={selected}
                        onChange={(event) =>
                          setSelectedCandidateIds((current) =>
                            event.target.checked
                              ? [...current, candidate.id]
                              : current.filter((id) => id !== candidate.id),
                          )
                        }
                        disabled={batchBusy}
                        aria-label={`选择候选 ${candidate.label || candidate.name || candidate.id}`}
                      />
                    ) : null}
                    <strong>{candidate.label || candidate.name || candidate.id}</strong>
                  </div>
                  <div className="status-chips">
                    <span className="candidate-kind">{kindLabel(candidate)}</span>
                    {confirmed ? <span className="badge badge-ok">已确认</span> : null}
                    {rejected ? <span className="badge badge-danger">已拒绝</span> : null}
                  </div>
                </div>
                {batchFailures[candidate.id] ? (
                  <p className="error-text candidate-batch-error" role="alert">批量通过失败：{batchFailures[candidate.id]}</p>
                ) : null}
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
                  <dl className="meta-grid candidate-properties">
                    {Object.entries(candidate.properties).map(([key, value]) => (
                      <div key={key}>
                        <dt>{key}</dt>
                        <dd>{typeof value === "object" && value !== null ? JSON.stringify(value) : String(value ?? "")}</dd>
                      </div>
                    ))}
                  </dl>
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
                {canEdit ? (
                  <div className="button-row">
                    <button
                      type="button"
                      className="primary"
                      disabled={busyId !== null || batchBusy || !pending}
                      onClick={() => void handleConfirm(candidate)}
                    >
                      {busyId === candidate.id ? "确认中…" : confirmed ? "已确认" : rejected ? "已拒绝" : "确认加入草稿"}
                    </button>
                    {pending ? (
                      <button
                        type="button"
                        className="ghost small"
                        disabled={busyId !== null || batchBusy || rejectBusy}
                        onClick={() => {
                          setRejectReason("");
                          setRejectError(null);
                          setRejectTarget(candidate);
                        }}
                      >
                        拒绝
                      </button>
                    ) : null}
                  </div>
                ) : null}
              </li>
            );
          })}
        </ul>
        </>
      )}

      <ConfirmDialog
        open={rejectTarget !== null}
        title={`拒绝候选 ${rejectTarget?.label || rejectTarget?.name || rejectTarget?.id || ""}`}
        confirmLabel="确认拒绝"
        danger
        busy={rejectBusy}
        onConfirm={() => void handleRejectCandidate()}
        onCancel={() => {
          if (!rejectBusy) {
            setRejectTarget(null);
            setRejectReason("");
          }
        }}
      >
        <p>拒绝后该候选不会写入知识草稿，可在列表中保留状态记录。</p>
        <label className="field">
          <span>拒绝原因（可选）</span>
          <textarea
            aria-label="拒绝原因"
            rows={2}
            value={rejectReason}
            onChange={(event) => setRejectReason(event.target.value)}
            placeholder="填写可选的拒绝理由"
          />
        </label>
        {rejectError ? <p className="error-text" role="alert">{rejectError}</p> : null}
      </ConfirmDialog>
    </section>
  );
}
