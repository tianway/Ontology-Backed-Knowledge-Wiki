import { useCallback, useEffect, useRef, useState } from "react";
import { errorMessage, isAbortError, type KnowledgeApi } from "../api";
import { canReviewRelease } from "../permissions";
import { ConfirmDialog } from "./ConfirmDialog";
import type { JobRecord, KbDetail, Release } from "../types";

interface PublishPanelProps {
  apiClient: KnowledgeApi;
  kbId: string;
  detail: KbDetail;
  onChanged: () => Promise<void> | void;
}

const POLL_INTERVAL_MS = 300;
const POLL_TIMEOUT_MS = 60_000;

const JOB_STATE_LABELS: Record<string, string> = {
  queued: "排队中",
  building: "构建中",
  published: "已发布",
  failed: "发布失败",
  cancelled: "已取消",
};

function jobStateLabel(state?: string): string {
  if (!state) return "未知";
  return JOB_STATE_LABELS[state] ?? state;
}

function isSuccessState(state?: string): boolean {
  return state === "published" || state === "completed" || state === "succeeded";
}

function isFailedState(state?: string): boolean {
  return state === "failed" || state === "error";
}

function isTerminalState(state?: string): boolean {
  return isSuccessState(state) || isFailedState(state) || state === "cancelled";
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, ms);
  });
}

function newIdempotencyKey(kbId: string, revision: number): string {
  return `ui-${kbId}-${revision}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

export function PublishPanel({ apiClient, kbId, detail, onChanged }: PublishPanelProps) {
  const canPublish = canReviewRelease(detail.role);
  const publishJobs = detail.jobs.filter((job) => (job.kind ?? "publish") === "publish");
  const [releases, setReleases] = useState<Release[]>([]);
  const [loading, setLoading] = useState(false);
  const [publishing, setPublishing] = useState(false);
  const [rollbackTarget, setRollbackTarget] = useState<string | null>(null);
  const [rollbackBusy, setRollbackBusy] = useState(false);
  const [rollbackError, setRollbackError] = useState<string | null>(null);
  const [retryingJob, setRetryingJob] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const aliveRef = useRef(true);
  const pollAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    aliveRef.current = true;
    return () => {
      aliveRef.current = false;
      pollAbortRef.current?.abort();
    };
  }, []);

  const loadReleases = useCallback(async (): Promise<Release[]> => {
    setLoading(true);
    try {
      const list = await apiClient.listReleases(kbId);
      setReleases(list);
      setError(null);
      return list;
    } catch (err) {
      setError(errorMessage(err));
      return [];
    } finally {
      setLoading(false);
    }
  }, [apiClient, kbId]);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    apiClient
      .listReleases(kbId)
      .then((list) => {
        if (!cancelled) {
          setReleases(list);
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
  }, [apiClient, kbId, detail.active, detail.state, detail.revision]);

  const readyToPublish = Boolean(detail.draft.ontology && detail.draft.ontology_version);

  async function pollJob(jobId: string, initialState?: string): Promise<JobRecord> {
    pollAbortRef.current?.abort();
    const controller = new AbortController();
    pollAbortRef.current = controller;
    let job: JobRecord = { id: jobId, state: initialState };
    const deadline = Date.now() + POLL_TIMEOUT_MS;
    while (!isTerminalState(job.state)) {
      if (!aliveRef.current || controller.signal.aborted) return job;
      if (Date.now() > deadline) {
        throw new Error("发布任务仍在处理中，请稍后点击“刷新版本”查看结果。");
      }
      await sleep(POLL_INTERVAL_MS);
      if (!aliveRef.current || controller.signal.aborted) return job;
      try {
        job = await apiClient.getJob(kbId, jobId, controller.signal);
      } catch (err) {
        if (!aliveRef.current || controller.signal.aborted || isAbortError(err)) return job;
        setNotice(`发布任务（${jobId}）状态查询失败，继续重试：${errorMessage(err)}`);
        continue;
      }
      if (!aliveRef.current) return job;
      if (!isTerminalState(job.state)) {
        setNotice(`发布任务（${jobId}）状态：${jobStateLabel(job.state)}…`);
      }
    }
    return job;
  }

  async function handlePublish() {
    setPublishing(true);
    setError(null);
    setNotice(null);
    try {
      const result = await apiClient.publish(
        kbId,
        detail.revision,
        newIdempotencyKey(kbId, detail.revision),
      );
      const jobId = result.id ?? result.job;
      if (!jobId) {
        await loadReleases();
        await onChanged();
        setNotice(`已创建发布任务，状态：${jobStateLabel(result.state)}。`);
        return;
      }
      setNotice(
        `已创建发布任务（${jobId}），状态：${jobStateLabel(result.state)}，正在等待完成…`,
      );
      const finalJob = await pollJob(jobId, result.state);
      if (!aliveRef.current) return;
      const list = await loadReleases();
      await onChanged();
      if (finalJob.state === "cancelled") {
        setError(null);
        setNotice(`发布任务 ${jobId} 已取消（已终止），未生成新版本。`);
      } else if (isFailedState(finalJob.state)) {
        setNotice(null);
        setError(`发布任务 ${jobId} 失败：${finalJob.error || "请查看发布任务诊断。"}`);
      } else {
        const active = list.find((item) => item.active)?.version;
        setNotice(
          active
            ? `发布完成，活动版本：${active}。`
            : `发布任务 ${jobId} 已完成。`,
        );
      }
    } catch (err) {
      if (aliveRef.current) setError(errorMessage(err));
    } finally {
      if (aliveRef.current) setPublishing(false);
    }
  }

  async function handleRollback(version: string) {
    setRollbackBusy(true);
    setRollbackError(null);
    setError(null);
    setNotice(null);
    try {
      const result = await apiClient.rollback(kbId, version);
      setRollbackTarget(null);
      setNotice(`已回滚到版本 ${result.active ?? result.version ?? version}。`);
      await loadReleases();
      await onChanged();
    } catch (err) {
      setRollbackError(errorMessage(err));
    } finally {
      setRollbackBusy(false);
    }
  }

  async function handleRetryJob(jobId: string) {
    setRetryingJob(jobId);
    setError(null);
    setNotice(null);
    try {
      await apiClient.retryJob(kbId, jobId);
      setNotice(`已重试发布任务 ${jobId}。`);
      await onChanged();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setRetryingJob(null);
    }
  }

  return (
    <section className="panel" aria-label="发布与回滚">
      <div className="panel-heading">
        <div>
          <h2>发布与回滚</h2>
          <p className="muted">发布任务冻结当前本体、资料、页面与图草稿，全部校验通过后才切换活动版本。</p>
        </div>
        <button type="button" className="ghost" onClick={() => void loadReleases()} disabled={loading}>
          {loading ? "刷新中…" : "刷新版本"}
        </button>
      </div>

      <div className="publish-bar">
        <div>
          <span className="muted">当前活动版本：</span>
          <strong className="mono">{detail.active ?? "未发布"}</strong>
        </div>
        <div>
          <span className="muted">知识库状态：</span>
          <strong>{jobStateLabel(detail.state)}</strong>
        </div>
        <div>
          <span className="muted">当前草稿修订：</span>
          <strong>{detail.revision}</strong>
        </div>
        {canPublish ? (
          <button
            type="button"
            className="primary"
            onClick={() => void handlePublish()}
            disabled={publishing || !readyToPublish}
          >
            {publishing ? "发布中…" : "发布当前草稿"}
          </button>
        ) : (
          <span className="muted">当前角色仅可查看发布状态，发布与回滚需所有者或审核者权限。</span>
        )}
      </div>
      {canPublish && !readyToPublish ? (
        <p className="hint-text">发布前需要先定义并审核通过本体版本。</p>
      ) : null}

      {error ? <p className="error-text" role="alert">{error}</p> : null}
      {notice ? <p className="notice-text" role="status">{notice}</p> : null}

      <div className="subsection">
        <h3>发布任务（{publishJobs.length}）</h3>
        {publishJobs.length === 0 ? (
          <p className="empty-hint">尚无发布任务。</p>
        ) : (
          <ul className="card-list compact">
            {publishJobs.map((job) => (
              <li key={job.id} className="item-card">
                <div className="item-card-head">
                  <strong className="mono">{job.id}</strong>
                  <span
                    className={`badge ${
                      job.state === "failed"
                        ? "badge-danger"
                        : job.state === "published"
                          ? "badge-ok"
                          : "badge-warn"
                    }`}
                  >
                    {jobStateLabel(job.state)}
                  </span>
                </div>
                <dl className="meta-grid">
                  {job.attempts !== undefined ? <div><dt>尝试次数</dt><dd>{job.attempts}</dd></div> : null}
                  {job.created ? <div><dt>创建时间</dt><dd>{String(job.created)}</dd></div> : null}
                </dl>
                {job.error ? <p className="error-text">诊断：{job.error}</p> : null}
                {job.state === "failed" && canPublish ? (
                  <div className="button-row">
                    <button
                      type="button"
                      className="ghost small"
                      disabled={retryingJob !== null}
                      onClick={() => void handleRetryJob(job.id)}
                    >
                      {retryingJob === job.id ? "重试中…" : "重试发布任务"}
                    </button>
                  </div>
                ) : null}
              </li>
            ))}
          </ul>
        )}
      </div>

      <div className="subsection">
        <h3>发布版本（{releases.length}）</h3>
        {releases.length === 0 ? (
          <p className="empty-hint">尚无发布版本。</p>
        ) : (
          <ul className="card-list compact">
            {releases.map((release) => {
              const isActive = release.active || release.version === detail.active;
              return (
                <li key={release.id} className="item-card">
                  <div className="item-card-head">
                    <strong className="mono">{release.version}</strong>
                    <span className={`badge ${isActive ? "badge-ok" : ""}`}>
                      {isActive ? "活动版本" : "历史版本"}
                    </span>
                  </div>
                  <dl className="meta-grid">
                    {release.created ? <div><dt>发布时间</dt><dd>{String(release.created)}</dd></div> : null}
                    {release.ontology_version ? (
                      <div><dt>本体版本</dt><dd className="mono">{release.ontology_version}</dd></div>
                    ) : null}
                    {release.digest ? (
                      <div><dt>摘要</dt><dd className="mono">{release.digest.slice(0, 16)}</dd></div>
                    ) : null}
                  </dl>
                  {!isActive && canPublish ? (
                    <div className="button-row">
                      <button
                        type="button"
                        className="ghost small"
                        disabled={rollbackBusy}
                        onClick={() => {
                          setRollbackError(null);
                          setRollbackTarget(release.version);
                        }}
                      >
                        回滚到此版本
                      </button>
                    </div>
                  ) : null}
                </li>
              );
            })}
          </ul>
        )}
      </div>

      <ConfirmDialog
        open={rollbackTarget !== null}
        title={`回滚到版本 ${rollbackTarget ?? ""}`}
        confirmLabel="确认回滚"
        busy={rollbackBusy}
        onConfirm={() => {
          if (rollbackTarget) void handleRollback(rollbackTarget);
        }}
        onCancel={() => {
          if (!rollbackBusy) setRollbackTarget(null);
        }}
      >
        <p>这会将当前面向读者的活动版本切换为 {rollbackTarget}，不会删除其他历史版本。</p>
        {rollbackError ? <p className="error-text" role="alert">{rollbackError}</p> : null}
      </ConfirmDialog>
    </section>
  );
}
