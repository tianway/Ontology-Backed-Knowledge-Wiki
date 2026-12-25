import { useEffect, useRef } from "react";
import { isAbortError, type KnowledgeApi } from "../api";
import type { JobRecord } from "../types";

export const DEFAULT_POLL_INTERVAL_MS = 1500;
export const DEFAULT_POLL_TIMEOUT_MS = 120_000;
const BACKOFF_DELAYS_MS = [3000, 5000];

const TERMINAL_STATES = new Set(["completed", "failed", "succeeded", "published", "cancelled", "error"]);

export function isTerminalJobState(state?: string): boolean {
  return TERMINAL_STATES.has((state ?? "").toLowerCase());
}

export function isPendingJobState(state?: string): boolean {
  const normalized = (state ?? "").toLowerCase();
  return normalized === "queued" || normalized === "building";
}

function abortError(): Error {
  const err = new Error("任务轮询已取消");
  err.name = "AbortError";
  return err;
}

export function sleepWithSignal(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(abortError());
      return;
    }
    const onAbort = () => {
      window.clearTimeout(timer);
      reject(abortError());
    };
    const timer = window.setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

export async function pollSingleJob(
  apiClient: KnowledgeApi,
  kbId: string,
  jobId: string,
  signal: AbortSignal,
  onTick?: (job: JobRecord) => void,
  options: { intervalMs?: number; timeoutMs?: number } = {},
): Promise<JobRecord> {
  const intervalMs = options.intervalMs ?? 1000;
  const timeoutMs = options.timeoutMs ?? DEFAULT_POLL_TIMEOUT_MS;
  const startedAt = Date.now();
  while (true) {
    if (signal.aborted) throw abortError();
    const job = await apiClient.getJob(kbId, jobId, signal);
    if (signal.aborted) throw abortError();
    onTick?.(job);
    if (isTerminalJobState(job.state)) return job;
    if (Date.now() - startedAt > timeoutMs) {
      throw new Error(`任务 ${jobId} 仍在处理中，请稍后刷新查看结果。`);
    }
    await sleepWithSignal(intervalMs, signal);
  }
}

export interface UseJobPollingOptions {
  apiClient: KnowledgeApi;
  kbId: string;
  /** 当前处于 queued / building 状态的任务 id 列表 */
  pendingJobIds: string[];
  enabled?: boolean;
  intervalMs?: number;
  onJobsUpdate: (jobs: JobRecord[]) => void;
  onAllSettled?: () => void;
}

/**
 * 统一管理进行中任务的轮询：递归 setTimeout 避免请求重叠，失败指数退避，
 * 组件卸载、任务清空或 kbId 切换时清理定时器并中止在途请求。
 */
export function useJobPolling({
  apiClient,
  kbId,
  pendingJobIds,
  enabled = true,
  intervalMs = DEFAULT_POLL_INTERVAL_MS,
  onJobsUpdate,
  onAllSettled,
}: UseJobPollingOptions): void {
  const callbacksRef = useRef({ onJobsUpdate, onAllSettled });
  callbacksRef.current = { onJobsUpdate, onAllSettled };

  const key = pendingJobIds.join("\u0001");
  const wasActiveRef = useRef(false);

  useEffect(() => {
    const ids = key ? key.split("\u0001") : [];
    if (!enabled || ids.length === 0) {
      if (wasActiveRef.current) {
        wasActiveRef.current = false;
        callbacksRef.current.onAllSettled?.();
      }
      return;
    }

    wasActiveRef.current = true;
    let stopped = false;
    let timer = 0;
    let failures = 0;
    const controller = new AbortController();

    const schedule = (delay: number) => {
      if (!stopped) timer = window.setTimeout(runCycle, delay);
    };

    async function runCycle() {
      if (stopped || controller.signal.aborted) return;
      const results = await Promise.all(
        ids.map(async (id) => {
          try {
            return { job: await apiClient.getJob(kbId, id, controller.signal), failed: false };
          } catch (err) {
            if (isAbortError(err) || controller.signal.aborted) return { job: null, failed: false };
            return { job: null, failed: true };
          }
        }),
      );
      if (stopped || controller.signal.aborted) return;
      const updated = results
        .map((entry) => entry.job)
        .filter((job): job is JobRecord => job !== null);
      const failedCount = results.filter((entry) => entry.failed).length;
      if (updated.length > 0) callbacksRef.current.onJobsUpdate(updated);
      failures = failedCount > 0 ? failures + 1 : 0;
      const nextDelay =
        failures === 0
          ? intervalMs
          : Math.min(BACKOFF_DELAYS_MS[failures - 1] ?? BACKOFF_DELAYS_MS[BACKOFF_DELAYS_MS.length - 1], 5000);
      schedule(nextDelay);
    }

    schedule(intervalMs);

    return () => {
      stopped = true;
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [apiClient, kbId, key, enabled, intervalMs]);
}
