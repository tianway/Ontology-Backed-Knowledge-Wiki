import { useCallback, useEffect, useRef, useState } from "react";
import { defaultApiClient, type WikiApiClient } from "./api";
import { ImportPanel, isConfirmedIndexedJob, isStaleIndexingWarning } from "./components/ImportPanel";
import { EvaluationReportPanel } from "./components/EvaluationReportPanel";
import { OntologyPanel } from "./components/OntologyPanel";
import { QuestionPanel } from "./components/QuestionPanel";
import { StatusBar } from "./components/StatusBar";
import { SyncPanel } from "./components/SyncPanel";
import { WikiPanel } from "./components/WikiPanel";
import type { ImportJobRecord, QuerySubmission, SystemStatus, UploadMetadata } from "./types";

type TabId = "ask" | "wiki" | "ontology" | "import" | "sync" | "evaluation";

interface AppProps {
  apiClient?: WikiApiClient;
}

function pruneStaleWarningsForIndexedJobs(
  jobs: ImportJobRecord[],
  nextStatus: SystemStatus | null,
): ImportJobRecord[] {
  if (!nextStatus?.reachable || !Array.isArray(nextStatus.active_index.source_ids)) {
    return jobs;
  }
  const activeIds = new Set(nextStatus.active_index.source_ids);
  let changed = false;
  const updated = jobs.map((job) => {
    if (!isConfirmedIndexedJob(job, activeIds) || !job.warnings || job.warnings.length === 0) {
      return job;
    }
    const filtered = job.warnings.filter((warning) => !isStaleIndexingWarning(warning));
    if (filtered.length === job.warnings.length) {
      return job;
    }
    changed = true;
    return { ...job, warnings: filtered };
  });
  return changed ? updated : jobs;
}

export function App({ apiClient = defaultApiClient }: AppProps) {
  const [activeTab, setActiveTab] = useState<TabId>("ask");
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [scenarioOntologyVersion, setScenarioOntologyVersion] = useState<string | null>(null);
  const latestStatusRef = useRef<SystemStatus | null>(null);
  const [loadingStatus, setLoadingStatus] = useState(false);

  const [imports, setImports] = useState<ImportJobRecord[]>([]);
  const [loadingImports, setLoadingImports] = useState(false);
  const [importsError, setImportsError] = useState<string | null>(null);

  const applyStatus = useCallback((next: SystemStatus) => {
    latestStatusRef.current = next;
    setStatus(next);
    setImports((prev) => pruneStaleWarningsForIndexedJobs(prev, next));
  }, []);

  const refreshStatus = useCallback(async () => {
    setLoadingStatus(true);
    try {
      const next = await apiClient.getStatus();
      applyStatus(next);
      try {
        const ontology = await apiClient.getActiveOntology();
        setScenarioOntologyVersion(
          ontology.active && ontology.ontology ? ontology.ontology.version : null,
        );
      } catch {
        setScenarioOntologyVersion(null);
      }
    } finally {
      setLoadingStatus(false);
    }
  }, [apiClient, applyStatus]);

  const refreshImports = useCallback(async () => {
    setLoadingImports(true);
    setImportsError(null);
    try {
      const list = await apiClient.listImports();
      setImports((prev) => {
        const prevById = new Map(prev.map((item) => [item.job_id, item]));
        const merged = list.map((item) => {
          if (item.warnings && item.warnings.length > 0) return item;
          const prior = prevById.get(item.job_id);
          if (
            prior?.warnings &&
            prior.warnings.length > 0 &&
            prior.status === item.status &&
            prior.index_status === item.index_status &&
            prior.parse_status === item.parse_status &&
            prior.ocr_status === item.ocr_status
          ) {
            return { ...item, warnings: prior.warnings };
          }
          return item;
        });
        return pruneStaleWarningsForIndexedJobs(merged, latestStatusRef.current);
      });
    } catch (err) {
      setImportsError(err instanceof Error ? err.message : "加载导入清单失败。");
    } finally {
      setLoadingImports(false);
    }
  }, [apiClient]);

  useEffect(() => {
    void refreshStatus();
  }, [refreshStatus]);

  useEffect(() => {
    if (activeTab === "import") {
      void refreshImports();
      void refreshStatus();
    } else if (activeTab === "sync") {
      void refreshStatus();
    }
  }, [activeTab, refreshImports, refreshStatus]);

  async function handleAsk(submission: QuerySubmission) {
    const response = await apiClient.askQuestion(submission);
    return response;
  }

  async function handleUpload(file: File, metadata: UploadMetadata) {
    const job = await apiClient.uploadFile(file, metadata);
    setImports((prev) => [job, ...prev.filter((item) => item.job_id !== job.job_id)]);
    void refreshStatus();
    return job;
  }

  async function handleRetryImport(jobId: string) {
    const job = await apiClient.retryImport(jobId);
    setImports((prev) => [job, ...prev.filter((item) => item.job_id !== job.job_id)]);
    void refreshStatus();
    return job;
  }

  async function handleRetrySync() {
    const next = await apiClient.retrySync();
    applyStatus(next);
  }

  async function handleRunSync(revision?: string) {
    const next = await apiClient.runSync(revision);
    applyStatus(next);
  }

  return (
    <div className="app-shell">
      <StatusBar
        status={status}
        scenarioOntologyVersion={scenarioOntologyVersion}
        loading={loadingStatus}
        onRefresh={() => void refreshStatus()}
        onOpenSyncTab={() => setActiveTab("sync")}
      />

      <nav className="tab-nav" aria-label="工作区视图">
        <button
          type="button"
          className={`tab-btn ${activeTab === "ask" ? "tab-btn-active" : ""}`}
          onClick={() => setActiveTab("ask")}
          aria-pressed={activeTab === "ask"}
        >
          问答与证据
        </button>
        <button
          type="button"
          className={`tab-btn ${activeTab === "wiki" ? "tab-btn-active" : ""}`}
          onClick={() => setActiveTab("wiki")}
          aria-pressed={activeTab === "wiki"}
        >
          知识 Wiki
        </button>
        <button
          type="button"
          className={`tab-btn ${activeTab === "ontology" ? "tab-btn-active" : ""}`}
          onClick={() => setActiveTab("ontology")}
          aria-pressed={activeTab === "ontology"}
        >
          场景本体
        </button>
        <button
          type="button"
          className={`tab-btn ${activeTab === "import" ? "tab-btn-active" : ""}`}
          onClick={() => setActiveTab("import")}
          aria-pressed={activeTab === "import"}
        >
          导入资料
        </button>
        <button
          type="button"
          className={`tab-btn ${activeTab === "sync" ? "tab-btn-active" : ""}`}
          onClick={() => setActiveTab("sync")}
          aria-pressed={activeTab === "sync"}
        >
          同步与索引
          {status?.sync.status === "failed" && <span className="tab-dot-error" aria-hidden="true" />}
        </button>
        <button
          type="button"
          className={`tab-btn ${activeTab === "evaluation" ? "tab-btn-active" : ""}`}
          onClick={() => setActiveTab("evaluation")}
          aria-pressed={activeTab === "evaluation"}
        >
          评测报告
        </button>
      </nav>

      <main className="main-content">
        {activeTab === "ask" && (
          <QuestionPanel
            onSubmit={handleAsk}
            backendReachable={status?.reachable ?? true}
          />
        )}

        {activeTab === "wiki" && (
          <WikiPanel
            apiClient={apiClient}
            onIndexChanged={() => {
              void refreshStatus();
            }}
          />
        )}

        {activeTab === "ontology" && (
          <OntologyPanel
            apiClient={apiClient}
            onActiveOntologyChanged={() => void refreshStatus()}
          />
        )}

        {activeTab === "import" && (
          <ImportPanel
            imports={imports}
            loadingImports={loadingImports}
            importsError={importsError}
            activeIndex={status?.active_index ?? null}
            statusReachable={status ? status.reachable : null}
            onUpload={handleUpload}
            onRetryImport={handleRetryImport}
            onRefreshImports={() => {
              void refreshImports();
              void refreshStatus();
            }}
          />
        )}

        {activeTab === "sync" && (
          <SyncPanel
            status={status}
            loading={loadingStatus}
            onRefresh={() => void refreshStatus()}
            onRetrySync={handleRetrySync}
            onRunSync={handleRunSync}
          />
        )}

        {activeTab === "evaluation" && <EvaluationReportPanel />}
      </main>
    </div>
  );
}

export default App;
