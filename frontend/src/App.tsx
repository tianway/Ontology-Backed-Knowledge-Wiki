import { useCallback, useEffect, useState } from "react";
import { defaultApiClient, type WikiApiClient } from "./api";
import { ImportPanel } from "./components/ImportPanel";
import { QuestionPanel } from "./components/QuestionPanel";
import { StatusBar } from "./components/StatusBar";
import { SyncPanel } from "./components/SyncPanel";
import type { ImportJobRecord, QuerySubmission, SystemStatus, UploadMetadata } from "./types";

type TabId = "ask" | "import" | "sync";

interface AppProps {
  apiClient?: WikiApiClient;
}

export function App({ apiClient = defaultApiClient }: AppProps) {
  const [activeTab, setActiveTab] = useState<TabId>("ask");
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [loadingStatus, setLoadingStatus] = useState(false);

  const [imports, setImports] = useState<ImportJobRecord[]>([]);
  const [loadingImports, setLoadingImports] = useState(false);
  const [importsError, setImportsError] = useState<string | null>(null);

  const refreshStatus = useCallback(async () => {
    setLoadingStatus(true);
    try {
      const next = await apiClient.getStatus();
      setStatus(next);
    } finally {
      setLoadingStatus(false);
    }
  }, [apiClient]);

  const refreshImports = useCallback(async () => {
    setLoadingImports(true);
    setImportsError(null);
    try {
      const list = await apiClient.listImports();
      setImports((prev) => {
        const prevById = new Map(prev.map((item) => [item.job_id, item]));
        return list.map((item) => {
          if (item.warnings && item.warnings.length > 0) return item;
          const prior = prevById.get(item.job_id);
          if (
            prior?.warnings &&
            prior.warnings.length > 0 &&
            prior.status === item.status &&
            prior.index_status === item.index_status
          ) {
            return { ...item, warnings: prior.warnings };
          }
          return item;
        });
      });
    } catch (err) {
      setImportsError(err instanceof Error ? err.message : "Failed to load import manifest.");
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
    }
  }, [activeTab, refreshImports]);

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
    setStatus(next);
  }

  async function handleRunSync(revision?: string) {
    const next = await apiClient.runSync(revision);
    setStatus(next);
  }

  return (
    <div className="app-shell">
      <StatusBar
        status={status}
        loading={loadingStatus}
        onRefresh={() => void refreshStatus()}
        onOpenSyncTab={() => setActiveTab("sync")}
      />

      <nav className="tab-nav" aria-label="Workspace views">
        <button
          type="button"
          className={`tab-btn ${activeTab === "ask" ? "tab-btn-active" : ""}`}
          onClick={() => setActiveTab("ask")}
          aria-pressed={activeTab === "ask"}
        >
          Question &amp; Evidence
        </button>
        <button
          type="button"
          className={`tab-btn ${activeTab === "import" ? "tab-btn-active" : ""}`}
          onClick={() => setActiveTab("import")}
          aria-pressed={activeTab === "import"}
        >
          Local File Import
        </button>
        <button
          type="button"
          className={`tab-btn ${activeTab === "sync" ? "tab-btn-active" : ""}`}
          onClick={() => setActiveTab("sync")}
          aria-pressed={activeTab === "sync"}
        >
          Sync &amp; Index Status
          {status?.sync.status === "failed" && <span className="tab-dot-error" aria-hidden="true" />}
        </button>
      </nav>

      <main className="main-content">
        {activeTab === "ask" && (
          <QuestionPanel
            onSubmit={handleAsk}
            backendReachable={status?.reachable ?? true}
          />
        )}

        {activeTab === "import" && (
          <ImportPanel
            imports={imports}
            loadingImports={loadingImports}
            importsError={importsError}
            onUpload={handleUpload}
            onRetryImport={handleRetryImport}
            onRefreshImports={() => void refreshImports()}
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
      </main>
    </div>
  );
}

export default App;
