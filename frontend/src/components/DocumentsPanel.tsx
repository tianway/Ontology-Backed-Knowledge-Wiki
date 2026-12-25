import { useEffect, useRef, useState, type FormEvent } from "react";
import { errorMessage, type KnowledgeApi } from "../api";
import { canEditContent } from "../permissions";
import { ConfirmDialog } from "./ConfirmDialog";
import type { DocumentRecord, JobRecord } from "../types";

interface DocumentsPanelProps {
  apiClient: KnowledgeApi;
  kbId: string;
  revision: number;
  role?: string;
  documents: DocumentRecord[];
  jobs: JobRecord[];
  onChanged: () => Promise<void> | void;
}

const STATUS_LABELS: Record<string, string> = {
  ok: "已解析",
  parsed: "已解析",
  ready: "就绪",
  pending: "待解析",
  queued: "排队中",
  processing: "解析中",
  building: "解析中",
  running: "解析中",
  failed: "解析失败",
  error: "解析失败",
  cancelled: "已取消",
};

function statusLabel(status?: string): string {
  if (!status) return "已导入";
  return STATUS_LABELS[status.toLowerCase()] ?? status;
}

function isFailedStatus(status?: string): boolean {
  const lowered = (status ?? "").toLowerCase();
  return lowered === "failed" || lowered === "error";
}

export function DocumentsPanel({ apiClient, kbId, revision, role, documents, jobs, onChanged }: DocumentsPanelProps) {
  const canEdit = canEditContent(role);
  const canRemoveDocuments = canEdit;
  const tasks = jobs.filter((job) => job.kind === "parse" && job.state !== "completed");
  const hasPendingTask = tasks.some((job) => job.state === "queued" || job.state === "building");
  const [file, setFile] = useState<File | null>(null);
  const [title, setTitle] = useState("");
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [actingOnTask, setActingOnTask] = useState(false);
  const [documentPendingRemoval, setDocumentPendingRemoval] = useState<DocumentRecord | null>(null);
  const [deletingDocumentId, setDeletingDocumentId] = useState<string | null>(null);
  const [removeError, setRemoveError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!hasPendingTask) return;
    let stopped = false;
    let timeout = window.setTimeout(refresh, 1500);

    async function refresh() {
      try {
        await onChanged();
      } catch (err) {
        if (!stopped) setError(errorMessage(err));
      } finally {
        if (!stopped) timeout = window.setTimeout(refresh, 1500);
      }
    }

    return () => {
      stopped = true;
      window.clearTimeout(timeout);
    };
  }, [hasPendingTask, onChanged]);

  async function handleTaskAction(jobId: string, action: "retry" | "cancel") {
    setActingOnTask(true);
    setError(null);
    setNotice(null);
    try {
      if (action === "retry") {
        await apiClient.retryJob(kbId, jobId);
        setNotice("解析任务已重新排队。");
      } else {
        await apiClient.cancelJob(kbId, jobId);
        setNotice("解析任务已取消。");
      }
      await onChanged();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setActingOnTask(false);
    }
  }

  async function handleDeleteDocument(document: DocumentRecord) {
    setDeletingDocumentId(document.id);
    setRemoveError(null);
    setError(null);
    setNotice(null);
    try {
      await apiClient.deleteDocument(kbId, document.id, revision);
      setDocumentPendingRemoval(null);
      setNotice(`已移除资料：${document.title || document.filename || document.id}`);
      await onChanged();
    } catch (err) {
      setRemoveError(errorMessage(err));
    } finally {
      setDeletingDocumentId(null);
    }
  }

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    if (!file) {
      setError("请选择要导入的资料文件。");
      return;
    }
    setUploading(true);
    setError(null);
    setNotice(null);
    try {
      const response = await apiClient.uploadDocument(kbId, file, title) as { job?: JobRecord };
      setNotice(response.job ? "已接收资料：" + file.name + "，解析任务已排队。" : "已上传资料：" + file.name);
      setFile(null);
      setTitle("");
      if (inputRef.current) inputRef.current.value = "";
      await onChanged();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setUploading(false);
    }
  }

  return (
    <section className="panel" aria-label="资料导入">
      <div className="panel-heading">
        <div>
          <h2>资料</h2>
          <p className="muted">导入 PDF、DOCX、Markdown 或 TXT 文档，解析结果与来源修订绑定在当前知识库。</p>
        </div>
      </div>

      {canEdit ? (
        <form className="upload-form" noValidate onSubmit={handleSubmit}>
          <label className="field">
            <span>资料文件</span>
            <input
              ref={inputRef}
              aria-label="选择资料文件"
              type="file"
              required
              aria-invalid={error && !file ? true : undefined}
              aria-describedby={error && !file ? "documents-panel-error" : undefined}
              accept=".pdf,.docx,.md,.markdown,.txt"
              onChange={(event) => setFile(event.target.files?.[0] ?? null)}
            />
          </label>
          <label className="field">
            <span>标题（可选）</span>
            <input
              aria-label="资料标题"
              value={title}
              onChange={(event) => setTitle(event.target.value)}
              placeholder="默认使用文件名"
            />
          </label>
          <button className="primary" type="submit" disabled={uploading}>
            {uploading ? "上传中…" : "上传资料"}
          </button>
        </form>
      ) : (
        <p className="hint-text">当前角色仅可查看资料列表与解析状态，上传资料需所有者或编辑者权限。</p>
      )}

      {error ? <p id="documents-panel-error" className="error-text" role="alert">{error}</p> : null}
      {notice ? <p className="notice-text" role="status">{notice}</p> : null}

      {tasks.length > 0 ? <div className="subsection">
        <h3>处理任务（{tasks.length}）</h3>
        <ul className="card-list">{tasks.map((job) => {
          const label = job.state === "building" ? "处理中 · " + (job.progress ?? 0) + "%" : statusLabel(job.state);
          return <li key={job.id} className="item-card">
            <div className="item-card-head"><strong>{job.filename ?? "资料"}</strong><span className="badge">{label}</span></div>
            {job.error ? <p className="error-text">{job.error}</p> : null}
            {canEdit ? (
              <div className="button-row">
                {job.state === "failed" || job.state === "cancelled" ? <button type="button" disabled={actingOnTask} onClick={() => void handleTaskAction(job.id, "retry")}>重试解析</button> : null}
                {job.state === "queued" || job.state === "building" ? <button type="button" disabled={actingOnTask} onClick={() => void handleTaskAction(job.id, "cancel")}>取消任务</button> : null}
              </div>
            ) : null}
          </li>;
        })}</ul>
      </div> : null}

      <div className="subsection">
        <h3>已导入资料（{documents.length}）</h3>
        {documents.length === 0 ? (
          <p className="empty-hint">尚未导入资料。上传文档后将在此显示解析状态与来源版本。</p>
        ) : (
          <ul className="card-list">
            {documents.map((doc) => (
              <li key={doc.id} className="item-card">
                <div className="item-card-head">
                  <strong>{doc.title || doc.filename || doc.id}</strong>
                  <span className={`badge ${isFailedStatus(doc.status) ? "badge-danger" : "badge-ok"}`}>
                    {statusLabel(doc.status)}
                  </span>
                </div>
                <dl className="meta-grid">
                  <div><dt>文档标识</dt><dd>{doc.id}</dd></div>
                  {doc.version || doc.revision ? (
                    <div><dt>来源版本</dt><dd>{doc.version ?? doc.revision}</dd></div>
                  ) : null}
                  {doc.filename && doc.filename !== doc.title ? (
                    <div><dt>文件名</dt><dd>{doc.filename}</dd></div>
                  ) : null}
                  {doc.pages !== undefined ? <div><dt>页数</dt><dd>{String(doc.pages)}</dd></div> : null}
                  {doc.chunks !== undefined ? <div><dt>片段数</dt><dd>{String(doc.chunks)}</dd></div> : null}
                  {doc.created ? <div><dt>导入时间</dt><dd>{String(doc.created)}</dd></div> : null}
                </dl>
                {canRemoveDocuments ? (
                  <div className="button-row">
                    <button
                      type="button"
                      disabled={deletingDocumentId !== null}
                      onClick={() => {
                        setRemoveError(null);
                        setError(null);
                        setNotice(null);
                        setDocumentPendingRemoval(doc);
                      }}
                    >
                      移除资料
                    </button>
                  </div>
                ) : null}
              </li>
            ))}
          </ul>
        )}
      </div>

      <ConfirmDialog
        open={documentPendingRemoval !== null}
        title={`移除资料“${documentPendingRemoval?.title || documentPendingRemoval?.filename || documentPendingRemoval?.id || ""}”`}
        confirmLabel={deletingDocumentId !== null ? "正在移除…" : "确认移除"}
        danger
        busy={deletingDocumentId !== null}
        onConfirm={() => {
          if (documentPendingRemoval) void handleDeleteDocument(documentPendingRemoval);
        }}
        onCancel={() => {
          if (deletingDocumentId === null) setDocumentPendingRemoval(null);
        }}
      >
        <p>此操作仅从当前草稿移除资料及其解析结果，已发布版本会保留。</p>
        {removeError ? <p className="error-text" role="alert">{removeError}</p> : null}
      </ConfirmDialog>
    </section>
  );
}
