import { ChangeEvent, FormEvent, useRef, useState } from "react";
import {
  ACCEPTED_UPLOAD_EXTENSIONS,
  ApiClientError,
  isSupportedUploadFile,
  validateEffectiveDateRange,
} from "../api";
import type { ImportJobRecord, UploadMetadata } from "../types";

interface ImportPanelProps {
  imports: ImportJobRecord[];
  loadingImports: boolean;
  importsError: string | null;
  onUpload: (file: File, metadata: UploadMetadata) => Promise<ImportJobRecord>;
  onRetryImport: (jobId: string) => Promise<ImportJobRecord>;
  onRefreshImports: () => void;
}

const DEFAULT_METADATA: UploadMetadata = {
  title: "",
  issuing_authority: "",
  official_url: "",
  publication_date: "",
  effective_from: "",
  effective_to: "",
  validity_status: "unknown",
  jurisdiction: "national",
  auto_compile: true,
};

function defaultTitleFromFile(file: File): string {
  return file.name.replace(/\.[^.]+$/, "");
}

function isSuccessState(value?: string | null): boolean {
  const s = (value ?? "").trim().toLowerCase();
  return s === "indexed" || s === "succeeded" || s === "ok" || s === "completed";
}

function isFailureState(value?: string | null): boolean {
  const s = (value ?? "").trim().toLowerCase();
  return s === "failed" || s === "error";
}

function isInProgressState(value?: string | null): boolean {
  const s = (value ?? "").trim().toLowerCase();
  return s === "queued" || s === "parsing" || s === "compiling" || s === "running" || s === "indexing";
}

function isPendingIndexState(value?: string | null): boolean {
  const s = (value ?? "").trim().toLowerCase();
  return (
    s === "pending" ||
    s === "queued" ||
    s === "running" ||
    s === "skipped" ||
    s === "not_indexed"
  );
}

function isFullyIndexed(job: ImportJobRecord): boolean {
  if (!isSuccessState(job.status)) return false;
  if (
    isFailureState(job.parse_status) ||
    job.parse_status?.trim().toLowerCase() === "partial" ||
    isFailureState(job.ocr_status)
  ) {
    return false;
  }
  if (!job.index_status?.trim()) return true;
  return isSuccessState(job.index_status);
}

function displayWarningsForJob(job: ImportJobRecord): string[] {
  if (job.warnings && job.warnings.length > 0) {
    return job.warnings;
  }
  if (job.error || isFailureState(job.status)) {
    return [];
  }
  if (isInProgressState(job.status)) {
    return [
      "Import is still in progress; source is not yet published to the active search index.",
    ];
  }
  if (
    isPendingIndexState(job.index_status) ||
    (job.status.trim().toLowerCase() === "parsed" && !isSuccessState(job.index_status))
  ) {
    return [
      "Not yet indexed in the active search index; compile, commit, and sync are required before queries can retrieve this source.",
    ];
  }
  return [];
}

function jobStatusClass(job: ImportJobRecord): string {
  if (isFailureState(job.status) || isFailureState(job.index_status)) return "chip chip-danger";
  if (isFullyIndexed(job)) return "chip chip-ok";
  return "chip chip-warn";
}

function indexStatusClass(indexStatus?: string | null): string {
  if (isFailureState(indexStatus)) return "chip chip-danger";
  if (isSuccessState(indexStatus)) return "chip chip-ok";
  return "chip chip-warn";
}

function importResultHeading(job: ImportJobRecord, fullyIndexed: boolean, hasWarnings: boolean): string {
  if (isInProgressState(job.status)) {
    return `Import in progress for ${job.filename} (${job.status}):`;
  }
  const idxStatus = job.index_status?.trim().toLowerCase();
  if (idxStatus === "pending") {
    return `Imported ${job.filename} (index pending):`;
  }
  if (idxStatus === "skipped") {
    return `Imported ${job.filename} (index skipped):`;
  }
  if (!fullyIndexed) {
    return `Imported ${job.filename} (${job.status}):`;
  }
  if (hasWarnings) {
    return `Imported ${job.filename} with warnings:`;
  }
  return `Imported ${job.filename}:`;
}

export function ImportPanel({
  imports,
  loadingImports,
  importsError,
  onUpload,
  onRetryImport,
  onRefreshImports,
}: ImportPanelProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [metadata, setMetadata] = useState<UploadMetadata>(() => ({ ...DEFAULT_METADATA }));
  const [uploading, setUploading] = useState(false);
  const [retryingJobId, setRetryingJobId] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [lastResult, setLastResult] = useState<ImportJobRecord | null>(null);

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    setUploadError(null);
    setLastResult(null);
    const file = event.target.files?.[0] ?? null;
    if (!file) {
      if (selectedFile !== null) {
        setMetadata({ ...DEFAULT_METADATA });
      }
      setSelectedFile(null);
      return;
    }
    if (!isSupportedUploadFile(file.name)) {
      if (selectedFile !== null) {
        setMetadata({ ...DEFAULT_METADATA });
      }
      setSelectedFile(null);
      if (fileInputRef.current) fileInputRef.current.value = "";
      setUploadError(
        `Unsupported file format "${file.name}". Please upload ${ACCEPTED_UPLOAD_EXTENSIONS.join(", ")}.`,
      );
      return;
    }
    const switchingFiles = selectedFile !== null;
    setSelectedFile(file);
    if (switchingFiles) {
      setMetadata({
        ...DEFAULT_METADATA,
        title: defaultTitleFromFile(file),
      });
    } else {
      setMetadata((prev) => ({
        ...prev,
        title: prev.title.trim() ? prev.title : defaultTitleFromFile(file),
      }));
    }
  }

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    if (!selectedFile) {
      setUploadError("Select a PDF, DOCX, Markdown, or TXT file first.");
      return;
    }
    const dateRangeError = validateEffectiveDateRange(
      metadata.effective_from,
      metadata.effective_to,
    );
    if (dateRangeError) {
      setUploadError(dateRangeError);
      return;
    }
    setUploadError(null);
    setLastResult(null);
    setUploading(true);
    try {
      const result = await onUpload(selectedFile, metadata);
      setLastResult(result);
      if (result.status === "failed" || result.error) {
        const stage = result.error_stage ? `[${result.error_stage}] ` : "";
        setUploadError(`${stage}${result.error || "Import failed during processing."}`);
      } else {
        setSelectedFile(null);
        setMetadata({ ...DEFAULT_METADATA });
        if (fileInputRef.current) fileInputRef.current.value = "";
      }
    } catch (err) {
      if (err instanceof ApiClientError) {
        const prefix = err.stage ? `[${err.stage}] ` : "";
        const fieldInfo = err.field ? ` (${err.field})` : "";
        setUploadError(`${prefix}${err.message}${fieldInfo}`);
      } else {
        setUploadError(err instanceof Error ? err.message : "Upload failed.");
      }
    } finally {
      setUploading(false);
    }
  }

  async function handleRetry(jobId: string) {
    setRetryingJobId(jobId);
    setUploadError(null);
    setLastResult(null);
    try {
      const result = await onRetryImport(jobId);
      setLastResult(result);
      if (result.status === "failed" || result.error) {
        const stage = result.error_stage ? `[${result.error_stage}] ` : "";
        setUploadError(`${stage}${result.error || "Retry failed."}`);
      }
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Retry request failed.");
    } finally {
      setRetryingJobId(null);
    }
  }

  return (
    <div className="panel-stack">
      <section className="card">
        <div className="section-heading">
          <h2>Manual Local File Import</h2>
          <p className="muted-note">
            Upload local PDF (including scanned PDFs via OCR), DOCX, Markdown, or TXT files.
            Original snapshots and extracted text are preserved; parse, OCR, or index errors are
            surfaced below and can be retried.
          </p>
        </div>

        <form onSubmit={handleSubmit} className="upload-form">
          <div className="file-dropzone">
            <label htmlFor="local-file-input" className="field-label">
              Source document ({ACCEPTED_UPLOAD_EXTENSIONS.join(", ")})
            </label>
            <input
              ref={fileInputRef}
              id="local-file-input"
              type="file"
              accept={ACCEPTED_UPLOAD_EXTENSIONS.join(",")}
              onChange={handleFileChange}
              disabled={uploading}
            />
            {selectedFile && (
              <p className="selected-file-info">
                Selected: <strong>{selectedFile.name}</strong> (
                {Math.max(1, Math.round(selectedFile.size / 1024))} KB)
              </p>
            )}
          </div>

          <div className="metadata-grid">
            <label className="field">
              <span className="field-label">Document title</span>
              <input
                type="text"
                value={metadata.title}
                onChange={(e) => setMetadata((m) => ({ ...m, title: e.target.value }))}
                placeholder="Regulation or procedural guide title"
                disabled={uploading}
              />
            </label>

            <label className="field">
              <span className="field-label">Issuing authority</span>
              <input
                type="text"
                value={metadata.issuing_authority}
                onChange={(e) => setMetadata((m) => ({ ...m, issuing_authority: e.target.value }))}
                placeholder="e.g. State Council / Shaanxi Provincial Government"
                disabled={uploading}
              />
            </label>

            <label className="field">
              <span className="field-label">Official URL (optional)</span>
              <input
                type="url"
                value={metadata.official_url}
                onChange={(e) => setMetadata((m) => ({ ...m, official_url: e.target.value }))}
                placeholder="https://www.gov.cn/..."
                disabled={uploading}
              />
            </label>

            <label className="field">
              <span className="field-label">Publication date</span>
              <input
                type="date"
                value={metadata.publication_date}
                onChange={(e) => setMetadata((m) => ({ ...m, publication_date: e.target.value }))}
                disabled={uploading}
              />
            </label>

            <label className="field">
              <span className="field-label">Effective from (inclusive, optional)</span>
              <input
                type="date"
                value={metadata.effective_from}
                onChange={(e) => setMetadata((m) => ({ ...m, effective_from: e.target.value }))}
                disabled={uploading}
              />
            </label>

            <label className="field">
              <span className="field-label">Effective to (exclusive, optional)</span>
              <input
                type="date"
                value={metadata.effective_to}
                onChange={(e) => setMetadata((m) => ({ ...m, effective_to: e.target.value }))}
                disabled={uploading}
              />
              <span className="field-hint">
                End date is exclusive (no longer in force on or after this date).
              </span>
            </label>

            <label className="field">
              <span className="field-label">Validity status</span>
              <select
                value={metadata.validity_status}
                onChange={(e) => setMetadata((m) => ({ ...m, validity_status: e.target.value }))}
                disabled={uploading}
              >
                <option value="unknown">Unknown</option>
                <option value="effective">Effective (current)</option>
                <option value="amended">Amended</option>
                <option value="repealed">Repealed / expired</option>
                <option value="draft">Draft</option>
              </select>
            </label>

            <label className="field">
              <span className="field-label">Jurisdiction scope</span>
              <select
                value={metadata.jurisdiction}
                onChange={(e) => setMetadata((m) => ({ ...m, jurisdiction: e.target.value }))}
                disabled={uploading}
              >
                <option value="national">National (PRC)</option>
                <option value="shaanxi">Shaanxi Provincial</option>
              </select>
            </label>
          </div>

          <label className="checkbox-field">
            <input
              type="checkbox"
              checked={metadata.auto_compile}
              onChange={(e) => setMetadata((m) => ({ ...m, auto_compile: e.target.checked }))}
              disabled={uploading}
            />
            <span>Compile source Wiki page and update local index after parsing</span>
          </label>

          <div className="form-actions">
            <button type="submit" className="btn btn-primary" disabled={uploading}>
              {uploading ? "Uploading & parsing…" : "Import File"}
            </button>
          </div>
        </form>

        {uploadError && (
          <div className="alert alert-error" role="alert">
            <strong>Import error:</strong> {uploadError}
            {lastResult?.warnings && lastResult.warnings.length > 0 && (
              <ul className="compact-list" data-testid="import-warnings">
                {lastResult.warnings.map((warning, idx) => (
                  <li key={idx}>{warning}</li>
                ))}
              </ul>
            )}
          </div>
        )}

        {lastResult && !lastResult.error && lastResult.status !== "failed" && (() => {
          const warnings = displayWarningsForJob(lastResult);
          const hasWarnings = warnings.length > 0;
          const fullyIndexed = isFullyIndexed(lastResult);
          const isWarn = !fullyIndexed || hasWarnings;
          return (
            <div
              className={`alert ${isWarn ? "alert-warn" : "alert-ok"}`}
              role="status"
              data-testid="import-result"
            >
              <strong>{importResultHeading(lastResult, fullyIndexed, hasWarnings)}</strong>{" "}
              {lastResult.duplicate
                ? `Identical content already exists (duplicate avoided). Status: ${lastResult.status}.`
                : `Status: ${lastResult.status}.`}
              {lastResult.parse_status && ` Parse: ${lastResult.parse_status}.`}
              {lastResult.ocr_status && ` OCR: ${lastResult.ocr_status}.`}
              {lastResult.index_status && ` Index: ${lastResult.index_status}.`}
              {typeof lastResult.chunk_count === "number" && ` Chunks: ${lastResult.chunk_count}.`}
              {lastResult.wiki_page && (
                <>
                  {" "}
                  Wiki page: <code>{lastResult.wiki_page}</code>
                </>
              )}
              {hasWarnings && (
                <ul className="compact-list" data-testid="import-warnings">
                  {warnings.map((warning, idx) => (
                    <li key={idx}>{warning}</li>
                  ))}
                </ul>
              )}
            </div>
          );
        })()}
      </section>

      <section className="card">
        <div className="card-header-row">
          <div>
            <h3>Import Manifest &amp; Parse / Index Status</h3>
            <p className="muted-note">
              Tracks checksum deduplication, OCR/parse status, index state, and retryable failures.
            </p>
          </div>
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={onRefreshImports}
            disabled={loadingImports}
          >
            {loadingImports ? "Loading…" : "Reload manifest"}
          </button>
        </div>

        {importsError && (
          <div className="alert alert-warn" role="alert">
            <strong>Could not load import manifest:</strong> {importsError}
          </div>
        )}

        {imports.length === 0 && !importsError ? (
          <p className="muted-note">No local imports recorded yet.</p>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>File / Source</th>
                  <th>Overall</th>
                  <th>Parse / OCR</th>
                  <th>Index</th>
                  <th>Wiki Page / Warnings / Error</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {imports.map((job) => (
                  <tr key={job.job_id}>
                    <td>
                      <div className="cell-primary">{job.filename}</div>
                      <div className="cell-sub">
                        {job.source_id && <code>{job.source_id}</code>}
                        {job.duplicate && <span className="chip chip-neutral">duplicate</span>}
                      </div>
                    </td>
                    <td>
                      <span className={jobStatusClass(job)}>
                        {job.status}
                      </span>
                    </td>
                    <td>
                      <div>Parse: {job.parse_status || "—"}</div>
                      <div className="cell-sub">OCR: {job.ocr_status || "—"}</div>
                    </td>
                    <td>
                      {job.index_status ? (
                        <span className={indexStatusClass(job.index_status)}>
                          {job.index_status}
                        </span>
                      ) : (
                        "—"
                      )}
                      {typeof job.chunk_count === "number" && (
                        <div className="cell-sub">{job.chunk_count} chunks</div>
                      )}
                    </td>
                    <td>
                      {(() => {
                        const warnings = displayWarningsForJob(job);
                        return (
                          <>
                            {job.error ? (
                              <div className="error-cell">
                                {job.error_stage && (
                                  <span className="chip chip-danger">{job.error_stage}</span>
                                )}{" "}
                                <span>{job.error}</span>
                              </div>
                            ) : job.wiki_page ? (
                              <code>{job.wiki_page}</code>
                            ) : warnings.length === 0 ? (
                              "—"
                            ) : null}
                            {warnings.length > 0 && (
                              <ul className="compact-list warning-cell">
                                {warnings.map((warning, idx) => (
                                  <li key={idx}>{warning}</li>
                                ))}
                              </ul>
                            )}
                          </>
                        );
                      })()}
                    </td>
                    <td>
                      {(job.can_retry || job.status === "failed") && (
                        <button
                          type="button"
                          className="btn btn-ghost btn-xs"
                          onClick={() => handleRetry(job.job_id)}
                          disabled={retryingJobId === job.job_id}
                        >
                          {retryingJobId === job.job_id ? "Retrying…" : "Retry"}
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
