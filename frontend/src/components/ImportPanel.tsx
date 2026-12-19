import { ChangeEvent, FormEvent, useRef, useState } from "react";
import {
  ACCEPTED_UPLOAD_EXTENSIONS,
  ApiClientError,
  isSupportedUploadFile,
  validateEffectiveDateRange,
} from "../api";
import type { ImportJobRecord, IndexMetadata, UploadMetadata } from "../types";

interface ImportPanelProps {
  imports: ImportJobRecord[];
  loadingImports: boolean;
  importsError: string | null;
  activeIndex?: IndexMetadata | null;
  statusReachable?: boolean | null;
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


const IMPORT_STATUS_LABELS: Record<string, string> = {
  queued: "排队中",
  parsing: "解析中",
  parsed: "已解析",
  compiling: "编译中",
  indexed: "已索引",
  succeeded: "成功",
  failed: "失败",
  error: "错误",
  unknown: "未知",
  pending: "待处理",
  skipped: "已跳过",
  not_indexed: "未入索引",
  not_needed: "无需处理",
  ok: "正常",
  partial: "部分完成",
  applied: "已应用",
  running: "运行中",
  indexing: "索引中",
};

export function importStatusLabel(value?: string | null): string {
  const raw = (value ?? "").trim();
  if (!raw) return "—";
  const key = raw.toLowerCase();
  return IMPORT_STATUS_LABELS[key] ?? raw;
}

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

type ActiveIndexMembership = "indexed" | "not_indexed" | "unknown";

interface EffectiveIndexInfo {
  membership: ActiveIndexMembership;
  label: string;
  chipClass: string;
}

function resolveActiveIndexMembership(
  job: ImportJobRecord,
  activeSourceIds: Set<string> | null,
): ActiveIndexMembership {
  if (!activeSourceIds) return "unknown";
  const sourceId = job.source_id?.trim();
  if (!sourceId) return "unknown";
  return activeSourceIds.has(sourceId) ? "indexed" : "not_indexed";
}

function hasParseFailure(job: ImportJobRecord): boolean {
  return isFailureState(job.parse_status) || isFailureState(job.ocr_status);
}

function isPartialParse(job: ImportJobRecord): boolean {
  return job.parse_status?.trim().toLowerCase() === "partial";
}

function hasParseOrOcrIssue(job: ImportJobRecord): boolean {
  return hasParseFailure(job) || isPartialParse(job);
}

function hasActiveIndexMetadata(activeIndex?: IndexMetadata | null): boolean {
  if (!activeIndex) return false;
  return Boolean(
    activeIndex.index_version ||
      activeIndex.wiki_revision ||
      Array.isArray(activeIndex.source_ids),
  );
}

export function isStaleIndexingWarning(warning: string): boolean {
  return /auto[_ -]?compile disabled|auto[_ -]?commit(?:\/auto[_ -]?sync)? skipped|auto[_ -]?commit disabled|auto[_ -]?sync skipped|auto[_ -]?sync disabled|not yet indexed|active index (?:status|metadata) is unavailable|尚未进入活动搜索索引|活动索引(?:状态|元数据)不可用/i.test(
    warning,
  );
}

export function isConfirmedIndexedJob(
  job: ImportJobRecord,
  activeSourceIds: Set<string> | null,
): boolean {
  if (!activeSourceIds) return false;
  if (
    job.error ||
    isFailureState(job.status) ||
    isFailureState(job.index_status) ||
    isInProgressState(job.status)
  ) {
    return false;
  }
  const sourceId = job.source_id?.trim();
  return Boolean(sourceId && activeSourceIds.has(sourceId));
}

function resolveEffectiveIndexInfo(
  job: ImportJobRecord,
  activeSourceIds: Set<string> | null,
  statusReachable?: boolean | null,
  hasActiveMeta = true,
): EffectiveIndexInfo {
  const membership = resolveActiveIndexMembership(job, activeSourceIds);
  if (isFailureState(job.status) || isFailureState(job.index_status) || job.error) {
    return {
      membership,
      label: importStatusLabel(job.index_status || "failed"),
      chipClass: "chip chip-danger",
    };
  }
  if (isInProgressState(job.status)) {
    return {
      membership,
      label: importStatusLabel(job.index_status || "pending"),
      chipClass: "chip chip-warn",
    };
  }
  if (statusReachable === false || !hasActiveMeta) {
    return {
      membership: "unknown",
      label: "未知",
      chipClass: "chip chip-warn",
    };
  }
  if (activeSourceIds !== null && !job.source_id?.trim()) {
    return {
      membership: "unknown",
      label: "未知",
      chipClass: "chip chip-warn",
    };
  }
  if (membership === "indexed") {
    return {
      membership,
      label: "已索引",
      chipClass: hasParseFailure(job)
        ? "chip chip-danger"
        : isPartialParse(job)
          ? "chip chip-warn"
          : "chip chip-ok",
    };
  }
  if (membership === "not_indexed") {
    const raw = job.index_status?.trim();
    const label = raw && !isSuccessState(raw) ? importStatusLabel(raw) : "待处理";
    return {
      membership,
      label,
      chipClass: "chip chip-warn",
    };
  }
  if (isSuccessState(job.index_status) && isSuccessState(job.status)) {
    return {
      membership,
      label: importStatusLabel(job.index_status || "indexed"),
      chipClass: hasParseFailure(job)
        ? "chip chip-danger"
        : isPartialParse(job)
          ? "chip chip-warn"
          : "chip chip-ok",
    };
  }
  const raw = job.index_status?.trim();
  if (raw) {
    return {
      membership,
      label: importStatusLabel(raw),
      chipClass: "chip chip-warn",
    };
  }
  return {
    membership,
    label: "未知",
    chipClass: "chip chip-warn",
  };
}

function isFullyIndexed(
  job: ImportJobRecord,
  activeSourceIds: Set<string> | null,
  statusReachable?: boolean | null,
  hasActiveMeta = true,
): boolean {
  if (
    job.error ||
    isFailureState(job.status) ||
    isFailureState(job.index_status) ||
    isInProgressState(job.status)
  ) {
    return false;
  }
  if (hasParseOrOcrIssue(job)) {
    return false;
  }
  if (statusReachable === false || !hasActiveMeta) {
    return false;
  }
  if (activeSourceIds !== null && !job.source_id?.trim()) {
    return false;
  }
  const membership = resolveActiveIndexMembership(job, activeSourceIds);
  if (membership === "indexed") {
    return true;
  }
  if (membership === "not_indexed") {
    return false;
  }
  if (!isSuccessState(job.status)) return false;
  if (!job.index_status?.trim()) return true;
  return isSuccessState(job.index_status);
}

function displayWarningsForJob(
  job: ImportJobRecord,
  activeSourceIds: Set<string> | null,
  statusReachable?: boolean | null,
  hasActiveMeta = true,
): string[] {
  const membership = resolveActiveIndexMembership(job, activeSourceIds);
  const confirmedIndexed = isConfirmedIndexedJob(job, activeSourceIds);
  const explicitWarnings = (job.warnings ?? []).filter((warning) =>
    confirmedIndexed ? !isStaleIndexingWarning(warning) : true,
  );
  const warnings = [...explicitWarnings];
  const addWarning = (msg: string) => {
    if (!warnings.includes(msg)) warnings.push(msg);
  };

  if (job.error || isFailureState(job.status) || isFailureState(job.index_status)) {
    return warnings;
  }
  if (hasParseFailure(job)) {
    if (!warnings.some((w) => /\b(parse|ocr)\b/i.test(w))) {
      addWarning("解析或 OCR 失败：提取的文本不完整或不可用。");
    }
  } else if (isPartialParse(job) && !warnings.some((w) => /partial/i.test(w))) {
    addWarning("文档仅完成部分解析；依赖其内容前请先审阅提取结果。");
  }
  if (isInProgressState(job.status)) {
    if (!warnings.some((w) => /still in progress/i.test(w))) {
      addWarning(
        "导入仍在进行中；该来源尚未发布到活动搜索索引。",
      );
    }
    return warnings;
  }
  if (statusReachable === false) {
    addWarning(
      "活动索引状态不可用，暂时无法确认该来源是否已发布到活动搜索索引。",
    );
    return warnings;
  }
  if (!hasActiveMeta) {
    addWarning(
      "活动索引元数据不可用，暂时无法确认该来源是否已发布到活动搜索索引。",
    );
    return warnings;
  }
  if (activeSourceIds !== null && !job.source_id?.trim()) {
    addWarning(
      "缺少来源编号（source_id），暂时无法确认该来源是否已发布到活动搜索索引。",
    );
    return warnings;
  }
  if (membership === "indexed") {
    return warnings;
  }
  if (membership === "not_indexed") {
    if (!warnings.some(isStaleIndexingWarning)) {
      addWarning(
        "尚未进入活动搜索索引；需完成编译、提交并同步后，查询才能检索到该来源。",
      );
    }
    return warnings;
  }
  if (
    !warnings.some(isStaleIndexingWarning) &&
    (isPendingIndexState(job.index_status) ||
      (job.status.trim().toLowerCase() === "parsed" && !isSuccessState(job.index_status)))
  ) {
    addWarning(
      "活动索引状态不可用，暂时无法确认该来源是否已发布到活动搜索索引。",
    );
  }
  return warnings;
}

function jobStatusClass(
  job: ImportJobRecord,
  activeSourceIds: Set<string> | null,
  statusReachable?: boolean | null,
  warnings: string[] = [],
  hasActiveMeta = true,
): string {
  if (
    isFailureState(job.status) ||
    isFailureState(job.index_status) ||
    hasParseFailure(job)
  ) {
    return "chip chip-danger";
  }
  if (isFullyIndexed(job, activeSourceIds, statusReachable, hasActiveMeta) && warnings.length === 0) {
    return "chip chip-ok";
  }
  return "chip chip-warn";
}

function rawIndexStatus(job: ImportJobRecord): string {
  return (job.index_status ?? "").trim().toLowerCase();
}

function importResultHeading(
  job: ImportJobRecord,
  fullyIndexed: boolean,
  hasWarnings: boolean,
  effectiveIndex: EffectiveIndexInfo,
  activeSourceIds: Set<string> | null,
  statusReachable?: boolean | null,
  hasActiveMeta = true,
): string {
  if (isInProgressState(job.status)) {
    return `${job.filename} 正在导入（${importStatusLabel(job.status)}）：`;
  }
  if (hasParseFailure(job)) {
    return `已导入 ${job.filename}，但解析/OCR 失败：`;
  }
  if (isPartialParse(job)) {
    return `已导入 ${job.filename}（部分解析）：`;
  }
  if (fullyIndexed) {
    return hasWarnings
      ? `已导入 ${job.filename}（含警告）：`
      : `已导入 ${job.filename}：`;
  }
  if (
    statusReachable === false ||
    !hasActiveMeta ||
    (activeSourceIds !== null && !job.source_id?.trim())
  ) {
    return `已导入 ${job.filename}（索引状态未知）：`;
  }
  if (effectiveIndex.membership === "not_indexed") {
    return rawIndexStatus(job) === "skipped"
      ? `已导入 ${job.filename}（已跳过索引）：`
      : `已导入 ${job.filename}（等待索引）：`;
  }
  const idxStatus = rawIndexStatus(job);
  if (idxStatus === "pending") {
    return `已导入 ${job.filename}（等待索引）：`;
  }
  if (idxStatus === "skipped") {
    return `已导入 ${job.filename}（已跳过索引）：`;
  }
  if (effectiveIndex.membership === "unknown") {
    return `已导入 ${job.filename}（索引状态未知）：`;
  }
  return `已导入 ${job.filename}（${importStatusLabel(job.status)}）：`;
}

export function ImportPanel({
  imports,
  loadingImports,
  importsError,
  activeIndex,
  statusReachable,
  onUpload,
  onRetryImport,
  onRefreshImports,
}: ImportPanelProps) {
  const hasActiveMeta = statusReachable !== false && hasActiveIndexMetadata(activeIndex);
  const activeSourceIds =
    statusReachable !== false && Array.isArray(activeIndex?.source_ids)
      ? new Set(activeIndex.source_ids)
      : null;
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [metadata, setMetadata] = useState<UploadMetadata>(() => ({ ...DEFAULT_METADATA }));
  const [uploading, setUploading] = useState(false);
  const [retryingJobId, setRetryingJobId] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [lastResult, setLastResult] = useState<ImportJobRecord | null>(null);
  const effectiveLastResult = lastResult
    ? (imports.find((item) => item.job_id === lastResult.job_id) ?? lastResult)
    : null;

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
        `不支持的文件格式“${file.name}”。请上传 ${ACCEPTED_UPLOAD_EXTENSIONS.join("、")} 格式的文件。`,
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
      setUploadError("请先选择 PDF、DOCX、Markdown 或 TXT 文件。");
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
        setUploadError(`${stage}${result.error || "处理过程中导入失败。"}`);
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
        setUploadError(err instanceof Error ? err.message : "上传失败。");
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
        setUploadError(`${stage}${result.error || "重试失败。"}`);
      }
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "重试请求失败。");
    } finally {
      setRetryingJobId(null);
    }
  }

  return (
    <div className="panel-stack">
      <section className="card">
        <div className="section-heading">
          <h2>导入资料到知识 Wiki</h2>
          <p className="muted-note">
            上传 PDF（扫描版支持 OCR）、DOCX、Markdown 或 TXT 文件，解析后生成可阅读、可纠错的知识 Wiki 页面；出错可在下方重试。
          </p>
        </div>

        <form onSubmit={handleSubmit} className="upload-form">
          <div className="file-dropzone">
            <label htmlFor="local-file-input" className="field-label">
              来源文档（{ACCEPTED_UPLOAD_EXTENSIONS.join("、")}）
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
                已选择：<strong>{selectedFile.name}</strong>（
                {Math.max(1, Math.round(selectedFile.size / 1024))} KB）
              </p>
            )}
          </div>

          <div className="metadata-grid">
            <label className="field">
              <span className="field-label">文档标题</span>
              <input
                type="text"
                value={metadata.title}
                onChange={(e) => setMetadata((m) => ({ ...m, title: e.target.value }))}
                placeholder="法规或办事指南标题"
                disabled={uploading}
              />
            </label>

            <label className="field">
              <span className="field-label">发布机关</span>
              <input
                type="text"
                value={metadata.issuing_authority}
                onChange={(e) => setMetadata((m) => ({ ...m, issuing_authority: e.target.value }))}
                placeholder="例如：国务院 / 陕西省人民政府"
                disabled={uploading}
              />
            </label>

            <label className="field">
              <span className="field-label">官方网址（可选）</span>
              <input
                type="url"
                value={metadata.official_url}
                onChange={(e) => setMetadata((m) => ({ ...m, official_url: e.target.value }))}
                placeholder="https://www.gov.cn/..."
                disabled={uploading}
              />
            </label>

            <label className="field">
              <span className="field-label">发布日期</span>
              <input
                type="date"
                value={metadata.publication_date}
                onChange={(e) => setMetadata((m) => ({ ...m, publication_date: e.target.value }))}
                disabled={uploading}
              />
            </label>

            <label className="field">
              <span className="field-label">生效起始日期（含当日，可选）</span>
              <input
                type="date"
                value={metadata.effective_from}
                onChange={(e) => setMetadata((m) => ({ ...m, effective_from: e.target.value }))}
                disabled={uploading}
              />
            </label>

            <label className="field">
              <span className="field-label">失效日期（不含当日，可选）</span>
              <input
                type="date"
                value={metadata.effective_to}
                onChange={(e) => setMetadata((m) => ({ ...m, effective_to: e.target.value }))}
                disabled={uploading}
              />
              <span className="field-hint">
                失效日期为不含当日（自该日期起不再有效）。
              </span>
            </label>

            <label className="field">
              <span className="field-label">效力状态</span>
              <select
                value={metadata.validity_status}
                onChange={(e) => setMetadata((m) => ({ ...m, validity_status: e.target.value }))}
                disabled={uploading}
              >
                <option value="unknown">未知</option>
                <option value="effective">现行有效</option>
                <option value="amended">已修订</option>
                <option value="repealed">已废止 / 已失效</option>
                <option value="draft">草案</option>
              </select>
            </label>

            <label className="field">
              <span className="field-label">管辖范围</span>
              <select
                value={metadata.jurisdiction}
                onChange={(e) => setMetadata((m) => ({ ...m, jurisdiction: e.target.value }))}
                disabled={uploading}
              >
                <option value="national">国家（中国）</option>
                <option value="shaanxi">陕西省</option>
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
            <span>解析后编译来源 Wiki 页面并更新本地索引</span>
          </label>

          <div className="form-actions">
            <button type="submit" className="btn btn-primary" disabled={uploading}>
              {uploading ? "正在上传并解析…" : "导入文件"}
            </button>
          </div>
        </form>

        {uploadError && (
          <div className="alert alert-error" role="alert">
            <strong>导入错误：</strong>{uploadError}
            {effectiveLastResult?.warnings && effectiveLastResult.warnings.length > 0 && (
              <ul className="compact-list" data-testid="import-warnings">
                {effectiveLastResult.warnings.map((warning, idx) => (
                  <li key={idx}>{warning}</li>
                ))}
              </ul>
            )}
          </div>
        )}

        {effectiveLastResult && !effectiveLastResult.error && effectiveLastResult.status !== "failed" && (() => {
          const warnings = displayWarningsForJob(
            effectiveLastResult,
            activeSourceIds,
            statusReachable,
            hasActiveMeta,
          );
          const hasWarnings = warnings.length > 0;
          const fullyIndexed = isFullyIndexed(
            effectiveLastResult,
            activeSourceIds,
            statusReachable,
            hasActiveMeta,
          );
          const effectiveIndex = resolveEffectiveIndexInfo(
            effectiveLastResult,
            activeSourceIds,
            statusReachable,
            hasActiveMeta,
          );
          const isParseErr = hasParseFailure(effectiveLastResult);
          const isWarn = !fullyIndexed || hasWarnings;
          const bannerClass = isParseErr ? "alert-error" : isWarn ? "alert-warn" : "alert-ok";
          return (
            <div
              className={`alert ${bannerClass}`}
              role="status"
              data-testid="import-result"
            >
              <strong>
                {importResultHeading(
                  effectiveLastResult,
                  fullyIndexed,
                  hasWarnings,
                  effectiveIndex,
                  activeSourceIds,
                  statusReachable,
                  hasActiveMeta,
                )}
              </strong>{" "}
              {effectiveLastResult.duplicate
                ? `已存在内容完全相同的文件（已避免重复导入）。状态：${importStatusLabel(effectiveLastResult.status)}。`
                : `状态：${importStatusLabel(effectiveLastResult.status)}。`}
              {effectiveLastResult.parse_status && ` 解析：${importStatusLabel(effectiveLastResult.parse_status)}。`}
              {effectiveLastResult.ocr_status && ` OCR：${importStatusLabel(effectiveLastResult.ocr_status)}。`}
              {effectiveIndex.label && ` 索引：${effectiveIndex.label}。`}
              {typeof effectiveLastResult.chunk_count === "number" &&
                ` 分块数：${effectiveLastResult.chunk_count}。`}
              {effectiveLastResult.wiki_page && (
                <>
                  {" "}
                  Wiki 页面：<code>{effectiveLastResult.wiki_page}</code>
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
            <h3>导入清单与解析 / 索引状态</h3>
            <p className="muted-note">
              跟踪校验和去重、OCR/解析状态、索引状态以及可重试的失败记录。
            </p>
          </div>
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={onRefreshImports}
            disabled={loadingImports}
          >
            {loadingImports ? "加载中…" : "重新加载清单"}
          </button>
        </div>

        {importsError && (
          <div className="alert alert-warn" role="alert">
            <strong>无法加载导入清单：</strong>{importsError}
          </div>
        )}

        {statusReachable === false && (
          <div className="alert alert-warn" role="status" data-testid="import-status-unreachable">
            <strong>活动索引状态不可用：</strong>在后端状态恢复可达之前，下表中的索引状态无法与活动搜索索引进行核对。
          </div>
        )}

        {imports.length === 0 && !importsError ? (
          <p className="muted-note">暂无本地导入记录。</p>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>文件 / 来源</th>
                  <th>总体状态</th>
                  <th>解析 / OCR</th>
                  <th>索引</th>
                  <th>Wiki 页面 / 警告 / 错误</th>
                  <th>操作</th>
                </tr>
              </thead>
              <tbody>
                {imports.map((job) => {
                  const effectiveIndex = resolveEffectiveIndexInfo(
                    job,
                    activeSourceIds,
                    statusReachable,
                    hasActiveMeta,
                  );
                  const warnings = displayWarningsForJob(
                    job,
                    activeSourceIds,
                    statusReachable,
                    hasActiveMeta,
                  );
                  return (
                  <tr key={job.job_id}>
                    <td>
                      <div className="cell-primary">{job.filename}</div>
                      <div className="cell-sub">
                        {job.source_id && <code>{job.source_id}</code>}
                        {job.duplicate && <span className="chip chip-neutral">重复</span>}
                      </div>
                    </td>
                    <td>
                      <span
                        className={jobStatusClass(
                          job,
                          activeSourceIds,
                          statusReachable,
                          warnings,
                          hasActiveMeta,
                        )}
                      >
                        {importStatusLabel(job.status)}
                      </span>
                    </td>
                    <td>
                      <div>解析：{importStatusLabel(job.parse_status)}</div>
                      <div className="cell-sub">OCR：{importStatusLabel(job.ocr_status)}</div>
                    </td>
                    <td>
                      <span className={effectiveIndex.chipClass}>
                        {effectiveIndex.label}
                      </span>
                      {typeof job.chunk_count === "number" && (
                        <div className="cell-sub">{job.chunk_count} 个分块</div>
                      )}
                    </td>
                    <td>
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
                    </td>
                    <td>
                      {(job.can_retry || job.status === "failed") && (
                        <button
                          type="button"
                          className="btn btn-ghost btn-xs"
                          onClick={() => handleRetry(job.job_id)}
                          disabled={retryingJobId === job.job_id}
                        >
                          {retryingJobId === job.job_id ? "重试中…" : "重试"}
                        </button>
                      )}
                    </td>
                  </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
