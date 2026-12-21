import { FormEvent, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { ApiClientError, type WikiApiClient } from "../api";
import type { WikiEditResponse, WikiPageClaim, WikiPageDetail, WikiPageSummary } from "../types";
import { EvidenceCard } from "./EvidenceCard";
import { pageTypeLabel, safeExternalUrl, validityLabel } from "../display";

export { pageTypeLabel, safeExternalUrl, validityLabel };

interface WikiPanelProps {
  apiClient: WikiApiClient;
  onIndexChanged?: () => void;
}

type WikiEditAction = "save" | "sync" | "publish";

interface WikiEditErrorInfo {
  message: string;
  warnings: string[];
  saved: boolean;
  committed: boolean;
  contentSha: string | null;
}

const PAGE_SIZE = 20;
const LIST_FETCH_LIMIT = 100;

const PAGE_TYPE_OPTIONS: ReadonlyArray<{ value: string; label: string }> = [
  { value: "", label: "全部类型" },
  { value: "source", label: "法规原文" },
  { value: "concept", label: "概念页" },
  { value: "procedure", label: "程序页" },
  { value: "scenario", label: "情景页" },
];

const DOCUMENT_TYPE_LABELS: Record<string, string> = {
  law: "法律",
  administrative_regulation: "行政法规",
  judicial_interpretation: "司法解释",
  departmental_rule: "部门规章",
  local_regulation: "地方性法规",
  local_rule: "地方政府规章",
  normative_document: "规范性文件",
  government_document: "政府文件",
  other: "其他",
};

const JURISDICTION_LABELS: Record<string, string> = {
  national: "国家（中国）",
  shaanxi: "陕西省",
};

const PROCESS_STATUS_LABELS: Record<string, string> = {
  ok: "正常",
  partial: "部分完成",
  failed: "失败",
  not_needed: "无需处理",
  applied: "已应用",
};

const ORIGIN_LABELS: Record<string, string> = {
  url: "官方网址获取",
  upload: "本地上传",
  local: "本地文件",
};

function documentTypeLabel(value?: string | null): string | null {
  if (!value) return null;
  const key = value.trim().toLowerCase();
  return DOCUMENT_TYPE_LABELS[key] ?? value;
}

function jurisdictionLabel(value?: string | null): string | null {
  if (!value) return null;
  const key = value.trim().toLowerCase();
  return JURISDICTION_LABELS[key] ?? value;
}

function processStatusLabel(value?: string | null): string | null {
  if (!value) return null;
  const key = value.trim().toLowerCase();
  return PROCESS_STATUS_LABELS[key] ?? value;
}

function originLabel(value?: string | null): string | null {
  if (!value) return null;
  const key = value.trim().toLowerCase();
  return ORIGIN_LABELS[key] ?? value;
}

function asScalarString(value: unknown): string | null {
  if (typeof value === "string") {
    const trimmed = value.trim();
    return trimmed.length > 0 ? trimmed : null;
  }
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  return null;
}

interface MetadataEntry {
  key: string;
  label: string;
  value: string;
  isUrl?: boolean;
}

const KNOWN_METADATA_FIELDS: ReadonlyArray<{ key: string; label: string; map?: ((v: string) => string | null) | null }> = [
  { key: "regulation_title", label: "法规名称" },
  { key: "document_type", label: "文档类型", map: documentTypeLabel },
  { key: "issuing_authority", label: "发布机关" },
  { key: "jurisdiction", label: "管辖范围", map: jurisdictionLabel },
  { key: "publication_date", label: "发布日期" },
  { key: "effective_from", label: "效力起始日期" },
  { key: "effective_to", label: "效力终止日期" },
  { key: "official_url", label: "官方来源", map: null },
  { key: "source_id", label: "来源编号" },
  { key: "origin", label: "来源方式", map: originLabel },
  { key: "local_file", label: "本地原文快照" },
  { key: "parse_status", label: "解析状态", map: processStatusLabel },
  { key: "ocr_status", label: "OCR 状态", map: processStatusLabel },
  { key: "provision_count", label: "条款数" },
  { key: "chunk_count", label: "分块数" },
  { key: "fetched_at", label: "获取时间" },
  { key: "imported_at", label: "导入时间" },
  { key: "ontology_version", label: "本体版本" },
];

const EXCLUDED_GENERIC_FIELDS = new Set([
  "id",
  "type",
  "title",
  "provisions",
  "claims",
  "concepts",
  "procedures",
  "wikilinks",
  "validity",
  "validity_status",
  "effective_from",
  "effective_to",
  "generated",
  "generated_by",
  "sha256",
]);

export function buildWikiMetadata(frontmatter: Record<string, unknown>): MetadataEntry[] {
  const entries: MetadataEntry[] = [];
  const validity = frontmatter.validity;
  const validityObj =
    validity && typeof validity === "object" && !Array.isArray(validity)
      ? (validity as Record<string, unknown>)
      : {};

  const rawValidityStatus =
    asScalarString(frontmatter.validity_status) ?? asScalarString(validityObj.status);
  if (rawValidityStatus) {
    entries.push({
      key: "validity_status",
      label: "效力状态",
      value: validityLabel(rawValidityStatus),
    });
  }

  for (const field of KNOWN_METADATA_FIELDS) {
    let raw = asScalarString(frontmatter[field.key]);
    if (!raw && field.key === "effective_from") raw = asScalarString(validityObj.effective_from);
    if (!raw && field.key === "effective_to") raw = asScalarString(validityObj.effective_to);
    if (!raw) continue;
    const mapped = field.map ? field.map(raw) ?? raw : raw;
    entries.push({
      key: field.key,
      label: field.label,
      value: mapped,
      isUrl: field.key === "official_url",
    });
  }

  for (const [key, value] of Object.entries(frontmatter)) {
    if (EXCLUDED_GENERIC_FIELDS.has(key)) continue;
    if (entries.some((entry) => entry.key === key)) continue;
    if (Array.isArray(value)) {
      const items = value.map(asScalarString).filter((v): v is string => Boolean(v));
      if (items.length === 0) continue;
      entries.push({ key, label: key, value: items.join("、") });
      continue;
    }
    const scalar = asScalarString(value);
    if (scalar) {
      entries.push({ key, label: key, value: scalar });
    }
  }
  return entries;
}

function describeWikiError(
  err: unknown,
  messages: { notFound: string; offline: string; fallback: string },
): string {
  if (err instanceof ApiClientError) {
    if (err.status === 404) return messages.notFound;
    if (err.status === 0 || err.code === "BACKEND_UNREACHABLE") {
      return `${messages.offline}（${err.message}）`;
    }
    return err.message;
  }
  if (err instanceof Error && err.message.trim()) return err.message;
  return messages.fallback;
}

function firstLine(text: string): string {
  const line = text.split("\n")[0]?.trim() ?? "";
  return line.length > 80 ? `${line.slice(0, 80)}…` : line;
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function errorActionLabel(action: WikiEditAction): string {
  if (action === "save") return "保存 Wiki 页面";
  if (action === "sync") return "保存并提交 Wiki 编辑分支";
  return "发布已合并的主分支修订";
}

function formatValidationIssues(details: Record<string, unknown> | null): string {
  if (!details) return "";
  const issues = Array.isArray(details.issues) ? details.issues : [];
  const parts: string[] = [];
  for (const issue of issues) {
    if (typeof issue === "string") {
      if (issue.trim()) parts.push(issue.trim());
      continue;
    }
    const obj = asRecord(issue);
    if (!obj) continue;
    const where = [asScalarString(obj.file), asScalarString(obj.line)].filter(Boolean).join(":");
    const field = asScalarString(obj.field);
    const message = asScalarString(obj.message ?? obj.msg);
    if (!message) continue;
    const prefix = [where, field ? `[${field}]` : ""].filter(Boolean).join(" ");
    parts.push(prefix ? `${prefix}: ${message}` : message);
  }
  return parts.join("；");
}

function extractOldIndexInfo(
  details: Record<string, unknown> | null,
): { revision: string | null; version: string | null; preserved: boolean } | null {
  if (!details) return null;
  const active = asRecord(details.active_index);
  const sync = asRecord(details.sync);
  const revision =
    asScalarString(active?.wiki_revision) ??
    asScalarString(sync?.active_revision) ??
    asScalarString(details.wiki_revision);
  const version =
    asScalarString(active?.index_version) ??
    asScalarString(sync?.index_version) ??
    asScalarString(details.index_version);
  const preservedFlag =
    typeof sync?.previous_index_preserved === "boolean"
      ? sync.previous_index_preserved
      : typeof details.previous_index_preserved === "boolean"
        ? details.previous_index_preserved
        : undefined;
  if (!revision && !version && preservedFlag === undefined) return null;
  return { revision, version, preserved: preservedFlag !== false };
}

function describeWikiEditError(err: unknown, action: WikiEditAction): WikiEditErrorInfo {
  const actionText = errorActionLabel(action);
  const empty: WikiEditErrorInfo = {
    message: "",
    warnings: [],
    saved: false,
    committed: false,
    contentSha: null,
  };
  if (!(err instanceof ApiClientError)) {
    const fallback =
      err instanceof Error && err.message.trim() ? err.message.trim() : "发生未知错误，请稍后重试。";
    return { ...empty, message: `${actionText}失败：${fallback}` };
  }

  const details = err.details ?? null;
  const warnings = Array.isArray(details?.warnings)
    ? details.warnings
        .map((item) => asScalarString(item))
        .filter((item): item is string => Boolean(item))
    : [];
  const commitInfo = asRecord(details?.commit);
  const saved = details?.saved === true;
  const committed = commitInfo?.committed === true;
  const contentSha = asScalarString(details?.content_sha256);
  const base = { warnings, saved, committed, contentSha };

  if (err.status === 0 || err.code === "BACKEND_UNREACHABLE") {
    return {
      ...empty,
      message: `无法连接后端服务，${actionText}失败。请确认本地后端服务已启动后重试。`,
    };
  }

  if (err.status === 404) {
    if (err.code === "NO_ACTIVE_INDEX") {
      return {
        ...empty,
        message: `当前没有可用的活动索引，无法${actionText}。请先完成资料导入与索引同步。`,
      };
    }
    if (err.code === "NOT_FOUND") {
      return {
        ...empty,
        message: `未在活动索引中找到该 Wiki 页面，无法${actionText}。`,
      };
    }
    return {
      ...empty,
      message:
        action === "publish" || action === "sync"
          ? `后端未提供 Wiki 页面同步接口（404），无法${actionText}。请确认后端已实现 POST /api/wiki/page/sync。`
          : `后端未提供 Wiki 页面编辑接口（404），无法${actionText}。请确认后端已实现 PUT /api/wiki/page。`,
    };
  }

  if (err.code === "WIKI_EDIT_MERGE_REQUIRED") {
    return {
      ...empty,
      message: `当前分支尚未合并到主分支，不能发布：${err.message}。请先将当前分支合并到主分支（配置了远端时通过 Pull Request），再从主分支发布。`,
    };
  }

  if (err.status === 409 || err.code === "WIKI_EDIT_CONFLICT") {
    return {
      ...empty,
      message:
        "页面内容已被其他修改更新（冲突，409）：本次修改未写入，请重新加载页面后再编辑。",
    };
  }

  if (err.status === 422) {
    const issueText = formatValidationIssues(details);
    const suffix = issueText ? `（校验问题：${issueText}）` : "";
    if (err.code === "WIKI_VALIDATION_FAILED") {
      return {
        ...empty,
        message: `Markdown 校验失败：${err.message}${suffix}`,
      };
    }
    if (err.field === "frontmatter") {
      return {
        ...empty,
        message: `frontmatter 为只读字段，不能通过页面编辑修改：${err.message}${suffix}`,
      };
    }
    if (err.field === "body") {
      return {
        ...empty,
        message: `Markdown 正文校验失败：${err.message}${suffix}`,
      };
    }
    return {
      ...empty,
      message: `提交内容校验失败（422）：${err.message}${suffix}`,
    };
  }

  if (saved) {
    const oldIndex = extractOldIndexInfo(details);
    const skippedReason = asScalarString(commitInfo?.skipped_reason);
    const savedText = committed
      ? "页面已保存并提交到 Git"
      : skippedReason === "already_merged"
        ? "已合并的主分支修订已就绪"
        : "页面已保存到工作区";
    let message = `${savedText}，但同步到活动索引失败：${err.message}。`;
    if (oldIndex && (oldIndex.revision || oldIndex.version)) {
      message += `旧的活动索引已保留（Wiki 修订：${oldIndex.revision ?? "未知"}，索引版本：${oldIndex.version ?? "未知"}），页面查询仍返回同步前的内容。`;
    } else if (oldIndex?.preserved) {
      message += "旧的活动索引已保留，页面查询仍返回同步前的内容。";
    }
    return { ...base, message };
  }

  if (err.status === 500) {
    if (err.code === "SYNC_FAILED" || err.code === "PROJECTION_FAILED" || action !== "save") {
      return { ...base, message: `同步到活动索引失败：${err.message}` };
    }
    return { ...base, message: `保存失败：${err.message}` };
  }

  return { ...base, message: `${actionText}失败（HTTP ${err.status}）：${err.message}` };
}

function syncStatusLabel(status?: string | null): string {
  const key = (status ?? "").trim().toLowerCase();
  switch (key) {
    case "succeeded":
      return "成功";
    case "failed":
      return "失败";
    case "running":
      return "同步中";
    case "idle":
      return "空闲";
    case "uninitialized":
      return "未初始化";
    default:
      return status?.trim() ? status.trim() : "未知";
  }
}

function buildWikiEditStatusLines(result: WikiEditResponse): string[] {
  const lines: string[] = [];
  if (result.published) {
    lines.push("已将主分支修订发布到活动索引。");
  } else if (result.commit?.committed) {
    const branch = result.branch ?? result.commit.branch ?? null;
    lines.push(
      result.pull_request_required
        ? branch
          ? `修改已提交到编辑分支 ${branch}，尚未发布。请通过 Pull Request 合并到主分支后再发布。`
          : "修改已提交到编辑分支，尚未发布。请通过 Pull Request 合并到主分支后再发布。"
        : branch
          ? `修改已提交到 Git（分支：${branch}），尚未发布到活动索引。`
          : "修改已提交到 Git，但尚未发布到活动索引。",
    );
  } else if (result.changed) {
    lines.push("已保存到工作区，尚未提交或发布到活动索引。");
  } else {
    lines.push("页面内容没有变化，未产生新的保存、提交或同步。");
  }

  const commit = result.commit;
  if (commit) {
    if (commit.committed) {
      lines.push(
        `Git 提交：${commit.revision ?? "未知"}${commit.branch ? `（分支：${commit.branch}）` : ""}${commit.message ? `（${commit.message}）` : ""}`,
      );
    } else if (commit.skipped_reason === "preexisting_dirty_paths") {
      lines.push(
        `未提交：工作区存在其他未提交修改，自动提交/同步已跳过${
          commit.conflicts && commit.conflicts.length > 0
            ? `（冲突路径：${commit.conflicts.join("、")}）`
            : ""
        }。`,
      );
    } else if (commit.skipped_reason === "auto_commit_disabled") {
      lines.push("未提交：后端已关闭自动提交（auto_commit）。");
    } else if (commit.skipped_reason === "already_merged") {
      lines.push("未产生新的 Git 提交：当前主分支修订已合并，直接发布该修订。");
    } else if (commit.skipped_reason === "no_changes") {
      lines.push("未提交：该页面没有新的 Git 变更。");
    } else if (commit.skipped_reason) {
      lines.push(`未提交（原因：${commit.skipped_reason}）。`);
    } else {
      lines.push("未产生 Git 提交。");
    }
    if (commit.conflicts && commit.conflicts.length > 0 && commit.committed) {
      lines.push(`冲突路径：${commit.conflicts.join("、")}`);
    }
  } else if (result.changed && !result.published) {
    lines.push("提交状态：仅保存到工作区文件，尚未创建 Git 提交。");
  }

  if (result.working_tree_revision) {
    lines.push(`工作区修订：${result.working_tree_revision}`);
  }
  if (result.sync) {
    lines.push(
      `同步状态：${syncStatusLabel(result.sync.status)}${
        result.sync.error_summary ? `（${result.sync.error_summary}）` : ""
      }`,
    );
    if (result.sync.status === "failed" && result.sync.previous_index_preserved) {
      lines.push("旧的活动索引已保留。");
    }
  }
  if (result.wiki_revision) {
    lines.push(`活动索引 Wiki 修订：${result.wiki_revision}`);
  }
  const activeVersion = result.index_version ?? result.active_index_version;
  if (activeVersion) {
    lines.push(`活动索引版本：${activeVersion}`);
  }
  return lines;
}

function WikiEditOutcomeNotice({
  result,
  testId,
}: {
  result: WikiEditResponse;
  testId: string;
}) {
  const lines = buildWikiEditStatusLines(result);
  return (
    <div
      className={`alert ${result.published ? "alert-ok" : "alert-warn"}`}
      role="status"
      data-testid={testId}
    >
      <ul className="wiki-edit-status-list">
        {lines.map((line, idx) => (
          <li key={idx}>{line}</li>
        ))}
      </ul>
    </div>
  );
}

function WikiEditWarnings({ warnings, testId }: { warnings: string[]; testId: string }) {
  if (warnings.length === 0) return null;
  return (
    <div className="alert alert-warn" role="note" data-testid={testId}>
      <strong>后端提示：</strong>
      <ul className="wiki-edit-status-list">
        {warnings.map((warning, idx) => (
          <li key={idx}>{warning}</li>
        ))}
      </ul>
    </div>
  );
}

function WikiEditView({
  detail,
  body,
  commitMessage,
  busy,
  canPublish,
  error,
  warnings,
  result,
  onBodyChange,
  onCommitMessageChange,
  onSave,
  onSaveAndSync,
  onPublish,
  onCancel,
}: {
  detail: WikiPageDetail;
  body: string;
  commitMessage: string;
  busy: WikiEditAction | null;
  canPublish: boolean;
  error: string | null;
  warnings: string[];
  result: WikiEditResponse | null;
  onBodyChange: (value: string) => void;
  onCommitMessageChange: (value: string) => void;
  onSave: () => void;
  onSaveAndSync: () => void;
  onPublish: () => void;
  onCancel: () => void;
}) {
  const disabled = busy !== null;
  return (
    <section className="card wiki-detail wiki-edit-card" data-testid="wiki-edit-view">
      <div className="card-header-row">
        <div>
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={onCancel}
            disabled={disabled}
            data-testid="wiki-edit-cancel"
          >
            取消编辑
          </button>
        </div>
        <span className="chip chip-primary">编辑中</span>
      </div>

      <div className="wiki-detail-head">
        <h2 className="wiki-detail-title">{detail.title}</h2>
        <p className="wiki-path-line">
          页面标识：<code>{detail.page_id}</code>
          {detail.path && (
            <>
              {" · "}页面路径：<code>{detail.path}</code>
            </>
          )}
        </p>
      </div>

      <form
        className="wiki-edit-form"
        data-testid="wiki-edit-form"
        onSubmit={(event) => {
          event.preventDefault();
          if (!disabled) onSave();
        }}
      >
        <div className="field">
          <label className="field-label" htmlFor="wiki-edit-body-input">
            Wiki 正文（Markdown）
          </label>
          <textarea
            id="wiki-edit-body-input"
            className="wiki-edit-textarea"
            value={body}
            onChange={(event) => onBodyChange(event.target.value)}
            rows={18}
            disabled={disabled}
            spellCheck={false}
            data-testid="wiki-edit-body"
          />
          <span className="field-hint">
            仅可修改编译器生成区块之外的 Markdown 正文；frontmatter、claims 与
            okw:generated 区块由系统保留，不能通过本页修改。
          </span>
        </div>

        <div className="field">
          <label className="field-label" htmlFor="wiki-edit-commit-input">
            提交说明
          </label>
          <input
            id="wiki-edit-commit-input"
            type="text"
            name="wikiCommitMessage"
            value={commitMessage}
            onChange={(event) => onCommitMessageChange(event.target.value)}
            placeholder="填写 Git 提交说明，例如：补充人工复核备注"
            disabled={disabled}
            data-testid="wiki-edit-commit-message"
          />
          <span className="field-hint">用于 Git 提交信息；留空时由后端生成默认说明。</span>
        </div>

        <p className="field-hint" data-testid="wiki-branch-pr-hint">
          未配置 Git 远端时，修改会直接提交到主分支并在开启自动同步时发布；配置了远端时，编辑会先提交到独立编辑分支（位于主分支时会自动创建并切换到 wiki-edit 分支），需通过 Pull Request 合并到主分支后才能发布。
        </p>

        {canPublish && (
          <p className="field-hint" data-testid="wiki-save-pending-hint">
            发布只会同步已合并到主分支的版本；如继续修改正文，请先再次点击“仅保存”。
          </p>
        )}

        <div className="form-actions wiki-edit-actions">
          <button
            type="submit"
            className="btn btn-ghost"
            disabled={disabled}
            data-testid="wiki-save"
          >
            {busy === "save" ? "正在保存…" : "仅保存"}
          </button>
          <button
            type="button"
            className="btn btn-primary"
            onClick={onSaveAndSync}
            disabled={disabled}
            data-testid="wiki-save-and-sync"
          >
            {busy === "sync" ? "正在提交…" : "保存并同步"}
          </button>
          {canPublish && (
            <button
              type="button"
              className="btn btn-primary"
              onClick={onPublish}
              disabled={disabled}
              data-testid="wiki-publish"
            >
              {busy === "publish" ? "正在同步到活动索引…" : "发布此修改 / 同步到活动索引"}
            </button>
          )}
        </div>
      </form>

      {error && (
        <div className="alert alert-error" role="alert" data-testid="wiki-edit-error">
          <strong>操作失败：</strong>
          {error}
        </div>
      )}
      {result && <WikiEditOutcomeNotice result={result} testId="wiki-edit-status" />}
      <WikiEditWarnings warnings={warnings} testId="wiki-edit-warnings" />
    </section>
  );
}

function WikiClaimBlock({ claim, index }: { claim: WikiPageClaim; index: number }) {
  return (
    <details className="wiki-claim" data-testid="wiki-claim">
      <summary className="wiki-claim-summary">
        <span className="claim-id">{claim.claim_id || `claim-${index + 1}`}</span>
        {claim.provision_number && <span className="chip chip-primary">{claim.provision_number}</span>}
        {claim.status && <span className="chip chip-neutral">{claim.status}</span>}
        {claim.validity?.status && (
          <span className="chip chip-neutral">效力：{validityLabel(claim.validity.status)}</span>
        )}
        <span className="wiki-claim-preview">{firstLine(claim.text)}</span>
      </summary>
      <div className="wiki-claim-body">
        <p className="claim-text">{claim.text}</p>
        {claim.evidence.length > 0 ? (
          <div className="claim-evidence-list">
            {claim.evidence.map((ev, evIdx) => (
              <EvidenceCard key={ev.evidence_id || ev.chunk_id || evIdx} evidence={ev} index={evIdx} />
            ))}
          </div>
        ) : (
          <p className="muted-note">该条款暂无附带的原文证据。</p>
        )}
      </div>
    </details>
  );
}

function WikiPageDetailView({
  detail,
  loading,
  error,
  onBack,
  onRetry,
  onOpenLink,
  onEdit,
  notice,
}: {
  detail: WikiPageDetail | null;
  loading: boolean;
  error: string | null;
  onBack: () => void;
  onRetry: () => void;
  onOpenLink: (target: string) => void;
  onEdit: () => void;
  notice?: ReactNode;
}) {
  const metadata = useMemo(
    () => (detail ? buildWikiMetadata(detail.frontmatter) : []),
    [detail],
  );
  const officialUrl = detail ? safeExternalUrl(asScalarString(detail.frontmatter.official_url)) : null;

  return (
    <section className="card wiki-detail" data-testid="wiki-detail">
      <div className="card-header-row">
        <div>
          <button type="button" className="btn btn-ghost btn-sm" onClick={onBack} data-testid="wiki-back">
            ← 返回列表
          </button>
        </div>
        {detail && !loading && !error && (
          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={onEdit}
            data-testid="wiki-edit-toggle"
          >
            编辑此页
          </button>
        )}
      </div>

      {notice}

      {loading && (
        <p className="muted-note" role="status">
          正在加载页面内容…
        </p>
      )}

      {error && !loading && (
        <div className="alert alert-error" role="alert" data-testid="wiki-detail-error">
          <div className="alert-row">
            <div>
              <strong>无法加载页面详情：</strong> {error}
            </div>
            <button type="button" className="btn btn-ghost btn-sm" onClick={onRetry}>
              重试
            </button>
          </div>
        </div>
      )}

      {detail && !loading && !error && (
        <>
          <div className="wiki-detail-head">
            <h2 className="wiki-detail-title">{detail.title}</h2>
            <div className="answer-title-row">
              <span className="chip chip-primary">{pageTypeLabel(detail.page_type)}</span>
              {detail.frontmatter.validity_status != null && (
                <span className="chip chip-neutral">
                  效力状态：{validityLabel(asScalarString(detail.frontmatter.validity_status))}
                </span>
              )}
              {detail.index_version && (
                <span className="chip chip-neutral">索引版本：{detail.index_version}</span>
              )}
              {detail.wiki_revision && (
                <span className="chip chip-neutral">Wiki 修订：{detail.wiki_revision}</span>
              )}
            </div>
            <p className="wiki-path-line">
              页面标识：<code>{detail.page_id}</code>
              {detail.path && (
                <>
                  {" · "}页面路径：<code>{detail.path}</code>
                </>
              )}
            </p>
          </div>

          {officialUrl && (
            <p className="wiki-official-link">
              <a
                href={officialUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="evidence-link"
              >
                访问官方来源 ↗
              </a>
            </p>
          )}

          <section className="wiki-section" aria-label="页面正文">
            <h3>正文</h3>
            <div className="wiki-body-scroll" data-testid="wiki-body">
              {detail.body.trim() ? (
                <div className="wiki-body-text">{detail.body}</div>
              ) : (
                <p className="muted-note">该页面没有正文内容。</p>
              )}
            </div>
          </section>

          <section className="wiki-section" aria-label="条款与声明">
            <h3>条款 / 声明（{detail.claims.length}）</h3>
            {detail.claims.length === 0 ? (
              <p className="muted-note">该页面没有结构化条款或声明。</p>
            ) : (
              <div className="wiki-claim-list" data-testid="wiki-claim-list">
                {detail.claims.map((claim, idx) => (
                  <WikiClaimBlock key={claim.claim_id || idx} claim={claim} index={idx} />
                ))}
              </div>
            )}
          </section>

          <section className="wiki-section" aria-label="页面元数据">
            <h3>元数据</h3>
            {metadata.length === 0 ? (
              <p className="muted-note">该页面没有可展示的元数据字段。</p>
            ) : (
              <dl className="wiki-meta-grid" data-testid="wiki-metadata">
                {metadata.map((entry) => (
                  <div key={entry.key} className="wiki-meta-item">
                    <dt>{entry.label}</dt>
                    <dd>
                      {entry.isUrl && safeExternalUrl(entry.value) ? (
                        <a
                          href={safeExternalUrl(entry.value) ?? undefined}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="evidence-link"
                        >
                          {entry.value}
                        </a>
                      ) : entry.key === "source_id" || entry.key === "page_id" ? (
                        <code>{entry.value}</code>
                      ) : (
                        entry.value
                      )}
                    </dd>
                  </div>
                ))}
              </dl>
            )}
          </section>

          {detail.wikilinks.length > 0 && (
            <section className="wiki-section" aria-label="关联页面" data-testid="wiki-wikilinks">
              <h3>关联页面（{detail.wikilinks.length}）</h3>
              <div className="wiki-link-list">
                {detail.wikilinks.map((link) => (
                  <button
                    key={link}
                    type="button"
                    className="btn btn-ghost btn-xs wiki-link-btn"
                    onClick={() => onOpenLink(link)}
                  >
                    {link}
                  </button>
                ))}
              </div>
            </section>
          )}
        </>
      )}
    </section>
  );
}

export function WikiPanel({ apiClient, onIndexChanged }: WikiPanelProps) {
  const [queryInput, setQueryInput] = useState("");
  const [appliedQuery, setAppliedQuery] = useState("");
  const [pageType, setPageType] = useState("");
  const [currentPage, setCurrentPage] = useState(1);

  const [items, setItems] = useState<WikiPageSummary[]>([]);
  const [total, setTotal] = useState(0);
  const [indexVersion, setIndexVersion] = useState<string | null>(null);
  const [wikiRevision, setWikiRevision] = useState<string | null>(null);
  const [loadingList, setLoadingList] = useState(true);
  const [listError, setListError] = useState<string | null>(null);

  const [activePageId, setActivePageId] = useState<string | null>(null);
  const [detail, setDetail] = useState<WikiPageDetail | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [detailError, setDetailError] = useState<string | null>(null);

  const [editing, setEditing] = useState(false);
  const [editBody, setEditBody] = useState("");
  const [commitMessage, setCommitMessage] = useState("");
  const [editBusy, setEditBusy] = useState<WikiEditAction | null>(null);
  const [editError, setEditError] = useState<string | null>(null);
  const [editWarnings, setEditWarnings] = useState<string[]>([]);
  const [editResult, setEditResult] = useState<WikiEditResponse | null>(null);
  const [savedUnpublished, setSavedUnpublished] = useState(false);
  const [publishedNotice, setPublishedNotice] = useState<WikiEditResponse | null>(null);

  const listRequestSeq = useRef(0);
  const detailRequestSeq = useRef(0);
  const editRequestSeq = useRef(0);
  const editBusyRef = useRef(false);
  const knownContentShaRef = useRef<string | null>(null);

  const loadPages = useCallback(
    async (opts: { query: string; pageType: string; limit: number }) => {
      const seq = ++listRequestSeq.current;
      setLoadingList(true);
      setListError(null);
      try {
        const response = await apiClient.listWikiPages({
          query: opts.query,
          pageType: opts.pageType,
          limit: opts.limit,
        });
        if (seq !== listRequestSeq.current) return;
        setItems(response.items);
        setTotal(response.total);
        setIndexVersion(response.index_version ?? null);
        setWikiRevision(response.wiki_revision ?? null);
      } catch (err) {
        if (seq !== listRequestSeq.current) return;
        setItems([]);
        setTotal(0);
        setListError(
          describeWikiError(err, {
            notFound: "知识 Wiki 页面接口不可用（404）。请确认后端已启用 Wiki 页面接口。",
            offline: "无法连接后端服务，知识 Wiki 暂不可用。请确认本地后端服务已启动后重试",
            fallback: "加载知识 Wiki 页面失败，请稍后重试。",
          }),
        );
      } finally {
        if (seq === listRequestSeq.current) setLoadingList(false);
      }
    },
    [apiClient],
  );

  useEffect(() => {
    void loadPages({ query: "", pageType: "", limit: LIST_FETCH_LIMIT });
  }, [loadPages]);

  function runSearch(query: string, type: string) {
    const trimmed = query.trim();
    setAppliedQuery(trimmed);
    setCurrentPage(1);
    void loadPages({ query: trimmed, pageType: type, limit: LIST_FETCH_LIMIT });
  }

  function handleSearchSubmit(event: FormEvent) {
    event.preventDefault();
    runSearch(queryInput, pageType);
  }

  function handleClearSearch() {
    setQueryInput("");
    setPageType("");
    runSearch("", "");
  }

  function handleTypeChange(nextType: string) {
    setPageType(nextType);
    runSearch(queryInput, nextType);
  }

  function handleLoadAll() {
    const nextLimit = Math.min(500, Math.max(total, items.length, LIST_FETCH_LIMIT));
    void loadPages({ query: appliedQuery, pageType, limit: nextLimit });
  }

  function resetEditState() {
    editRequestSeq.current += 1;
    editBusyRef.current = false;
    knownContentShaRef.current = null;
    setEditing(false);
    setEditBody("");
    setCommitMessage("");
    setEditBusy(null);
    setEditError(null);
    setEditWarnings([]);
    setEditResult(null);
    setSavedUnpublished(false);
    setPublishedNotice(null);
  }

  async function refreshAfterPublish(pageId: string) {
    const seq = ++detailRequestSeq.current;
    setDetailError(null);
    try {
      const page = await apiClient.getWikiPage(pageId);
      if (seq !== detailRequestSeq.current) return;
      setDetail(page);
    } catch (err) {
      if (seq !== detailRequestSeq.current) return;
      setDetailError(
        describeWikiError(err, {
          notFound: "发布成功，但未能在活动索引中重新加载该页面（可能索引尚未就绪）。",
          offline: "发布成功，但刷新页面详情时无法连接后端服务。请确认本地后端服务已启动后重试",
          fallback: "发布成功，但刷新页面详情失败，请稍后重试。",
        }),
      );
    }
    void loadPages({ query: appliedQuery, pageType, limit: LIST_FETCH_LIMIT });
    onIndexChanged?.();
  }

  async function openPage(pageId: string) {
    const id = pageId.trim();
    if (!id) return;
    resetEditState();
    const seq = ++detailRequestSeq.current;
    setActivePageId(id);
    setDetail(null);
    setDetailError(null);
    setLoadingDetail(true);
    try {
      const page = await apiClient.getWikiPage(id);
      if (seq !== detailRequestSeq.current) return;
      setDetail(page);
    } catch (err) {
      if (seq !== detailRequestSeq.current) return;
      setDetail(null);
      setDetailError(
        describeWikiError(err, {
          notFound: "未找到该知识 Wiki 页面（可能已被移除，或索引尚未同步）。",
          offline: "无法连接后端服务，页面详情暂不可用。请确认本地后端服务已启动后重试",
          fallback: "加载页面详情失败，请稍后重试。",
        }),
      );
    } finally {
      if (seq === detailRequestSeq.current) setLoadingDetail(false);
    }
  }

  function handleBackToList() {
    detailRequestSeq.current += 1;
    resetEditState();
    setActivePageId(null);
    setDetail(null);
    setDetailError(null);
    setLoadingDetail(false);
  }

  function handleRetryDetail() {
    if (activePageId) void openPage(activePageId);
  }

  function handleStartEdit() {
    if (!detail) return;
    setEditError(null);
    setEditWarnings([]);
    setPublishedNotice(null);
    if (!savedUnpublished) {
      setEditBody(detail.body);
      setEditResult(null);
      knownContentShaRef.current = null;
    }
    setEditing(true);
  }

  function handleCancelEdit() {
    if (editBusyRef.current) return;
    setEditing(false);
    setEditError(null);
    setEditWarnings([]);
    if (!savedUnpublished) {
      setEditResult(null);
    }
  }

  async function handleSaveWiki(syncRequested: boolean) {
    if (!detail || editBusyRef.current) return;
    const pageId = detail.page_id;
    const action: WikiEditAction = syncRequested ? "sync" : "save";
    const seq = ++editRequestSeq.current;
    editBusyRef.current = true;
    setEditBusy(action);
    setEditError(null);
    setEditWarnings([]);
    setEditResult(null);
    setPublishedNotice(null);
    try {
      const result = await apiClient.saveWikiPage({
        pageId,
        body: editBody,
        commitMessage: commitMessage.trim() || undefined,
        sync: syncRequested,
        expectedSha256: knownContentShaRef.current,
      });
      if (seq !== editRequestSeq.current) return;
      if (result.content_sha256) knownContentShaRef.current = result.content_sha256;
      setEditResult(result);
      setEditWarnings(result.warnings);
      const committed = Boolean(result.commit?.committed);
      if (result.published) {
        setSavedUnpublished(false);
        setEditing(false);
        setPublishedNotice(result);
        void refreshAfterPublish(pageId);
      } else if (syncRequested) {
        setSavedUnpublished((prev) => (result.changed ? !committed : prev));
      } else {
        setSavedUnpublished((prev) => (result.changed ? true : prev));
      }
    } catch (err) {
      if (seq !== editRequestSeq.current) return;
      const info = describeWikiEditError(err, action);
      setEditError(info.message);
      setEditWarnings(info.warnings);
      if (info.saved) {
        if (info.contentSha) knownContentShaRef.current = info.contentSha;
        setSavedUnpublished(info.committed ? false : true);
      }
    } finally {
      if (seq === editRequestSeq.current) {
        editBusyRef.current = false;
        setEditBusy(null);
      }
    }
  }

  async function handlePublishWiki() {
    if (!detail || editBusyRef.current) return;
    const pageId = detail.page_id;
    const seq = ++editRequestSeq.current;
    editBusyRef.current = true;
    setEditBusy("publish");
    setEditError(null);
    setEditWarnings([]);
    setEditResult(null);
    setPublishedNotice(null);
    try {
      const result = await apiClient.syncWikiPage({
        pageId,
        commitMessage: commitMessage.trim() || undefined,
      });
      if (seq !== editRequestSeq.current) return;
      if (result.content_sha256) knownContentShaRef.current = result.content_sha256;
      setEditResult(result);
      setEditWarnings(result.warnings);
      const committed = Boolean(result.commit?.committed);
      if (result.published) {
        setSavedUnpublished(false);
        setEditing(false);
        setPublishedNotice(result);
        void refreshAfterPublish(pageId);
      } else if (!result.changed) {
        setSavedUnpublished(false);
      } else {
        setSavedUnpublished(!committed);
      }
    } catch (err) {
      if (seq !== editRequestSeq.current) return;
      const info = describeWikiEditError(err, "publish");
      setEditError(info.message);
      setEditWarnings(info.warnings);
      if (info.saved) {
        if (info.contentSha) knownContentShaRef.current = info.contentSha;
        setSavedUnpublished(info.committed ? false : true);
      }
    } finally {
      if (seq === editRequestSeq.current) {
        editBusyRef.current = false;
        setEditBusy(null);
      }
    }
  }

  function renderDetailNotice(): ReactNode {
    return (
      <>
        {savedUnpublished && (
          <div className="alert alert-warn" role="status" data-testid="wiki-save-pending">
            <strong>当前页面有已保存到工作区、尚未发布到活动索引的修改。</strong>
            {editResult && (
              <ul className="wiki-edit-status-list">
                {buildWikiEditStatusLines(editResult).map((line, idx) => (
                  <li key={idx}>{line}</li>
                ))}
              </ul>
            )}
            <div className="form-actions wiki-edit-actions">
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={handleStartEdit}
                disabled={editBusy !== null}
                data-testid="wiki-edit-continue"
              >
                继续编辑
              </button>
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={() => void handlePublishWiki()}
                disabled={editBusy !== null}
                data-testid="wiki-publish"
              >
                {editBusy === "publish" ? "正在同步到活动索引…" : "发布此修改 / 同步到活动索引"}
              </button>
            </div>
          </div>
        )}
        {editError && (
          <div className="alert alert-error" role="alert" data-testid="wiki-edit-error">
            <strong>操作失败：</strong>
            {editError}
          </div>
        )}
        {publishedNotice && (
          <WikiEditOutcomeNotice result={publishedNotice} testId="wiki-edit-status" />
        )}
        <WikiEditWarnings warnings={editWarnings} testId="wiki-edit-warnings" />
      </>
    );
  }

  const totalPages = Math.max(1, Math.ceil(items.length / PAGE_SIZE));
  const safeCurrentPage = Math.min(Math.max(1, currentPage), totalPages);
  const visibleItems = useMemo(
    () => items.slice((safeCurrentPage - 1) * PAGE_SIZE, safeCurrentPage * PAGE_SIZE),
    [items, safeCurrentPage],
  );
  const hasFilter = Boolean(appliedQuery || pageType);
  const truncated = total > items.length;

  return (
    <div className="panel-stack wiki-panel" data-testid="wiki-panel">
      {activePageId ? (
        editing && detail ? (
          <WikiEditView
            detail={detail}
            body={editBody}
            commitMessage={commitMessage}
            busy={editBusy}
            canPublish={savedUnpublished}
            error={editError}
            warnings={editWarnings}
            result={editResult}
            onBodyChange={setEditBody}
            onCommitMessageChange={setCommitMessage}
            onSave={() => void handleSaveWiki(false)}
            onSaveAndSync={() => void handleSaveWiki(true)}
            onPublish={() => void handlePublishWiki()}
            onCancel={handleCancelEdit}
          />
        ) : (
          <WikiPageDetailView
            detail={detail}
            loading={loadingDetail}
            error={detailError}
            onBack={handleBackToList}
            onRetry={handleRetryDetail}
            onOpenLink={(target) => void openPage(target)}
            onEdit={handleStartEdit}
            notice={renderDetailNotice()}
          />
        )
      ) : (
        <section className="card">
          <div className="section-heading">
            <h2>知识 Wiki 页面</h2>
            <p className="muted-note">
              按标题或正文搜索、按类型筛选；点击条目阅读正文、条款与来源。
            </p>
          </div>

          <form className="wiki-search-form" onSubmit={handleSearchSubmit}>
            <label className="field inline-grow">
              <span className="field-label">搜索关键词</span>
              <input
                type="text"
                name="wikiQuery"
                value={queryInput}
                onChange={(e) => setQueryInput(e.target.value)}
                placeholder="按标题或正文关键词搜索…"
                disabled={loadingList}
                data-testid="wiki-search-input"
              />
            </label>
            <label className="field">
              <span className="field-label">页面类型</span>
              <select
                name="wikiPageType"
                value={pageType}
                onChange={(e) => handleTypeChange(e.target.value)}
                disabled={loadingList}
                data-testid="wiki-type-filter"
              >
                {PAGE_TYPE_OPTIONS.map((option) => (
                  <option key={option.value} value={option.value}>
                    {option.label}
                  </option>
                ))}
              </select>
            </label>
            <div className="form-actions">
              <button type="submit" className="btn btn-primary" disabled={loadingList}>
                {loadingList ? "搜索中…" : "搜索"}
              </button>
              <button
                type="button"
                className="btn btn-ghost"
                onClick={handleClearSearch}
                disabled={loadingList && !hasFilter && !queryInput}
              >
                清除
              </button>
            </div>
          </form>

          <div className="wiki-list-meta" data-testid="wiki-list-meta">
            <span>
              共 <strong>{total}</strong> 页
              {hasFilter && "（已应用搜索 / 筛选条件）"}
            </span>
            {indexVersion && (
              <span>
                索引版本：<code>{indexVersion}</code>
              </span>
            )}
            {wikiRevision && (
              <span>
                Wiki 修订：<code>{wikiRevision}</code>
              </span>
            )}
          </div>

          {loadingList && (
            <p className="muted-note" role="status">
              正在加载知识 Wiki 页面…
            </p>
          )}

          {!loadingList && listError && (
            <div className="alert alert-error" role="alert" data-testid="wiki-list-error">
              <div className="alert-row">
                <div>
                  <strong>加载知识 Wiki 页面失败：</strong> {listError}
                </div>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() => runSearch(queryInput, pageType)}
                >
                  重试
                </button>
              </div>
            </div>
          )}

          {!loadingList && !listError && items.length === 0 && (
            <p className="muted-note wiki-empty" data-testid="wiki-empty">
              {hasFilter
                ? "没有找到匹配的页面，请调整关键词或页面类型筛选后重试。"
                : "暂无知识 Wiki 页面。请确认已导入资料并完成索引同步。"}
            </p>
          )}

          {!loadingList && !listError && items.length > 0 && (
            <>
              {truncated && (
                <div className="alert alert-warn" role="note" data-testid="wiki-truncated">
                  <div className="alert-row">
                    <div>
                      当前已加载 <strong>{items.length}</strong> / 共 <strong>{total}</strong> 页。
                      可继续使用搜索或筛选缩小范围，或加载全部页面。
                    </div>
                    <button type="button" className="btn btn-ghost btn-sm" onClick={handleLoadAll}>
                      加载全部（{total} 页）
                    </button>
                  </div>
                </div>
              )}

              <div className="wiki-page-list-scroll" data-testid="wiki-page-list">
                <ul className="wiki-page-list">
                  {visibleItems.map((item) => (
                    <li key={item.page_id}>
                      <button
                        type="button"
                        className="wiki-page-item"
                        onClick={() => void openPage(item.page_id)}
                        data-testid="wiki-page-item"
                      >
                        <span className="wiki-page-item-head">
                          <strong className="wiki-page-item-title">{item.title}</strong>
                          <span className="chip chip-primary">{pageTypeLabel(item.page_type)}</span>
                        </span>
                        {item.summary && <span className="wiki-page-item-summary">{item.summary}</span>}
                        <span className="wiki-page-item-foot">
                          <code>{item.path || item.page_id}</code>
                          {item.source_id && (
                            <span className="cell-sub">来源编号：{item.source_id}</span>
                          )}
                        </span>
                      </button>
                    </li>
                  ))}
                </ul>
              </div>

              {totalPages > 1 && (
                <div className="wiki-pagination" data-testid="wiki-pagination">
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={() => setCurrentPage(Math.max(1, safeCurrentPage - 1))}
                    disabled={safeCurrentPage <= 1}
                  >
                    上一页
                  </button>
                  <span>
                    第 {safeCurrentPage} / {totalPages} 页
                  </span>
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={() => setCurrentPage(Math.min(totalPages, safeCurrentPage + 1))}
                    disabled={safeCurrentPage >= totalPages}
                  >
                    下一页
                  </button>
                </div>
              )}
            </>
          )}
        </section>
      )}
    </div>
  );
}
