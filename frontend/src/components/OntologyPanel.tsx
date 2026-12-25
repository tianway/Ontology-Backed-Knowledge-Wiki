import { useCallback, useEffect, useState } from "react";
import { errorMessage, type KnowledgeApi } from "../api";
import { canEditContent, canReviewRelease, canStaffValidate } from "../permissions";
import type {
  KbDetail,
  OntologyAffected,
  OntologyCandidate,
  OntologySchema,
  OntologyValidationResult,
  OntologyVersionRecord,
} from "../types";
import { OntologyStructureView } from "./OntologyStructureView";

interface OntologyPanelProps {
  apiClient: KnowledgeApi;
  kbId: string;
  detail: KbDetail;
  onChanged: () => Promise<void> | void;
}

const EMPTY_TEMPLATE: OntologySchema = {
  name: "新本体",
  types: [
    {
      id: "item",
      name: "条目",
      properties: [
        { id: "title", name: "标题", kind: "string", required: true },
      ],
    },
  ],
  relations: [],
};

function formatSchema(schema: OntologySchema | null): string {
  return schema ? JSON.stringify(schema, null, 2) : "";
}

export function OntologyPanel({ apiClient, kbId, detail, onChanged }: OntologyPanelProps) {
  const canEdit = canEditContent(detail.role);
  const canReview = canReviewRelease(detail.role);
  const canValidate = canStaffValidate(detail.role);
  const [schemaText, setSchemaText] = useState(() => formatSchema(detail.draft.ontology));
  const [dirty, setDirty] = useState(false);
  const [validation, setValidation] = useState<OntologyValidationResult | null>(null);
  const [affected, setAffected] = useState<OntologyAffected | null>(null);
  const [busy, setBusy] = useState<"validate" | "save" | "approve" | "generate" | string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [versions, setVersions] = useState<OntologyVersionRecord[]>([]);
  const [versionsError, setVersionsError] = useState<string | null>(null);
  const [candidates, setCandidates] = useState<OntologyCandidate[]>([]);

  const loadVersions = useCallback(async () => {
    try {
      const list = await apiClient.listOntologyVersions(kbId);
      setVersions(list);
      setVersionsError(null);
    } catch (err) {
      setVersionsError(errorMessage(err));
    }
  }, [apiClient, kbId]);

  const loadOntologyCandidates = useCallback(async () => {
    try {
      setCandidates(await apiClient.listOntologyCandidates(kbId));
    } catch (err) {
      setVersionsError(errorMessage(err));
    }
  }, [apiClient, kbId]);

  useEffect(() => {
    let cancelled = false;
    apiClient
      .listOntologyVersions(kbId)
      .then((list) => {
        if (!cancelled) {
          setVersions(list);
          setVersionsError(null);
        }
      })
      .catch((err) => {
        if (!cancelled) setVersionsError(errorMessage(err));
      });
    apiClient.listOntologyCandidates(kbId).then((list) => {
      if (!cancelled) setCandidates(list);
    }).catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [apiClient, kbId]);

  async function handleGenerateCandidate() {
    setError(null);
    setNotice(null);
    const sourceIds = detail.draft.documents.map((document) => document.id).filter(Boolean);
    if (sourceIds.length === 0) {
      setError("请先导入至少一份资料，再生成本体候选。");
      return;
    }
    setBusy("generate");
    try {
      const candidate = await apiClient.generateOntologyCandidate(kbId, detail.revision, sourceIds);
      setCandidates((current) => [candidate, ...current]);
      setNotice("本体候选已生成，审核并应用前不会改变当前草稿。");
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(null);
    }
  }

  async function handleApplyCandidate(candidate: OntologyCandidate) {
    setError(null);
    setNotice(null);
    setBusy(candidate.id);
    try {
      const result = await apiClient.applyOntologyCandidate(kbId, candidate.id, detail.revision);
      setSchemaText(JSON.stringify(result.ontology, null, 2));
      setDirty(false);
      setAffected(result.affected);
      setNotice("审核通过，本体候选已应用为草稿。请再审核并发布本体版本。");
      await onChanged();
      await loadOntologyCandidates();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(null);
    }
  }

  async function handleRejectCandidate(candidateId: string) {
    setBusy(candidateId);
    setError(null);
    try {
      await apiClient.rejectOntologyCandidate(kbId, candidateId);
      await loadOntologyCandidates();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(null);
    }
  }

  function parseSchema(): OntologySchema | null {
    let parsed: unknown;
    try {
      parsed = JSON.parse(schemaText);
    } catch (err) {
      setError(`本体 JSON 解析失败：${err instanceof Error ? err.message : "格式错误"}`);
      return null;
    }
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      setError("本体必须是一个 JSON 对象。");
      return null;
    }
    return parsed as OntologySchema;
  }

  async function handleValidate() {
    setError(null);
    setNotice(null);
    const schema = parseSchema();
    if (!schema) return;
    setBusy("validate");
    try {
      const result = await apiClient.validateOntology(kbId, schema);
      setValidation(result);
      if (result.valid) setNotice("本体校验通过。");
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(null);
    }
  }

  async function handleSave() {
    setError(null);
    setNotice(null);
    setAffected(null);
    const schema = parseSchema();
    if (!schema) return;
    setBusy("save");
    try {
      const result = await apiClient.saveOntology(kbId, detail.revision, schema);
      setAffected(result.affected);
      setDirty(false);
      setNotice(`本体草稿已保存（修订 ${result.revision}）。`);
      await onChanged();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(null);
    }
  }

  async function handleApprove() {
    setError(null);
    setNotice(null);
    setBusy("approve");
    try {
      const result = await apiClient.approveOntology(kbId, detail.revision);
      setNotice(`本体版本已审核：${result.ontology_version || "已生成版本"}`);
      await onChanged();
      await loadVersions();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(null);
    }
  }

  function applyTemplate() {
    setSchemaText(JSON.stringify(EMPTY_TEMPLATE, null, 2));
    setDirty(true);
    setValidation(null);
    setAffected(null);
    setError(null);
    setNotice("已填入通用空白模板，请按需修改。");
  }

  function loadVersion(version: OntologyVersionRecord) {
    if (!version.schema) return;
    setSchemaText(JSON.stringify(version.schema, null, 2));
    setDirty(true);
    setValidation(null);
    setAffected(null);
    setError(null);
    setNotice(`已载入历史版本 ${version.version} 到编辑器，保存后需要重新审核。`);
  }

  return (
    <section className="panel" aria-label="本体定义">
      <div className="panel-heading">
        <div>
          <h2>本体</h2>
          <p className="muted">为当前知识库定义实体类型、属性与关系约束。草稿校验后由审核者确认版本。</p>
        </div>
        <div className="status-chips">
          <span className={`badge ${detail.draft.ontology_version ? "badge-ok" : "badge-warn"}`}>
            {detail.draft.ontology_version
              ? `已审核版本：${detail.draft.ontology_version}`
              : "尚未审核本体版本"}
          </span>
          {dirty ? <span className="badge badge-warn">草稿已修改</span> : null}
        </div>
      </div>

      <OntologyStructureView schema={detail.draft.ontology} />

      <div className="editor-layout">
        <div className="editor-main">
          <label className="field">
            <span>本体 JSON</span>
            <textarea
              aria-label="本体 JSON"
              className="code-editor"
              value={schemaText}
              readOnly={!canEdit}
              onChange={(event) => {
                if (!canEdit) return;
                setSchemaText(event.target.value);
                setDirty(true);
                setValidation(null);
              }}
              placeholder='{"name":"本体名称","types":[],"relations":[]}'
              spellCheck={false}
            />
          </label>

          {!canEdit ? (
            <p className="hint-text">
              {canReview
                ? "当前角色可校验并审核本体版本、应用或拒绝本体候选；编辑本体草稿需所有者或编辑者权限。"
                : "当前角色仅可校验和查看本体内容，编辑草稿需所有者或编辑者权限。"}
            </p>
          ) : null}

          <div className="button-row">
            {canValidate ? (
              <button type="button" onClick={handleValidate} disabled={busy !== null}>
                {busy === "validate" ? "校验中…" : "校验本体"}
              </button>
            ) : null}
            {canEdit ? (
              <button type="button" className="primary" onClick={handleSave} disabled={busy !== null}>
                {busy === "save" ? "保存中…" : "保存草稿"}
              </button>
            ) : null}
            {canReview ? (
              <button type="button" onClick={handleApprove} disabled={busy !== null}>
                {busy === "approve" ? "审核中…" : "审核通过并生成版本"}
              </button>
            ) : null}
            {canEdit ? (
              <button type="button" onClick={handleGenerateCandidate} disabled={busy !== null || detail.draft.documents.length === 0}>
                {busy === "generate" ? "生成中…" : "从资料生成本体候选"}
              </button>
            ) : null}
            {canEdit ? (
              <button type="button" className="ghost" onClick={applyTemplate} disabled={busy !== null}>
                填入空白模板
              </button>
            ) : null}
          </div>

          {error ? <p className="error-text" role="alert">{error}</p> : null}
          {notice ? <p className="notice-text" role="status">{notice}</p> : null}

          {validation ? (
            <div className={`result-box ${validation.valid ? "result-ok" : "result-error"}`}>
              <strong>{validation.valid ? "校验通过" : "校验未通过"}</strong>
              {validation.issues.length > 0 ? (
                <ul>
                  {validation.issues.map((issue, index) => (
                    <li key={`${index}-${issue}`}>{issue}</li>
                  ))}
                </ul>
              ) : null}
            </div>
          ) : null}

          {affected ? (
            <div className="result-box">
              <strong>影响分析</strong>
              <p>实体：{affected.entities.length > 0 ? affected.entities.join("、") : "无"}</p>
              <p>关系：{affected.relations.length > 0 ? affected.relations.join("、") : "无"}</p>
              <p>页面：{affected.pages.length > 0 ? affected.pages.join("、") : "无"}</p>
            </div>
          ) : null}

          <div className="hint-box">
            <strong>编辑说明</strong>
            <p>属性种类：string、number、boolean、date、datetime、enum、text、array、object。</p>
            <p>关系基数：one-one、one-many、many-one、many-many；端点类型需在实体类型中定义。</p>
          </div>
        </div>

        <aside className="editor-side" aria-label="本体版本审查">
          <h3>待审本体候选</h3>
          {candidates.filter((candidate) => candidate.status === "pending").length === 0 ? (
            <p className="empty-hint">没有待审候选。</p>
          ) : (
            <ul className="card-list compact">
              {candidates.filter((candidate) => candidate.status === "pending").map((candidate) => (
                <li key={candidate.id} className="item-card">
                  <strong>{candidate.schema.name || "未命名候选"}</strong>
                  <p>{candidate.schema.types.length} 种类型，{candidate.schema.relations?.length ?? 0} 种关系</p>
                  <p className="muted">依据资料：{candidate.sourceIds.join("、")}</p>
                  <details className="candidate-schema-details">
                    <summary>查看完整 schema</summary>
                    <pre className="candidate-schema">{JSON.stringify(candidate.schema, null, 2)}</pre>
                  </details>
                  {canReview ? (
                    <div className="button-row">
                      <button type="button" className="primary small" disabled={busy !== null} onClick={() => void handleApplyCandidate(candidate)}>审核并应用</button>
                      <button type="button" className="ghost small" disabled={busy !== null} onClick={() => void handleRejectCandidate(candidate.id)}>拒绝</button>
                    </div>
                  ) : null}
                </li>
              ))}
            </ul>
          )}
          <h3>版本审查</h3>
          {versionsError ? <p className="error-text">{versionsError}</p> : null}
          {versions.length === 0 ? (
            <p className="empty-hint">尚无已审核的本体版本。</p>
          ) : (
            <ul className="card-list compact">
              {versions.map((version) => (
                <li key={version.version} className="item-card">
                  <div className="item-card-head">
                    <strong className="mono">{version.version}</strong>
                  </div>
                  <dl className="meta-grid">
                    {version.revision !== undefined ? (
                      <div><dt>修订</dt><dd>{version.revision}</dd></div>
                    ) : null}
                    {version.actor ? <div><dt>审核人</dt><dd>{version.actor}</dd></div> : null}
                    {version.created ? <div><dt>时间</dt><dd>{version.created}</dd></div> : null}
                    {version.schema ? (
                      <div>
                        <dt>类型数</dt>
                        <dd>{version.schema.types?.length ?? 0}</dd>
                      </div>
                    ) : null}
                  </dl>
                  {version.schema && canEdit ? (
                    <button type="button" className="ghost small" onClick={() => loadVersion(version)}>
                      载入此版本
                    </button>
                  ) : null}
                </li>
              ))}
            </ul>
          )}
        </aside>
      </div>
    </section>
  );
}
