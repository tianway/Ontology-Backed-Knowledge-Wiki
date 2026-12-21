import { FormEvent, useCallback, useEffect, useRef, useState } from "react";
import { ApiClientError, type WikiApiClient } from "../api";
import type {
  OntologyActiveResponse,
  OntologyCandidate,
  OntologyEntityTypeDefinition,
  ImportedSource,
  OntologyPropertyDefinition,
  OntologyRelationDefinition,
  OntologyValidationIssue,
} from "../types";
import { OntologyRelationMap } from "./OntologyRelationMap";
import { CORE_ENTITY_LABELS } from "./ontologyLabels";

interface OntologyPanelProps {
  apiClient: WikiApiClient;
  onActiveOntologyChanged?: () => void;
}

function OntologyReadableView({
  entityTypes,
  relations,
  coreEntityTypes = [],
  coreRelations = [],
}: {
  entityTypes: OntologyEntityTypeDefinition[];
  relations: OntologyRelationDefinition[];
  coreEntityTypes?: string[];
  coreRelations?: OntologyActiveResponse["core_relations"];
}) {
  return (
    <div className="ontology-readable-view" data-testid="ontology-readable-view">
      {coreEntityTypes.length > 0 && (
        <section className="ontology-readable-section">
          <h3>复用的核心实体类型</h3>
          <ul className="ontology-readable-core-types">
            {coreEntityTypes.map((typeName) => (
              <li key={typeName}>
                <strong>{CORE_ENTITY_LABELS[typeName] || typeName}</strong>
                <span> · {typeName}</span>
              </li>
            ))}
          </ul>
        </section>
      )}
      <section className="ontology-readable-section">
        <h3>实体类型与属性</h3>
        {entityTypes.length === 0 ? (
          <p className="muted-note">该版本未声明额外实体类型。</p>
        ) : (
          <div className="ontology-readable-entities">
            {entityTypes.map((entity) => (
              <article className="ontology-readable-entity" key={entity.name}>
                <div className="ontology-readable-entity-head">
                  <h4>{entity.label || entity.name}</h4>
                  <code>{entity.name}</code>
                </div>
                {entity.description && <p>{entity.description}</p>}
                {entity.properties.length > 0 ? (
                  <ul className="ontology-readable-properties">
                    {entity.properties.map((property) => (
                      <li key={property.name}>
                        <strong>{property.label || property.name}</strong>
                        <span> · {property.data_type}</span>
                        {property.required && <span> · 必填</span>}
                        {property.description && <span> · {property.description}</span>}
                        {property.enum_values.length > 0 && (
                          <span> · 可选值：{property.enum_values.join("、")}</span>
                        )}
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="muted-note">暂无属性</p>
                )}
              </article>
            ))}
          </div>
        )}
      </section>
      <section className="ontology-readable-section">
        <h3>关系</h3>
        <OntologyRelationMap
          coreRelations={coreRelations}
          relations={relations}
          entityTypes={entityTypes}
        />
      </section>
    </div>
  );
}

const DATA_TYPE_OPTIONS: ReadonlyArray<{ value: string; label: string }> = [
  { value: "string", label: "string（字符串）" },
  { value: "text", label: "text（长文本）" },
  { value: "integer", label: "integer（整数）" },
  { value: "number", label: "number（数值）" },
  { value: "boolean", label: "boolean（布尔）" },
  { value: "date", label: "date（日期）" },
  { value: "datetime", label: "datetime（日期时间）" },
  { value: "enum", label: "enum（枚举）" },
  { value: "reference", label: "reference（引用）" },
];

function describeError(err: unknown, fallback: string): string {
  if (err instanceof ApiClientError) return err.message;
  if (err instanceof Error && err.message.trim()) return err.message;
  return fallback;
}

function issuesFromDetails(details: Record<string, unknown> | null | undefined): OntologyValidationIssue[] | null {
  if (!details || !Array.isArray(details.issues)) return null;
  return details.issues.map((entry) => {
    if (typeof entry === "string") return { message: entry };
    if (entry && typeof entry === "object" && !Array.isArray(entry)) {
      const obj = entry as Record<string, unknown>;
      return {
        code: typeof obj.code === "string" ? obj.code : null,
        message: typeof obj.message === "string" ? obj.message : "结构校验问题",
        path: typeof obj.path === "string" ? obj.path : null,
      };
    }
    return { message: "结构校验问题" };
  });
}

function collectTypeOptions(candidate: OntologyCandidate): string[] {
  const names = [
    ...candidate.entity_types.map((entity) => entity.name.trim()).filter(Boolean),
    ...candidate.core_entity_types,
  ];
  return Array.from(new Set(names));
}

function relationTypeOptions(candidate: OntologyCandidate, current: string): string[] {
  const options = collectTypeOptions(candidate);
  if (current && !options.includes(current)) options.push(current);
  return options;
}

function candidateStatusLabel(candidate: OntologyCandidate): string {
  if (candidate.status === "approved") {
    return candidate.is_active ? "已批准并生效" : "已批准（非当前生效）";
  }
  return "待审核（未生效）";
}

interface OntologyVersionGroup {
  key: string;
  name: string;
  versions: OntologyCandidate[];
}

function supersededOntologyId(candidate: OntologyCandidate): string | null {
  const value = candidate.generated_by?.supersedes_ontology_id;
  return typeof value === "string" && value.trim() ? value.trim() : null;
}

function groupOntologyVersions(candidates: OntologyCandidate[]): OntologyVersionGroup[] {
  const candidatesById = new Map(candidates.map((candidate) => [candidate.ontology_id, candidate]));
  const groups = new Map<string, OntologyVersionGroup>();

  for (const candidate of candidates) {
    let current = candidate;
    const lineage = new Set<string>();
    let groupKey = candidate.ontology_id;

    while (!lineage.has(current.ontology_id)) {
      lineage.add(current.ontology_id);
      const parentId = supersededOntologyId(current);
      if (!parentId) {
        groupKey = current.ontology_id;
        break;
      }
      const parent = candidatesById.get(parentId);
      if (!parent) {
        groupKey = parentId;
        break;
      }
      current = parent;
    }

    const group = groups.get(groupKey);
    if (group) {
      group.versions.push(candidate);
    } else {
      groups.set(groupKey, { key: groupKey, name: candidate.name, versions: [candidate] });
    }
  }

  return Array.from(groups.values());
}

export function OntologyPanel({ apiClient, onActiveOntologyChanged }: OntologyPanelProps) {
  const [activeInfo, setActiveInfo] = useState<OntologyActiveResponse | null>(null);
  const [candidates, setCandidates] = useState<OntologyCandidate[]>([]);
  const [importedSources, setImportedSources] = useState<ImportedSource[]>([]);
  const [selectedSourceIds, setSelectedSourceIds] = useState<string[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [scenarioInput, setScenarioInput] = useState("");
  const [nameInput, setNameInput] = useState("");
  const [generating, setGenerating] = useState(false);
  const [generateError, setGenerateError] = useState<string | null>(null);

  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [draft, setDraft] = useState<OntologyCandidate | null>(null);
  const [dirty, setDirty] = useState(false);
  const [saving, setSaving] = useState(false);
  const [approving, setApproving] = useState(false);
  const [creatingRevision, setCreatingRevision] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const selectedIdRef = useRef<string | null>(null);

  const loadAll = useCallback(
    async (selectId?: string | null) => {
      setLoading(true);
      setLoadError(null);
      try {
        const [activeRes, listRes, sources] = await Promise.all([
          apiClient.getActiveOntology(),
          apiClient.listOntologyCandidates(),
          apiClient.listImportedSources(),
        ]);
        setActiveInfo(activeRes);
        setCandidates(listRes.items);
        setImportedSources(sources);
        const wanted = selectId ?? selectedIdRef.current;
        if (wanted) {
          const found = listRes.items.find((item) => item.ontology_id === wanted);
          if (found) {
            selectedIdRef.current = found.ontology_id;
            setSelectedId(found.ontology_id);
            setDraft(found);
            setSelectedSourceIds(found.source_ids ?? []);
            setDirty(false);
          } else if (selectId) {
            selectedIdRef.current = null;
            setSelectedId(null);
            setDraft(null);
            setSelectedSourceIds([]);
          }
        } else if (sources.length > 0) {
          setSelectedSourceIds(sources.map((source) => source.source_id));
        }
      } catch (err) {
        setLoadError(describeError(err, "加载场景本体状态失败。"));
      } finally {
        setLoading(false);
      }
    },
    [apiClient],
  );

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  function selectCandidate(candidate: OntologyCandidate) {
    selectedIdRef.current = candidate.ontology_id;
    setSelectedId(candidate.ontology_id);
    setDraft(candidate);
    setSelectedSourceIds(candidate.source_ids ?? []);
    setDirty(false);
    setActionError(null);
    setNotice(null);
  }

  async function handleGenerate(event: FormEvent) {
    event.preventDefault();
    if (generating) return;
    const scenario = scenarioInput.trim();
    if (!scenario) {
      setGenerateError("请输入业务场景描述后再生成候选本体。");
      return;
    }
    if (selectedSourceIds.length === 0) {
      setGenerateError("请选择至少一份已导入资料作为本体生成依据。");
      return;
    }
    setGenerating(true);
    setGenerateError(null);
    setActionError(null);
    setNotice(null);
    try {
      const candidate = await apiClient.generateOntology(scenario, selectedSourceIds, nameInput);
      setCandidates((prev) => [
        candidate,
        ...prev.filter((item) => item.ontology_id !== candidate.ontology_id),
      ]);
      selectCandidate(candidate);
      try {
        const activeRes = await apiClient.getActiveOntology();
        setActiveInfo(activeRes);
      } catch {
        // 活动本体未改变；刷新失败时保留已有状态。
      }
      setNotice(
        candidate.validation.valid
          ? "已生成候选本体，尚未生效；请审核结构并批准。"
          : "已生成候选本体，但结构校验未通过；请修正并保存后再批准。",
      );
    } catch (err) {
      setGenerateError(describeError(err, "生成候选本体失败。"));
    } finally {
      setGenerating(false);
    }
  }

  function updateDraft(patch: Partial<OntologyCandidate>) {
    setDraft((prev) => (prev ? { ...prev, ...patch } : prev));
    setDirty(true);
    setActionError(null);
    setNotice(null);
  }

  function updateEntityType(index: number, patch: Partial<OntologyEntityTypeDefinition>) {
    if (!draft) return;
    updateDraft({
      entity_types: draft.entity_types.map((entity, idx) =>
        idx === index ? { ...entity, ...patch } : entity,
      ),
    });
  }

  function updateProperty(
    entityIndex: number,
    propIndex: number,
    patch: Partial<OntologyPropertyDefinition>,
  ) {
    if (!draft) return;
    updateDraft({
      entity_types: draft.entity_types.map((entity, idx) =>
        idx === entityIndex
          ? {
              ...entity,
              properties: entity.properties.map((prop, pIdx) =>
                pIdx === propIndex ? { ...prop, ...patch } : prop,
              ),
            }
          : entity,
      ),
    });
  }

  function addProperty(entityIndex: number) {
    if (!draft) return;
    updateDraft({
      entity_types: draft.entity_types.map((entity, idx) =>
        idx === entityIndex
          ? {
              ...entity,
              properties: [
                ...entity.properties,
                {
                  name: `property_${entity.properties.length + 1}`,
                  label: "新属性",
                  data_type: "string",
                  description: "",
                  required: false,
                  enum_values: [],
                },
              ],
            }
          : entity,
      ),
    });
  }

  function removeProperty(entityIndex: number, propIndex: number) {
    if (!draft) return;
    updateDraft({
      entity_types: draft.entity_types.map((entity, idx) =>
        idx === entityIndex
          ? { ...entity, properties: entity.properties.filter((_, pIdx) => pIdx !== propIndex) }
          : entity,
      ),
    });
  }

  function addEntityType() {
    if (!draft) return;
    updateDraft({
      entity_types: [
        ...draft.entity_types,
        {
          name: `NewEntity${draft.entity_types.length + 1}`,
          label: "新实体类型",
          description: "",
          properties: [],
        },
      ],
    });
  }

  function removeEntityType(index: number) {
    if (!draft) return;
    updateDraft({ entity_types: draft.entity_types.filter((_, idx) => idx !== index) });
  }

  function updateRelation(index: number, patch: Partial<OntologyRelationDefinition>) {
    if (!draft) return;
    updateDraft({
      relations: draft.relations.map((relation, idx) =>
        idx === index ? { ...relation, ...patch } : relation,
      ),
    });
  }

  function addRelation() {
    if (!draft) return;
    const options = collectTypeOptions(draft);
    const subject = draft.entity_types[0]?.name.trim() || draft.core_entity_types[0] || "Scenario";
    const object =
      draft.entity_types[1]?.name.trim() ||
      options.find((typeName) => typeName !== subject) ||
      subject;
    updateDraft({
      relations: [
        ...draft.relations,
        {
          name: `RELATION_${draft.relations.length + 1}`,
          label: "新关系",
          subject_type: subject,
          object_type: object,
          description: "",
        },
      ],
    });
  }

  function removeRelation(index: number) {
    if (!draft) return;
    updateDraft({ relations: draft.relations.filter((_, idx) => idx !== index) });
  }

  function toggleCoreType(typeName: string) {
    if (!draft) return;
    const current = draft.core_entity_types;
    updateDraft({
      core_entity_types: current.includes(typeName)
        ? current.filter((item) => item !== typeName)
        : [...current, typeName],
    });
  }

  async function handleSaveDraft() {
    if (!draft || saving || approving) return;
    setSaving(true);
    setActionError(null);
    setNotice(null);
    try {
      const updated = await apiClient.updateOntologyCandidate(draft.ontology_id, {
        name: draft.name,
        scenario: draft.scenario,
        description: draft.description,
        core_entity_types: draft.core_entity_types,
        entity_types: draft.entity_types,
        relations: draft.relations,
        source_ids: selectedSourceIds,
      });
      setDraft(updated);
      setCandidates((prev) =>
        prev.map((item) => (item.ontology_id === updated.ontology_id ? updated : item)),
      );
      setDirty(false);
      setNotice(
        updated.validation.valid
          ? "草稿已保存，结构校验通过；尚未生效，需人工批准。"
          : "草稿已保存，但结构校验未通过；修正前不能批准生效。",
      );
    } catch (err) {
      setActionError(`保存候选本体失败：${describeError(err, "请稍后重试。")}`);
    } finally {
      setSaving(false);
    }
  }

  async function handleApprove() {
    if (!draft || approving || saving) return;
    if (dirty) {
      setActionError("请先保存草稿，再批准生效。");
      return;
    }
    if (!draft.validation.valid) {
      setActionError("候选本体结构校验未通过，不能批准生效。");
      return;
    }
    setApproving(true);
    setActionError(null);
    setNotice(null);
    try {
      const approved = await apiClient.approveOntologyCandidate(draft.ontology_id, true);
      setDraft(approved);
      setDirty(false);
      setNotice("本体已编译并重建索引，现已生效。");
      onActiveOntologyChanged?.();
      try {
        const [activeRes, listRes] = await Promise.all([
          apiClient.getActiveOntology(),
          apiClient.listOntologyCandidates(),
        ]);
        setActiveInfo(activeRes);
        if (listRes.items.length > 0) {
          setCandidates(listRes.items);
          const refreshed = listRes.items.find(
            (item) => item.ontology_id === approved.ontology_id,
          );
          if (refreshed) setDraft(refreshed);
        } else {
          setCandidates((prev) =>
            prev.map((item) =>
              item.ontology_id === approved.ontology_id
                ? approved
                : { ...item, is_active: false },
            ),
          );
        }
      } catch {
        setCandidates((prev) =>
          prev.map((item) =>
            item.ontology_id === approved.ontology_id
              ? approved
              : { ...item, is_active: false },
          ),
        );
      }
    } catch (err) {
      if (err instanceof ApiClientError) {
        const issues = issuesFromDetails(err.details);
        if (issues) {
          setDraft((prev) =>
            prev ? { ...prev, validation: { valid: false, issues } } : prev,
          );
        }
      }
      setActionError(`应用本体失败：${describeError(err, "请稍后重试。")}`);
    } finally {
      setApproving(false);
    }
  }

  async function handleCreateRevision(ontologyId?: string) {
    if (creatingRevision) return;
    setCreatingRevision(true);
    setActionError(null);
    setNotice(null);
    try {
      const candidate = await apiClient.createOntologyUpdateDraft(ontologyId);
      setCandidates((previous) => [
        candidate,
        ...previous.filter((item) => item.ontology_id !== candidate.ontology_id),
      ]);
      selectCandidate(candidate);
      setNotice("已从所选已批准版本创建更新草稿；修改并保存后需重新人工批准。");
    } catch (error) {
      setActionError(`创建更新草稿失败：${describeError(error, "请稍后重试。")}`);
    } finally {
      setCreatingRevision(false);
    }
  }

  const canEdit = Boolean(draft && draft.status === "pending");
  const busy = saving || approving;
  const ontologyVersionGroups = groupOntologyVersions(candidates);
  const inputsDisabled = !canEdit || busy;
  const coreTypeChoices = draft
    ? Array.from(
        new Set([
          ...(activeInfo?.core_entity_types ?? []),
          ...draft.core_entity_types,
        ]),
      )
    : [];

  return (
    <div className="panel-stack ontology-panel" data-testid="ontology-panel">
      <section className="card ontology-active-card" data-testid="ontology-active-state">
        <div className="section-heading">
          <h2>当前生效本体</h2>
          <p className="muted-note">
            候选本体在人工审核批准前不会生效，也不会影响当前活动本体。
          </p>
        </div>
        {loading && (
          <p className="muted-note" role="status">
            正在加载本体状态…
          </p>
        )}
        {!loading && loadError && (
          <div className="alert alert-error" role="alert" data-testid="ontology-load-error">
            <div className="alert-row">
              <div>
                <strong>加载场景本体失败：</strong> {loadError}
              </div>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => void loadAll()}
              >
                重试
              </button>
            </div>
          </div>
        )}
        {!loading && !loadError && activeInfo && (
          <div className="ontology-active-summary">
            {activeInfo.active && activeInfo.ontology ? (
              <>
                <div className="answer-title-row">
                  <span className="chip chip-ok" data-testid="ontology-active-chip">
                    已生效
                  </span>
                  <strong>{activeInfo.ontology.name}</strong>
                  <span className="chip chip-neutral" data-testid="ontology-active-version">
                    v{activeInfo.ontology.version}
                  </span>
                  <code>{activeInfo.ontology.ontology_id}</code>
                </div>
                <p className="muted-note" data-testid="ontology-active-detail">
                  场景：{activeInfo.ontology.scenario} · 实体类型{" "}
                  {activeInfo.ontology.entity_types.length} 个 · 关系{" "}
                  {activeInfo.ontology.relations.length} 个
                  {activeInfo.ontology.approved_at
                    ? ` · 批准时间 ${activeInfo.ontology.approved_at}`
                    : ""}
                  {activeInfo.ontology.approved_by
                    ? ` · 批准人 ${activeInfo.ontology.approved_by}`
                    : ""}
                </p>
                <OntologyReadableView
                  entityTypes={activeInfo.ontology.entity_types}
                  relations={activeInfo.ontology.relations}
                  coreEntityTypes={activeInfo.ontology.core_entity_types}
                  coreRelations={activeInfo.core_relations}
                />
                <div className="form-actions">
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={() => void handleCreateRevision(activeInfo.ontology?.ontology_id)}
                    disabled={creatingRevision}
                    data-testid="ontology-create-revision"
                  >
                    {creatingRevision ? "正在创建更新草稿…" : "修改并创建待审版本"}
                  </button>
                </div>
              </>
            ) : (
              <>
                <div className="answer-title-row">
                  <span className="chip chip-neutral" data-testid="ontology-core-chip">
                    核心本体 v{activeInfo.core_ontology_version || "?"}
                  </span>
                </div>
                <p className="muted-note" data-testid="ontology-no-active">
                  尚无已批准的场景本体生效；当前仅使用核心本体（
                  {activeInfo.core_entity_types.join("、")}）。
                </p>
                <OntologyReadableView
                  entityTypes={[]}
                  relations={[]}
                  coreEntityTypes={activeInfo.core_entity_types}
                  coreRelations={activeInfo.core_relations}
                />
              </>
            )}
          </div>
        )}
      </section>

      <section className="card">
        <div className="section-heading">
          <h2>基于导入资料生成场景本体</h2>
          <p className="muted-note">
            导入资料作为主要依据，业务场景描述用于辅助理解。生成结果可审核和编辑，批准后才会生效。
          </p>
        </div>
        <form className="ontology-generate-form" onSubmit={handleGenerate}>
          <fieldset className="source-selection" disabled={generating}>
            <legend>选择生成依据资料</legend>
            {importedSources.length === 0 ? (
              <p className="muted-note">尚无已导入资料，请先在“导入资料”中添加文件。</p>
            ) : importedSources.map((source) => (
              <label className="checkbox-field" key={source.source_id}>
                <input
                  type="checkbox"
                  checked={selectedSourceIds.includes(source.source_id)}
                  onChange={(event) => setSelectedSourceIds((current) => event.target.checked
                    ? [...current, source.source_id]
                    : current.filter((sourceId) => sourceId !== source.source_id))}
                />
                <span>{source.title}</span>
                <code>{source.source_id}</code>
              </label>
            ))}
          </fieldset>
          <label className="field">
            <span className="field-label">业务场景简要描述（辅助）</span>
            <textarea
              id="ontology-scenario-input"
              value={scenarioInput}
              onChange={(event) => setScenarioInput(event.target.value)}
              rows={3}
              placeholder="例如：公安政务服务窗口办理居住证申请，涉及申请人、申请记录与材料……"
              disabled={generating}
              data-testid="ontology-scenario-input"
            />
          </label>
          <label className="field">
            <span className="field-label">候选本体名称（可选）</span>
            <input
              type="text"
              value={nameInput}
              onChange={(event) => setNameInput(event.target.value)}
              placeholder="例如：居住证办理场景本体"
              disabled={generating}
              data-testid="ontology-name-input"
            />
          </label>
          <div className="form-actions">
            <button
              type="submit"
              className="btn btn-primary"
              disabled={generating}
              data-testid="ontology-generate"
            >
              {generating ? "正在生成候选本体…" : "生成候选本体"}
            </button>
          </div>
        </form>
        {generateError && (
          <div className="alert alert-error" role="alert" data-testid="ontology-generate-error">
            {generateError}
          </div>
        )}
      </section>

      <div className="ontology-workspace">
        <section className="card ontology-candidate-list-card">
          <h2>所有本体版本（{candidates.length}）</h2>
          {candidates.length === 0 ? (
            <p className="muted-note" data-testid="ontology-empty">
              尚无候选本体，请先输入场景生成。
            </p>
          ) : (
            <ul className="ontology-candidate-list">
              {ontologyVersionGroups.map((group) => (
                <li
                  key={group.key}
                  className="ontology-candidate-group"
                  data-testid="ontology-version-group"
                >
                  <div className="ontology-candidate-group-head">
                    <strong>{group.name || "未命名候选本体"}</strong>
                    {group.versions.length > 1 && (
                      <span className="chip chip-neutral">{group.versions.length} 个版本</span>
                    )}
                  </div>
                  <ul className="ontology-version-list">
                    {group.versions.map((item) => (
                      <li key={item.ontology_id}>
                        <button
                          type="button"
                          className={`ontology-candidate-item ${
                            selectedId === item.ontology_id ? "ontology-candidate-item-active" : ""
                          }`}
                          onClick={() => selectCandidate(item)}
                          data-testid="ontology-candidate-item"
                        >
                          <span className="ontology-candidate-head">
                            <strong>v{item.version}</strong>
                            <span
                              className={`chip ${
                                item.status === "approved" ? "chip-primary" : "chip-neutral"
                              }`}
                            >
                              {candidateStatusLabel(item)}
                            </span>
                          </span>
                          <span className="cell-sub">
                            <code>{item.ontology_id}</code> · 实体类型 {item.entity_types.length} · 关系{" "}
                            {item.relations.length}
                          </span>
                          {!item.validation.valid && (
                            <span className="ontology-invalid-hint">
                              结构校验未通过（{item.validation.issues.length} 个问题）
                            </span>
                          )}
                        </button>
                      </li>
                    ))}
                  </ul>
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="card ontology-editor-card" data-testid="ontology-editor">
          {!draft ? (
            <p className="muted-note">
              选择左侧候选本体查看、编辑或审核；生成新候选后会自动打开编辑器。
            </p>
          ) : (
            <>
              <div className="card-header-row">
                <div>
                  <h2>{draft.name || "未命名候选本体"}</h2>
                  <p className="muted-note">
                    <code>{draft.ontology_id}</code> · 场景：{draft.scenario || "（未填写）"}
                  </p>
                </div>
                <div className="answer-title-row">
                  <span
                    className={`chip ${
                      draft.status === "approved" ? "chip-primary" : "chip-neutral"
                    }`}
                    data-testid="ontology-candidate-status"
                  >
                    {candidateStatusLabel(draft)}
                  </span>
                  {draft.is_active && (
                    <span className="chip chip-ok" data-testid="ontology-is-active-chip">
                      当前生效
                    </span>
                  )}
                  {!draft.validation.valid && (
                    <span className="chip chip-danger" data-testid="ontology-invalid-chip">
                      校验未通过
                    </span>
                  )}
                </div>
              </div>

              {!canEdit && (
                <div className="alert alert-warn" role="note" data-testid="ontology-readonly-notice">
                  已批准版本为只读。可以切换为当前生效版本，或基于此版本创建新的待审核更新。
                </div>
              )}

              <OntologyReadableView
                entityTypes={draft.entity_types}
                relations={draft.relations}
                coreEntityTypes={draft.core_entity_types}
                coreRelations={activeInfo?.core_relations}
              />
              {draft.status === "approved" && (
                <div className="form-actions ontology-actions">
                  {!draft.is_active && (
                    <button
                      type="button"
                      className="btn btn-primary"
                      onClick={() => void handleApprove()}
                      disabled={busy}
                      data-testid="ontology-activate-version"
                    >
                      {approving ? "正在切换…" : "切换为当前生效版本"}
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={() => void handleCreateRevision(draft.ontology_id)}
                    disabled={creatingRevision}
                    data-testid="ontology-revise-version"
                  >
                    {creatingRevision ? "正在创建更新草稿…" : "基于此版本创建更新草稿"}
                  </button>
                </div>
              )}

              <div
                className={`alert ${draft.validation.valid ? "alert-ok" : "alert-error"}`}
                role="status"
                data-testid="ontology-validation"
              >
                {draft.validation.valid ? (
                  <strong>结构校验通过</strong>
                ) : (
                  <>
                    <strong>
                      结构校验未通过（{draft.validation.issues.length} 个问题）
                    </strong>
                    <ul className="ontology-issue-list">
                      {draft.validation.issues.map((issue, idx) => (
                        <li key={idx}>
                          {issue.path && <code>{issue.path}</code>} {issue.message}
                        </li>
                      ))}
                    </ul>
                  </>
                )}
              </div>

              <div className="ontology-editor-form">
                <fieldset className="source-selection" disabled={inputsDisabled}>
                  <legend>关联资料</legend>
                  {importedSources.map((source) => (
                    <label className="checkbox-field" key={source.source_id}>
                      <input
                        type="checkbox"
                        checked={selectedSourceIds.includes(source.source_id)}
                        onChange={(event) => {
                          setSelectedSourceIds((current) => event.target.checked
                            ? [...current, source.source_id]
                            : current.filter((sourceId) => sourceId !== source.source_id));
                          setDirty(true);
                        }}
                      />
                      <span>{source.title}</span>
                      <code>{source.source_id}</code>
                    </label>
                  ))}
                  {importedSources.length === 0 && <p className="muted-note">暂无已导入资料。</p>}
                </fieldset>
                <div className="ontology-grid-2">
                  <label className="field">
                    <span className="field-label">本体名称</span>
                    <input
                      type="text"
                      value={draft.name}
                      onChange={(event) => updateDraft({ name: event.target.value })}
                      disabled={inputsDisabled}
                      data-testid="ontology-edit-name"
                    />
                  </label>
                  <label className="field">
                    <span className="field-label">本体说明</span>
                    <input
                      type="text"
                      value={draft.description}
                      onChange={(event) => updateDraft({ description: event.target.value })}
                      disabled={inputsDisabled}
                      data-testid="ontology-edit-description"
                    />
                  </label>
                </div>
                <label className="field">
                  <span className="field-label">场景描述</span>
                  <textarea
                    value={draft.scenario}
                    onChange={(event) => updateDraft({ scenario: event.target.value })}
                    rows={2}
                    disabled={inputsDisabled}
                    data-testid="ontology-edit-scenario"
                  />
                </label>

                <fieldset className="ontology-core-types" disabled={inputsDisabled}>
                  <legend className="field-label">复用的核心实体类型</legend>
                  <div className="ontology-checkbox-row">
                    {coreTypeChoices.map((typeName) => (
                      <label key={typeName} className="ontology-checkbox">
                        <input
                          type="checkbox"
                          checked={draft.core_entity_types.includes(typeName)}
                          onChange={() => toggleCoreType(typeName)}
                          disabled={inputsDisabled}
                          data-testid={`ontology-core-type-${typeName}`}
                        />
                        {typeName}
                      </label>
                    ))}
                  </div>
                </fieldset>

                <section className="ontology-section">
                  <div className="ontology-section-head">
                    <h3>实体类型（{draft.entity_types.length}）</h3>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      onClick={addEntityType}
                      disabled={inputsDisabled}
                      data-testid="ontology-add-entity-type"
                    >
                      添加实体类型
                    </button>
                  </div>
                  {draft.entity_types.length === 0 && (
                    <p className="muted-note">
                      尚未定义实体类型；至少需要定义一个才能通过结构校验。
                    </p>
                  )}
                  {draft.entity_types.map((entity, entityIndex) => (
                    <div
                      className="ontology-entity-card"
                      key={entityIndex}
                      data-testid="ontology-entity-type"
                    >
                      <div className="ontology-entity-head">
                        <input
                          type="text"
                          aria-label="实体类型名称"
                          value={entity.name}
                          onChange={(event) =>
                            updateEntityType(entityIndex, { name: event.target.value })
                          }
                          placeholder="PascalCase，例如 Applicant"
                          disabled={inputsDisabled}
                          data-testid="ontology-entity-name"
                        />
                        <input
                          type="text"
                          aria-label="实体类型标签"
                          value={entity.label}
                          onChange={(event) =>
                            updateEntityType(entityIndex, { label: event.target.value })
                          }
                          placeholder="中文标签，例如 申请人"
                          disabled={inputsDisabled}
                          data-testid="ontology-entity-label"
                        />
                        <button
                          type="button"
                          className="btn btn-ghost btn-xs"
                          onClick={() => removeEntityType(entityIndex)}
                          disabled={inputsDisabled}
                          data-testid="ontology-remove-entity-type"
                        >
                          移除实体类型
                        </button>
                      </div>
                      <input
                        type="text"
                        aria-label="实体类型说明"
                        value={entity.description}
                        onChange={(event) =>
                          updateEntityType(entityIndex, { description: event.target.value })
                        }
                        placeholder="实体类型说明"
                        disabled={inputsDisabled}
                        data-testid="ontology-entity-description"
                      />
                      <div className="ontology-properties">
                        <div className="ontology-subhead">
                          <span>属性（{entity.properties.length}）</span>
                          <button
                            type="button"
                            className="btn btn-ghost btn-xs"
                            onClick={() => addProperty(entityIndex)}
                            disabled={inputsDisabled}
                            data-testid="ontology-add-property"
                          >
                            添加属性
                          </button>
                        </div>
                        {entity.properties.map((prop, propIndex) => (
                          <div
                            className="ontology-property-row"
                            key={propIndex}
                            data-testid="ontology-property-row"
                          >
                            <input
                              type="text"
                              aria-label="属性名称"
                              value={prop.name}
                              onChange={(event) =>
                                updateProperty(entityIndex, propIndex, {
                                  name: event.target.value,
                                })
                              }
                              placeholder="snake_case"
                              disabled={inputsDisabled}
                              data-testid="ontology-property-name"
                            />
                            <input
                              type="text"
                              aria-label="属性标签"
                              value={prop.label}
                              onChange={(event) =>
                                updateProperty(entityIndex, propIndex, {
                                  label: event.target.value,
                                })
                              }
                              placeholder="中文标签"
                              disabled={inputsDisabled}
                              data-testid="ontology-property-label"
                            />
                            <select
                              aria-label="属性数据类型"
                              value={prop.data_type}
                              onChange={(event) =>
                                updateProperty(entityIndex, propIndex, {
                                  data_type: event.target.value,
                                })
                              }
                              disabled={inputsDisabled}
                              data-testid="ontology-property-type"
                            >
                              {DATA_TYPE_OPTIONS.map((option) => (
                                <option key={option.value} value={option.value}>
                                  {option.label}
                                </option>
                              ))}
                              {prop.data_type &&
                                !DATA_TYPE_OPTIONS.some(
                                  (option) => option.value === prop.data_type,
                                ) && (
                                  <option value={prop.data_type}>{prop.data_type}</option>
                                )}
                            </select>
                            <label className="ontology-checkbox">
                              <input
                                type="checkbox"
                                checked={prop.required}
                                onChange={(event) =>
                                  updateProperty(entityIndex, propIndex, {
                                    required: event.target.checked,
                                  })
                                }
                                disabled={inputsDisabled}
                                data-testid="ontology-property-required"
                              />
                              必填
                            </label>
                            <input
                              type="text"
                              aria-label="属性说明"
                              value={prop.description}
                              onChange={(event) =>
                                updateProperty(entityIndex, propIndex, {
                                  description: event.target.value,
                                })
                              }
                              placeholder="属性说明"
                              disabled={inputsDisabled}
                              data-testid="ontology-property-description"
                            />
                            <button
                              type="button"
                              className="btn btn-ghost btn-xs"
                              onClick={() => removeProperty(entityIndex, propIndex)}
                              disabled={inputsDisabled}
                              data-testid="ontology-remove-property"
                            >
                              移除
                            </button>
                          </div>
                        ))}
                      </div>
                    </div>
                  ))}
                </section>

                <section className="ontology-section">
                  <div className="ontology-section-head">
                    <h3>关系（{draft.relations.length}）</h3>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      onClick={addRelation}
                      disabled={inputsDisabled}
                      data-testid="ontology-add-relation"
                    >
                      添加关系
                    </button>
                  </div>
                  {draft.relations.length === 0 && (
                    <p className="muted-note">
                      尚未定义关系；至少需要定义一个才能通过结构校验。
                    </p>
                  )}
                  {draft.relations.map((relation, relationIndex) => (
                    <div
                      className="ontology-relation-row"
                      key={relationIndex}
                      data-testid="ontology-relation-row"
                    >
                      <input
                        type="text"
                        aria-label="关系名称"
                        value={relation.name}
                        onChange={(event) =>
                          updateRelation(relationIndex, { name: event.target.value })
                        }
                        placeholder="UPPER_SNAKE_CASE"
                        disabled={inputsDisabled}
                        data-testid="ontology-relation-name"
                      />
                      <input
                        type="text"
                        aria-label="关系标签"
                        value={relation.label}
                        onChange={(event) =>
                          updateRelation(relationIndex, { label: event.target.value })
                        }
                        placeholder="中文标签"
                        disabled={inputsDisabled}
                        data-testid="ontology-relation-label"
                      />
                      <select
                        aria-label="关系主体类型"
                        value={relation.subject_type}
                        onChange={(event) =>
                          updateRelation(relationIndex, {
                            subject_type: event.target.value,
                          })
                        }
                        disabled={inputsDisabled}
                        data-testid="ontology-relation-subject"
                      >
                        {relation.subject_type === "" && (
                          <option value="">请选择类型</option>
                        )}
                        {relationTypeOptions(draft, relation.subject_type).map((typeName) => (
                          <option key={typeName} value={typeName}>
                            {typeName}
                          </option>
                        ))}
                      </select>
                      <span aria-hidden="true">→</span>
                      <select
                        aria-label="关系客体类型"
                        value={relation.object_type}
                        onChange={(event) =>
                          updateRelation(relationIndex, {
                            object_type: event.target.value,
                          })
                        }
                        disabled={inputsDisabled}
                        data-testid="ontology-relation-object"
                      >
                        {relation.object_type === "" && (
                          <option value="">请选择类型</option>
                        )}
                        {relationTypeOptions(draft, relation.object_type).map((typeName) => (
                          <option key={typeName} value={typeName}>
                            {typeName}
                          </option>
                        ))}
                      </select>
                      <input
                        type="text"
                        aria-label="关系说明"
                        value={relation.description}
                        onChange={(event) =>
                          updateRelation(relationIndex, {
                            description: event.target.value,
                          })
                        }
                        placeholder="关系说明"
                        disabled={inputsDisabled}
                        data-testid="ontology-relation-description"
                      />
                      <button
                        type="button"
                        className="btn btn-ghost btn-xs"
                        onClick={() => removeRelation(relationIndex)}
                        disabled={inputsDisabled}
                        data-testid="ontology-remove-relation"
                      >
                        移除
                      </button>
                    </div>
                  ))}
                </section>
              </div>

              <div className="form-actions ontology-actions">
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={() => void handleSaveDraft()}
                  disabled={!canEdit || busy}
                  data-testid="ontology-save-draft"
                >
                  {saving ? "正在保存草稿…" : "保存草稿"}
                </button>
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => void handleApprove()}
                  disabled={
                    !canEdit || dirty || busy || !draft.validation.valid
                  }
                  data-testid="ontology-approve"
                >
                      {approving ? "正在编译并重建索引…" : "应用本体并重建索引"}
                </button>
              </div>
              {dirty && (
                <p className="field-hint" data-testid="ontology-dirty-hint">
                  有未保存的修改；请先保存草稿，再批准生效。
                </p>
              )}
              {!dirty && canEdit && !draft.validation.valid && (
                <p className="field-hint" data-testid="ontology-invalid-hint">
                  结构校验未通过：请修正并保存草稿后再批准生效。
                </p>
              )}
              {!dirty && canEdit && draft.validation.valid && (
                <p className="field-hint" data-testid="ontology-approve-hint">
                  应用前会编译 Wiki 并重建图谱与向量索引；全部成功后才切换当前生效本体。
                </p>
              )}
              {actionError && (
                <div className="alert alert-error" role="alert" data-testid="ontology-action-error">
                  {actionError}
                </div>
              )}
              {notice && (
                <div className="alert alert-ok" role="status" data-testid="ontology-notice">
                  {notice}
                </div>
              )}
            </>
          )}
        </section>
      </div>
    </div>
  );
}
