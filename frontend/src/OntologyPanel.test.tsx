import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ApiClientError, type WikiApiClient } from "./api";
import { OntologyPanel } from "./components/OntologyPanel";
import type {
  OntologyActiveResponse,
  OntologyCandidate,
  OntologyDocument,
} from "./types";

const CORE_ENTITY_TYPES = [
  "Regulation",
  "Provision",
  "Concept",
  "Procedure",
  "Claim",
  "Source",
  "Jurisdiction",
  "Scenario",
];

const INACTIVE_ACTIVE: OntologyActiveResponse = {
  active: false,
  ontology: null,
  active_ontology_id: null,
  core_ontology_version: "0.1.0",
  core_entity_types: CORE_ENTITY_TYPES,
  core_relations: [
    {
      name: "SCENARIO_USES_PROCEDURE",
      subject_type: "Scenario",
      object_type: "Procedure",
      description: "场景涉及某个流程。",
    },
  ],
};

function makeCandidate(overrides: Partial<OntologyCandidate> = {}): OntologyCandidate {
  const doc: OntologyDocument = {
    ontology_id: "onto_abc123def456",
    name: "居住证办理场景本体",
    scenario: "公安政务服务窗口办理居住证申请",
    description: "围绕居住证申请生成的场景本体。",
    status: "pending",
    version: "0.1.0",
    base_ontology_version: "0.1.0",
    core_entity_types: ["Scenario", "Procedure", "Concept"],
    entity_types: [
      {
        name: "Applicant",
        label: "申请人",
        description: "提出申请的个人",
        properties: [
          {
            name: "applicant_name",
            label: "姓名",
            data_type: "string",
            description: "",
            required: true,
            enum_values: [],
          },
        ],
      },
      {
        name: "Application",
        label: "申请",
        description: "一次申请记录",
        properties: [],
      },
      {
        name: "Material",
        label: "申请材料",
        description: "申请所需材料",
        properties: [],
      },
    ],
    relations: [
      {
        name: "SUBMITS",
        label: "提交",
        subject_type: "Applicant",
        object_type: "Application",
        description: "",
      },
      {
        name: "REQUIRES_MATERIAL",
        label: "需要材料",
        subject_type: "Application",
        object_type: "Material",
        description: "",
      },
    ],
    created_at: "2026-12-21T09:00:00Z",
    updated_at: "2026-12-21T09:00:00Z",
    approved_at: null,
    approved_by: null,
    generated_by: { provider: "fake", model: "fake-ontology-model" },
  };
  return {
    ...doc,
    validation: { valid: true, issues: [] },
    is_active: false,
    active_ontology_id: null,
    ...overrides,
  };
}

function activeFrom(candidate: OntologyCandidate): OntologyActiveResponse {
  return {
    active: true,
    ontology: candidate,
    active_ontology_id: candidate.ontology_id,
    core_ontology_version: "0.1.0",
    core_entity_types: CORE_ENTITY_TYPES,
    core_relations: INACTIVE_ACTIVE.core_relations,
  };
}

describe("OntologyPanel 场景驱动本体生成与审核", () => {
  it("生成候选后可编辑保存但不生效，显式批准后才激活并展示生效状态", async () => {
    const generated = makeCandidate();
    let currentCandidate: OntologyCandidate | null = null;
    let approved = false;

    const getActiveOntology = vi.fn().mockImplementation(async () =>
      approved && currentCandidate ? activeFrom(currentCandidate) : INACTIVE_ACTIVE,
    );
    const listOntologyCandidates = vi.fn().mockImplementation(async () => ({
      items: currentCandidate ? [currentCandidate] : [],
      active_ontology_id: approved && currentCandidate ? currentCandidate.ontology_id : null,
    }));
    const generateOntology = vi.fn().mockImplementation(async () => {
      currentCandidate = generated;
      return generated;
    });
    const updateOntologyCandidate = vi
      .fn()
      .mockImplementation(async (_id: string, input: Record<string, unknown>) => {
        currentCandidate = {
          ...(currentCandidate ?? generated),
          ...(input as Partial<OntologyCandidate>),
          ontology_id: generated.ontology_id,
          status: "pending",
          is_active: false,
          validation: { valid: true, issues: [] },
        };
        return currentCandidate;
      });
    const approveOntologyCandidate = vi.fn().mockImplementation(async () => {
      approved = true;
      currentCandidate = {
        ...(currentCandidate ?? generated),
        status: "approved",
        is_active: true,
        approved_at: "2026-12-21T10:00:00Z",
        approved_by: "human_reviewer",
        validation: { valid: true, issues: [] },
      };
      return currentCandidate;
    });

    const client = {
      getActiveOntology,
      listOntologyCandidates,
      listImportedSources: vi.fn().mockResolvedValue([
        { source_id: "src-test", title: "测试资料" },
      ]),
      generateOntology,
      updateOntologyCandidate,
      approveOntologyCandidate,
    } as unknown as WikiApiClient;

    const user = userEvent.setup();
    render(<OntologyPanel apiClient={client} />);

    await waitFor(() => {
      expect(screen.getByTestId("ontology-no-active")).toHaveTextContent(
        "尚无已批准的场景本体生效",
      );
    });
    expect(screen.getByTestId("ontology-core-chip")).toHaveTextContent("核心本体 v0.1.0");

    await user.type(
      screen.getByTestId("ontology-scenario-input"),
      "公安政务服务窗口办理居住证申请",
    );
    await user.type(screen.getByTestId("ontology-name-input"), "居住证办理场景本体");
    await user.click(screen.getByTestId("ontology-generate"));

    await waitFor(() => {
      expect(screen.getByTestId("ontology-candidate-status")).toHaveTextContent(
        "待审核（未生效）",
      );
    });
    expect(generateOntology).toHaveBeenCalledWith(
      "公安政务服务窗口办理居住证申请",
      ["src-test"],
      "居住证办理场景本体",
    );
    await waitFor(() => {
      expect(getActiveOntology).toHaveBeenCalledTimes(2);
    });
    expect(screen.getByTestId("ontology-validation")).toHaveTextContent("结构校验通过");
    expect(screen.getByTestId("ontology-no-active")).toBeInTheDocument();
    expect(screen.getAllByTestId("ontology-entity-type")).toHaveLength(3);
    expect(screen.getAllByTestId("ontology-relation-row")).toHaveLength(2);
    expect(screen.getByTestId("ontology-approve")).toBeEnabled();

    const firstEntity = screen.getAllByTestId("ontology-entity-type")[0];
    const labelInput = within(firstEntity).getByTestId("ontology-entity-label");
    await user.clear(labelInput);
    await user.type(labelInput, "申请人（修订）");
    expect(screen.getByTestId("ontology-dirty-hint")).toBeInTheDocument();
    expect(screen.getByTestId("ontology-approve")).toBeDisabled();

    await user.click(screen.getByTestId("ontology-save-draft"));
    await waitFor(() => {
      expect(updateOntologyCandidate).toHaveBeenCalledTimes(1);
    });
    const [savedId, savedInput] = updateOntologyCandidate.mock.calls[0];
    expect(savedId).toBe(generated.ontology_id);
    expect(
      (savedInput as { entity_types: Array<{ label: string }> }).entity_types[0].label,
    ).toBe("申请人（修订）");
    await waitFor(() => {
      expect(screen.queryByTestId("ontology-dirty-hint")).not.toBeInTheDocument();
    });
    // 保存后仍为待审核，活动本体未改变。
    expect(screen.getByTestId("ontology-candidate-status")).toHaveTextContent(
      "待审核（未生效）",
    );
    expect(screen.getByTestId("ontology-no-active")).toBeInTheDocument();
    expect(screen.getByTestId("ontology-approve")).toBeEnabled();

    await user.click(screen.getByTestId("ontology-approve"));
    await waitFor(() => {
      expect(approveOntologyCandidate).toHaveBeenCalledWith(generated.ontology_id, true);
    });
    await waitFor(() => {
      expect(screen.getByTestId("ontology-active-chip")).toHaveTextContent("已生效");
    });
    expect(screen.getByTestId("ontology-active-state")).toHaveTextContent(
      "居住证办理场景本体",
    );
    expect(screen.getByTestId("ontology-active-detail")).toHaveTextContent("实体类型 3 个");
    expect(screen.getAllByTestId("ontology-readable-view").length).toBeGreaterThan(0);
    await user.click(screen.getAllByRole("button", { name: /场景关系/ })[0]);
    expect(screen.getAllByText("提交").length).toBeGreaterThan(0);
    expect(screen.getByTestId("ontology-candidate-status")).toHaveTextContent(
      "已批准并生效",
    );
    expect(screen.getByTestId("ontology-readonly-notice")).toBeInTheDocument();
    expect(screen.getByTestId("ontology-save-draft")).toBeDisabled();
    expect(screen.getByTestId("ontology-revise-version")).toBeInTheDocument();
  });

  it("列出所有已批准版本，可阅读并切换当前生效版本", async () => {
    const previous = makeCandidate({
      ontology_id: "onto_old123456789",
      name: "旧版本本体",
      status: "approved",
      is_active: false,
      approved_at: "2026-12-20T10:00:00Z",
    });
    const current = makeCandidate({
      ontology_id: "onto_new123456789",
      name: "当前版本本体",
      status: "approved",
      is_active: true,
      approved_at: "2026-12-21T10:00:00Z",
    });
    let active = current;
    const getActiveOntology = vi.fn().mockImplementation(async () => activeFrom(active));
    const listOntologyCandidates = vi.fn().mockImplementation(async () => ({
      items: [current, previous],
      active_ontology_id: active.ontology_id,
    }));
    const approveOntologyCandidate = vi.fn().mockImplementation(async (id: string) => {
      active = { ...(id === previous.ontology_id ? previous : current), is_active: true };
      return active;
    });
    const client = {
      getActiveOntology,
      listOntologyCandidates,
      listImportedSources: vi.fn().mockResolvedValue([]),
      generateOntology: vi.fn(),
      createOntologyUpdateDraft: vi.fn(),
      updateOntologyCandidate: vi.fn(),
      approveOntologyCandidate,
    } as unknown as WikiApiClient;

    const user = userEvent.setup();
    render(<OntologyPanel apiClient={client} />);
    await waitFor(() => {
      expect(screen.getAllByTestId("ontology-candidate-item")).toHaveLength(2);
    });
    expect(screen.getByText("所有本体版本（2）")).toBeInTheDocument();

    await user.click(screen.getAllByTestId("ontology-candidate-item")[1]);
    expect(screen.getByTestId("ontology-candidate-status")).toHaveTextContent(
      "已批准（非当前生效）",
    );
    expect(screen.getAllByTestId("ontology-readable-view").length).toBeGreaterThan(0);
    expect(screen.getByTestId("ontology-revise-version")).toBeEnabled();
    await user.click(screen.getByTestId("ontology-activate-version"));
    await waitFor(() => {
      expect(approveOntologyCandidate).toHaveBeenCalledWith(previous.ontology_id, true);
      expect(screen.getByTestId("ontology-active-state")).toHaveTextContent("旧版本本体");
    });
  });

  it("把基于同一本体的修订版本放在同一组并允许逐版选择", async () => {
    const original = makeCandidate({
      ontology_id: "onto_lineage_root",
      name: "政务服务演示本体",
      status: "approved",
      version: "0.1.0",
      is_active: false,
      approved_at: "2026-12-20T10:00:00Z",
      generated_by: { provider: "fake" },
    });
    const revision = makeCandidate({
      ontology_id: "onto_lineage_revision",
      name: original.name,
      status: "approved",
      version: "0.1.1",
      is_active: true,
      approved_at: "2026-12-21T10:00:00Z",
      generated_by: {
        source: "active_ontology_revision",
        supersedes_ontology_id: original.ontology_id,
      },
    });
    const client = {
      getActiveOntology: vi.fn().mockResolvedValue(activeFrom(revision)),
      listOntologyCandidates: vi.fn().mockResolvedValue({
        items: [revision, original],
        active_ontology_id: revision.ontology_id,
      }),
      listImportedSources: vi.fn().mockResolvedValue([]),
      generateOntology: vi.fn(),
      createOntologyUpdateDraft: vi.fn(),
      updateOntologyCandidate: vi.fn(),
      approveOntologyCandidate: vi.fn(),
    } as unknown as WikiApiClient;

    const user = userEvent.setup();
    render(<OntologyPanel apiClient={client} />);

    const group = await screen.findByTestId("ontology-version-group");
    expect(screen.getAllByTestId("ontology-version-group")).toHaveLength(1);
    expect(within(group).getByText(original.name)).toBeInTheDocument();
    expect(within(group).getByText("2 个版本")).toBeInTheDocument();
    expect(within(group).getAllByTestId("ontology-candidate-item")).toHaveLength(2);

    await user.click(within(group).getByRole("button", { name: /v0\.1\.0/ }));
    expect(screen.getByTestId("ontology-editor")).toHaveTextContent(original.ontology_id);
    expect(screen.getByTestId("ontology-candidate-status")).toHaveTextContent(
      "已批准（非当前生效）",
    );
  });

  it("无效草稿展示校验问题并禁止批准，修正保存后才可批准生效", async () => {
    const invalid = makeCandidate({
      validation: {
        valid: false,
        issues: [
          {
            code: "unknown_relation_type",
            path: "relations[0].object_type",
            message:
              "关系 SUBMITS 的 object_type 引用未声明的类型 'MissingEntity'；请先在实体类型或 core_entity_types 中声明。",
          },
        ],
      },
    });
    let current = invalid;
    let approved = false;
    const getActiveOntology = vi
      .fn()
      .mockImplementation(async () => (approved ? activeFrom(current) : INACTIVE_ACTIVE));
    const listOntologyCandidates = vi
      .fn()
      .mockImplementation(async () => ({ items: [current], active_ontology_id: null }));
    const updateOntologyCandidate = vi
      .fn()
      .mockImplementation(async (_id: string, input: Record<string, unknown>) => {
        current = {
          ...current,
          ...(input as Partial<OntologyCandidate>),
          validation: { valid: true, issues: [] },
          is_active: false,
        };
        return current;
      });
    const approveOntologyCandidate = vi.fn().mockImplementation(async () => {
      approved = true;
      current = {
        ...current,
        status: "approved",
        is_active: true,
        approved_at: "2026-12-21T10:00:00Z",
        approved_by: "human_reviewer",
        validation: { valid: true, issues: [] },
      };
      return current;
    });
    const client = {
      getActiveOntology,
      listOntologyCandidates,
      listImportedSources: vi.fn().mockResolvedValue([]),
      generateOntology: vi.fn(),
      updateOntologyCandidate,
      approveOntologyCandidate,
    } as unknown as WikiApiClient;

    const user = userEvent.setup();
    render(<OntologyPanel apiClient={client} />);

    await waitFor(() => {
      expect(screen.getAllByTestId("ontology-candidate-item")).toHaveLength(1);
    });
    await user.click(screen.getByTestId("ontology-candidate-item"));
    expect(screen.getByTestId("ontology-candidate-status")).toHaveTextContent(
      "待审核（未生效）",
    );
    expect(screen.getByTestId("ontology-validation")).toHaveTextContent(
      "结构校验未通过（1 个问题）",
    );
    expect(screen.getByTestId("ontology-validation")).toHaveTextContent(
      "relations[0].object_type",
    );
    expect(screen.getByTestId("ontology-invalid-hint")).toBeInTheDocument();
    expect(screen.getByTestId("ontology-approve")).toBeDisabled();
    expect(screen.getByTestId("ontology-no-active")).toBeInTheDocument();

    const relationRow = screen.getAllByTestId("ontology-relation-row")[0];
    await user.selectOptions(
      within(relationRow).getByTestId("ontology-relation-object"),
      "Material",
    );
    expect(screen.getByTestId("ontology-dirty-hint")).toBeInTheDocument();
    expect(screen.getByTestId("ontology-approve")).toBeDisabled();

    await user.click(screen.getByTestId("ontology-save-draft"));
    await waitFor(() => {
      expect(screen.getByTestId("ontology-validation")).toHaveTextContent(
        "结构校验通过",
      );
    });
    expect(screen.getByTestId("ontology-approve")).toBeEnabled();
    expect(screen.getByTestId("ontology-no-active")).toBeInTheDocument();

    await user.click(screen.getByTestId("ontology-approve"));
    await waitFor(() => {
      expect(screen.getByTestId("ontology-active-chip")).toHaveTextContent("已生效");
    });
    expect(approveOntologyCandidate).toHaveBeenCalledWith(invalid.ontology_id, true);
  });

  it("批准被后端校验拒绝时显示错误并保持未生效状态", async () => {
    const candidate = makeCandidate();
    const getActiveOntology = vi.fn().mockResolvedValue(INACTIVE_ACTIVE);
    const listOntologyCandidates = vi
      .fn()
      .mockResolvedValue({ items: [candidate], active_ontology_id: null });
    const approveOntologyCandidate = vi.fn().mockRejectedValue(
      new ApiClientError("候选本体结构校验失败（1 个问题）：关系引用未声明类型", {
        status: 422,
        stage: "validation",
        code: "ONTOLOGY_VALIDATION_FAILED",
        details: {
          issues: [
            {
              code: "unknown_relation_type",
              path: "relations[0].object_type",
              message:
                "关系 SUBMITS 的 object_type 引用未声明的类型 'MissingEntity'。",
            },
          ],
        },
      }),
    );
    const client = {
      getActiveOntology,
      listOntologyCandidates,
      listImportedSources: vi.fn().mockResolvedValue([]),
      generateOntology: vi.fn(),
      updateOntologyCandidate: vi.fn(),
      approveOntologyCandidate,
    } as unknown as WikiApiClient;

    const user = userEvent.setup();
    render(<OntologyPanel apiClient={client} />);

    await waitFor(() => {
      expect(screen.getAllByTestId("ontology-candidate-item")).toHaveLength(1);
    });
    await user.click(screen.getByTestId("ontology-candidate-item"));
    expect(screen.getByTestId("ontology-approve")).toBeEnabled();

    await user.click(screen.getByTestId("ontology-approve"));
    await waitFor(() => {
      expect(screen.getByTestId("ontology-action-error")).toHaveTextContent(
        "应用本体失败",
      );
    });
    expect(screen.getByTestId("ontology-validation")).toHaveTextContent(
      "结构校验未通过（1 个问题）",
    );
    expect(screen.getByTestId("ontology-approve")).toBeDisabled();
    expect(screen.getByTestId("ontology-no-active")).toBeInTheDocument();
    expect(getActiveOntology).toHaveBeenCalledTimes(1);
  });
});
