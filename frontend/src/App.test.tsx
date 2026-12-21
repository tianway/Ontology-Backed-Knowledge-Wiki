import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { App } from "./App";
import { WikiApiClient, normalizeAnswerResponse } from "./api";
import { CompareOverview } from "./components/CompareOverview";
import { AnswerView } from "./components/AnswerView";
import { EXAMPLE_QUESTIONS } from "./components/QuestionPanel";
import { ImportPanel } from "./components/ImportPanel";
import { StatusBar } from "./components/StatusBar";
import type { AnswerResponse, ImportJobRecord, SystemStatus } from "./types";

function makeMockClient(overrides: Partial<WikiApiClient> = {}): WikiApiClient {
  const defaultStatus: SystemStatus = {
    service_status: "ok",
    reachable: true,
    active_index: {
      index_version: "idx-2026-01",
      wiki_revision: "f3ffb4d999",
      ontology_version: "0.1.0",
      built_at: "2026-04-17T08:00:00Z",
      graph_store: "ladybugdb",
      vector_store: "lancedb",
      document_count: 3,
      wiki_page_count: 5,
    },
    sync: {
      status: "succeeded",
      target_revision: "f3ffb4d999",
      active_revision: "f3ffb4d999",
      started_at: "2026-04-17T07:59:00Z",
      finished_at: "2026-04-17T08:00:00Z",
    },
    sync_history: [
      {
        run_id: "run-1",
        target_revision: "f3ffb4d999",
        status: "succeeded",
        started_at: "2026-04-17T07:59:00Z",
        finished_at: "2026-04-17T08:00:00Z",
      },
    ],
    config_warnings: [],
  };

  const client = {
    getStatus: vi.fn().mockResolvedValue(defaultStatus),
    askQuestion: vi.fn(),
    listImports: vi.fn().mockResolvedValue([]),
    uploadFile: vi.fn(),
    retryImport: vi.fn(),
    retrySync: vi.fn().mockResolvedValue(defaultStatus),
    runSync: vi.fn().mockResolvedValue(defaultStatus),
    listWikiPages: vi.fn().mockResolvedValue({
      items: [],
      total: 0,
      index_version: null,
      wiki_revision: null,
    }),
    getWikiPage: vi.fn(),
    getActiveOntology: vi.fn().mockResolvedValue({
      active: false,
      ontology: null,
      active_ontology_id: null,
      core_ontology_version: "0.1.0",
      core_entity_types: ["Scenario", "Procedure", "Concept"],
      core_relations: [],
    }),
    listOntologyCandidates: vi.fn().mockResolvedValue({
      items: [],
      active_ontology_id: null,
    }),
    ...overrides,
  } as unknown as WikiApiClient;

  return client;
}

describe("本体驱动知识 Wiki 界面", () => {
  it("为问题渲染活动索引版本、Wiki 修订和逐条结论证据", async () => {
    const mockAnswer: AnswerResponse = {
      question: "What are the filing requirements for administrative licensing?",
      approach: "wiki_ssot",
      status: "answered_with_caveats",
      summary: "Applications require complete statutory materials; missing items must be notified once.",
      query_date: "2024-01-01",
      historical_query: true,
      legal_version_mode: "historical",
      index_metadata: {
        index_version: "idx-2026-01",
        wiki_revision: "f3ffb4d999",
        ontology_version: "0.1.0",
      },
      model: {
        provider: "openai_compatible",
        model: "test-model",
      },
      notices: [
        {
          kind: "conflict",
          message: "Provincial guidance lists an additional electronic portal step.",
        },
      ],
      claims: [
        {
          claim_id: "clm-1",
          text: "Authority must notify applicant of all missing materials in a single notice within 5 days.",
          supported: true,
          requires_verification: false,
          evidence: [
            {
              evidence_id: "ev-1",
              source_id: "src-nat-001",
              regulation_name: "Administrative Licensing Law",
              provision_number: "Article 32",
              official_url: "https://www.gov.cn/example",
              location_text: "Chapter IV, Article 32",
              excerpt: "Where application materials are incomplete, the organ shall inform the applicant once within five days.",
              wiki_page: "wiki/sources/src-nat-001.md",
              validity: { status: "effective", determination: "in_force" },
            },
          ],
        },
      ],
      citations: [],
      retrieval: {
        channels_attempted: ["concept_page", "graph"],
        channels_used: ["concept_page", "graph"],
        concept_hits: 1,
        graph_hits: 1,
        hybrid_hits: 0,
        vector_hits: 0,
        latency_ms: 420,
      },
    };

    const client = makeMockClient({
      askQuestion: vi.fn().mockResolvedValue(mockAnswer),
    });

    const user = userEvent.setup();
    render(<App apiClient={client} />);

    await waitFor(() => {
      expect(screen.getByText("idx-2026-01")).toBeInTheDocument();
    });
    expect(screen.getByText("f3ffb4d999")).toBeInTheDocument();

    const textarea = screen.getByLabelText(/问题或虚拟案例情境/);
    await user.type(textarea, "What are the filing requirements for administrative licensing?");
    await user.click(screen.getByRole("button", { name: /提交问题/ }));

    await waitFor(() => {
      expect(screen.getByText(/Applications require complete statutory materials/i)).toBeInTheDocument();
    });

    expect(screen.getByText("Administrative Licensing Law")).toBeInTheDocument();
    expect(screen.getByText("Article 32")).toBeInTheDocument();
    expect(screen.getByText(/inform the applicant once within five days/i)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /官方来源/ })).toHaveAttribute(
      "href",
      "https://www.gov.cn/example",
    );
    expect(screen.getByText(/Provincial guidance lists an additional electronic portal step/i)).toBeInTheDocument();
    expect(screen.getByTestId("answer-index-provenance")).toHaveTextContent("idx-2026-01");
    expect(screen.getByTestId("answer-index-provenance")).toHaveTextContent("f3ffb4d999");
  });

  it("展示上传解析/索引失败并允许重试失败的导入任务", async () => {
    const failedJob: ImportJobRecord = {
      job_id: "imp-fail-1",
      filename: "scanned-policy.pdf",
      status: "failed",
      parse_status: "failed",
      ocr_status: "error",
      index_status: "skipped",
      error_stage: "ocr",
      error: "OCR failed on page 2: unreadable scan",
      can_retry: true,
    };

    const retriedJob: ImportJobRecord = {
      ...failedJob,
      status: "indexed",
      parse_status: "ok",
      ocr_status: "ok",
      index_status: "succeeded",
      chunk_count: 9,
      wiki_page: "wiki/sources/scanned-policy.md",
      error: null,
      error_stage: null,
      can_retry: false,
    };

    const client = makeMockClient({
      listImports: vi.fn().mockResolvedValue([]),
      uploadFile: vi.fn().mockResolvedValue(failedJob),
      retryImport: vi.fn().mockResolvedValue(retriedJob),
    });

    const user = userEvent.setup();
    render(<App apiClient={client} />);

    await user.click(screen.getByRole("button", { name: /导入资料/ }));

    const fileInput = screen.getByLabelText(/来源文档/);
    const pdfFile = new File(["%PDF-1.4"], "scanned-policy.pdf", { type: "application/pdf" });
    await user.upload(fileInput, pdfFile);
    await user.click(screen.getByRole("button", { name: /导入文件/ }));

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent("OCR failed on page 2: unreadable scan");
    });

    await user.click(screen.getByRole("button", { name: /^重试$/ }));

    await waitFor(() => {
      expect(screen.getAllByText(/wiki\/sources\/scanned-policy\.md/i).length).toBeGreaterThanOrEqual(1);
    });
  });

  it("显示同步失败并保留上一版索引可见，同时触发重试", async () => {
    const failedStatus: SystemStatus = {
      service_status: "degraded",
      reachable: true,
      active_index: {
        index_version: "idx-2026-01",
        wiki_revision: "prev111",
        graph_store: "ladybugdb",
        vector_store: "lancedb",
      },
      sync: {
        status: "failed",
        target_revision: "next222",
        active_revision: "prev111",
        error_summary: "Vector projection write timed out",
        previous_index_preserved: true,
        can_retry: true,
      },
      sync_history: [],
      config_warnings: [],
    };

    const recoveredStatus: SystemStatus = {
      ...failedStatus,
      service_status: "ok",
      active_index: { ...failedStatus.active_index, index_version: "idx-2026-02", wiki_revision: "next222" },
      sync: {
        status: "succeeded",
        target_revision: "next222",
        active_revision: "next222",
      },
    };

    const retrySync = vi.fn().mockResolvedValue(recoveredStatus);
    const client = makeMockClient({
      getStatus: vi.fn().mockResolvedValue(failedStatus),
      retrySync,
    });

    const user = userEvent.setup();
    render(<App apiClient={client} />);

    await waitFor(() => {
      expect(screen.getByText(/同步失败（沿用上一版索引）/)).toBeInTheDocument();
    });

    await user.click(screen.getByText(/同步失败（沿用上一版索引）/));
    expect(screen.getByTestId("sync-failure-alert")).toHaveTextContent(
      "Vector projection write timed out",
    );

    await user.click(screen.getByRole("button", { name: /重试失败的同步/ }));
    await waitFor(() => {
      expect(retrySync).toHaveBeenCalledTimes(1);
      expect(screen.getAllByText("idx-2026-02").length).toBeGreaterThanOrEqual(1);
    });
  });

  it("将没有来源引用的题设事实标为前提，不显示待核实或无证据缺口", () => {
    const answer = normalizeAnswerResponse({
      question: "如何处理这个案例？",
      status: "answered_with_caveats",
      case_analysis: {
        key_facts: ["申请公开整个行政执法案卷，案卷同时可能含有可公开内容。"],
      },
    });

    render(<AnswerView answer={answer} />);

    expect(screen.getByText("题设前提")).toBeInTheDocument();
    expect(screen.queryByText("需核实")).not.toBeInTheDocument();
    expect(screen.queryByText("无证据支持 / 存在缺口")).not.toBeInTheDocument();
    expect(screen.queryByText(/请视为未经核实/)).not.toBeInTheDocument();
  });

  it("将问题中明确给出的条件句视为题设前提", () => {
    const question =
      '有人申请公开一整本行政执法案卷，机关准备统一答复“内部资料”。如果案卷里既有执法过程中形成的材料，也有可能可以公开的部分，能否整本都拒绝？如果内容可以区分处理，答复时应如何处理，诉讼中又要提交什么证据？';
    const answer = normalizeAnswerResponse({
      question,
      status: "answered_with_caveats",
      claims: [
        {
          claim_id: "C1",
          statement: "需核实案卷各项内容及其是否属于执法案卷、过程性信息或可公开信息。",
          section: "facts_to_verify",
          requires_verification: true,
          evidence: [{ source_id: "src-regulation", excerpt: "相关公开规则" }],
        },
        {
          claim_id: "C2",
          statement: "需核实具体申请日期及是否曾通知补正。",
          section: "facts_to_verify",
          requires_verification: true,
          evidence: [],
        },
      ],
    });

    render(<CompareOverview wiki={answer} baseline={answer} />);

    const points = screen.getAllByTestId("compare-key-point");
    expect(points).toHaveLength(4);
    for (const point of [points[0], points[2]]) {
      expect(point).toHaveTextContent("题设前提");
      expect(point).not.toHaveTextContent("未受支持");
    }
    for (const point of [points[1], points[3]]) {
      expect(point).toHaveTextContent("需核实");
      expect(point).not.toHaveTextContent("题设前提");
    }
  });

  it("准确渲染 vector_baseline 历史 insufficient_evidence 复现用例，不显示 Wiki、现行有效或“有证据（0）”", () => {
    const answer = normalizeAnswerResponse({
      mode: "vector_baseline",
      as_of_date: "2020-06-01",
      status: "insufficient_evidence",
      case_analysis: {
        facts_to_verify: ["Check date"],
        concrete_steps: ["No support"],
      },
      claims: [
        {
          section: "concrete_steps",
          statement: "No support",
          confidence: "insufficient_evidence",
          evidence: [],
        },
      ],
    });

    render(<AnswerView answer={answer} />);

    expect(screen.getByText("向量 RAG 基线")).toBeInTheDocument();
    expect(screen.queryByText("Wiki-as-SSOT")).not.toBeInTheDocument();
    expect(screen.getByText("证据不足")).toBeInTheDocument();
    expect(screen.getByText("历史时点：2020-06-01")).toBeInTheDocument();
    expect(screen.queryByText(/^现行有效/)).not.toBeInTheDocument();
    expect(screen.queryByText(/Evidenced \(0\)/i)).not.toBeInTheDocument();

    expect(screen.getByText("需核实")).toBeInTheDocument();
    expect(screen.getByText("无证据")).toBeInTheDocument();
    expect(screen.getAllByText("无证据支持 / 存在缺口").length).toBeGreaterThanOrEqual(1);
  });

  it("错误或 insufficient_evidence 时不显示“现行有效”，并展示 conflict/unknown_validity 结论", () => {
    const errorAnswer = normalizeAnswerResponse({
      mode: "wiki",
      status: "error",
      answer: "Generation failed",
      error: "LLM timeout",
      claims: [],
    });
    const { rerender } = render(<AnswerView answer={errorAnswer} />);
    expect(screen.getByText("错误")).toBeInTheDocument();
    expect(screen.getByText("效力不可用")).toBeInTheDocument();
    expect(screen.queryByText(/^现行有效/)).not.toBeInTheDocument();

    const insufficientAnswer = normalizeAnswerResponse({
      mode: "wiki",
      status: "insufficient_evidence",
      validity_notice: "insufficient_evidence",
      answer: "No matching provisions found.",
      claims: [],
    });
    rerender(<AnswerView answer={insufficientAnswer} />);
    expect(screen.getByText("效力未经核实")).toBeInTheDocument();
    expect(screen.queryByText(/^现行有效/)).not.toBeInTheDocument();

    const conflictAnswer = normalizeAnswerResponse({
      mode: "wiki",
      status: "conflict",
      validity_notice: "conflict",
      answer: "Two regulations specify different timelines.",
      conflicts: [
        {
          topic: "Filing timeline",
          description: "Different deadlines across rules.",
          positions: [
            {
              statement: "5 days",
              regulation_name: "Rule A",
              provision_number: "Art 1",
              effective_date: "2020-01-01",
            },
            {
              statement: "10 days",
              regulation_name: "Rule B",
              provision_number: "Art 2",
              effective_date: "2021-01-01",
            },
          ],
        },
      ],
      claims: [
        {
          claim_id: "C1",
          statement: "Deadline is disputed.",
          confidence: "conflict",
          validity_status: "effective",
          evidence: [
            {
              source_id: "src-a",
              regulation_name: "Rule A",
              provision_number: "Art 1",
              excerpt: "5 days",
              validity_status: "effective",
            },
          ],
        },
        {
          claim_id: "C2",
          statement: "Validity of provincial notice is unrecorded.",
          confidence: "unknown_validity",
          validity_status: "unknown",
          evidence: [
            {
              source_id: "src-c",
              regulation_name: "Provincial Notice",
              excerpt: "Applies locally.",
              validity_status: "unknown",
            },
          ],
        },
      ],
    });
    rerender(<AnswerView answer={conflictAnswer} />);
    expect(screen.getByText("检测到来源冲突")).toBeInTheDocument();
    expect(screen.getByText("法律依据存在冲突")).toBeInTheDocument();
    expect(screen.queryByText(/^现行有效/)).not.toBeInTheDocument();
    expect(screen.getByText("存在冲突（1）")).toBeInTheDocument();
    expect(screen.getByText("效力：现行有效")).toBeInTheDocument();
    expect(screen.getByText("效力未知（1）")).toBeInTheDocument();
    expect(screen.getByTestId("answer-conflicts")).toHaveTextContent("Rule A");
    expect(screen.getByTestId("answer-conflicts")).toHaveTextContent("Rule B");
  });

  it("在 StatusBar 和 SyncPanel 中准确渲染未知、未初始化和首次失败同步状态", async () => {
    const uninitStatus: SystemStatus = {
      service_status: "ok",
      reachable: true,
      active_index: {},
      sync: { status: "uninitialized" },
      sync_history: [],
      config_warnings: [],
    };
    const { rerender } = render(
      <StatusBar status={uninitStatus} loading={false} onRefresh={vi.fn()} onOpenSyncTab={vi.fn()} />,
    );
    const uninitBadge = screen.getByRole("button", { name: /索引未初始化/ });
    expect(uninitBadge).toHaveClass("badge-warn");
    expect(screen.queryByText(/索引就绪/)).not.toBeInTheDocument();

    const unknownStatus: SystemStatus = {
      service_status: "ok",
      reachable: true,
      active_index: {},
      sync: { status: "unknown" },
      sync_history: [],
      config_warnings: [],
    };
    rerender(
      <StatusBar status={unknownStatus} loading={false} onRefresh={vi.fn()} onOpenSyncTab={vi.fn()} />,
    );
    const unknownBadge = screen.getByRole("button", { name: /索引状态未知/ });
    expect(unknownBadge).toHaveClass("badge-warn");
    expect(screen.queryByText(/索引就绪/)).not.toBeInTheDocument();

    const firstFailStatus: SystemStatus = {
      service_status: "degraded",
      reachable: true,
      active_index: {},
      sync: {
        status: "failed",
        target_revision: "init-rev-1",
        error_summary: "Initial projection build failed",
        previous_index_preserved: false,
        can_retry: true,
      },
      sync_history: [],
      config_warnings: [],
    };
    const client = makeMockClient({
      getStatus: vi.fn().mockResolvedValue(firstFailStatus),
    });
    const user = userEvent.setup();
    render(<App apiClient={client} />);

    await waitFor(() => {
      expect(screen.getByText(/同步失败（无活动索引）/)).toBeInTheDocument();
    });
    expect(screen.queryByText(/沿用上一版索引/)).not.toBeInTheDocument();
    const failBtn = screen.getByRole("button", { name: /同步失败（无活动索引）/ });
    expect(failBtn).toHaveClass("badge-error");

    await user.click(failBtn);
    expect(screen.getByTestId("sync-failure-alert")).toHaveTextContent(
      "Initial projection build failed",
    );
    expect(screen.getByTestId("sync-failure-alert")).toHaveTextContent(
      "当前没有可用的上一版活动索引",
    );
    expect(screen.getByTestId("sync-failure-alert")).not.toHaveTextContent(
      "继续生效并可正常查询",
    );
  });

  it("状态栏优先展示活动场景本体版本，并在无活动场景本体时回退到核心版本", () => {
    const status: SystemStatus = {
      service_status: "ok",
      reachable: true,
      active_index: { ontology_version: "0.1.0" },
      sync: { status: "succeeded" },
      sync_history: [],
      config_warnings: [],
    };
    const { rerender } = render(
      <StatusBar
        status={status}
        scenarioOntologyVersion="0.1.1"
        loading={false}
        onRefresh={vi.fn()}
        onOpenSyncTab={vi.fn()}
      />,
    );

    expect(screen.getByTestId("ontology-version-pill")).toHaveTextContent("场景本体0.1.1");
    expect(screen.getByTestId("ontology-version-pill")).toHaveAttribute(
      "title",
      "当前生效场景本体 v0.1.1（核心结构 v0.1.0）",
    );

    rerender(
      <StatusBar
        status={status}
        scenarioOntologyVersion={null}
        loading={false}
        onRefresh={vi.fn()}
        onOpenSyncTab={vi.fn()}
      />,
    );
    expect(screen.getByTestId("ontology-version-pill")).toHaveTextContent("核心本体0.1.0");
  });

  it("提供可选的回答岗位侧重点，切换选项时保留选择，发送 userRole，清空后省略", async () => {
    const answer = normalizeAnswerResponse({
      question: "Role focus question",
      mode: "wiki",
      status: "answered",
      answer: "Role-aware answer.",
      claims: [],
    });
    const askQuestion = vi.fn().mockResolvedValue(answer);
    const client = makeMockClient({ askQuestion });
    const user = userEvent.setup();
    render(<App apiClient={client} />);

    const roleSelect = screen.getByLabelText(/回答岗位侧重点/) as HTMLSelectElement;
    expect(roleSelect.value).toBe("");
    expect(screen.getByTestId("user-role-hint")).toHaveTextContent(
      /不会改变权限、检索范围、证据或法律依据/,
    );

    const expectedRoles: Array<[string, string]> = [
      ["police_office_staff", "综合内勤/办公室"],
      ["police_case_leader", "案件负责人"],
      ["police_legal_review", "法制审核"],
      ["frontline_police", "一线执法"],
      ["traffic_police", "交通警察"],
      ["public_security_service_window", "公安政务服务窗口"],
      ["public_information_officer", "政务公开/信息"],
      ["government_data_officer", "政务数据"],
      ["police_procurement", "警务采购"],
      ["police_training", "警务培训"],
      ["police_legal_supervision", "执法监督"],
      ["public_security_licensing", "公安行政许可"],
      ["police_case_handler", "案件办理"],
    ];
    const optionValues = Array.from(roleSelect.options).map((o) => o.value);
    expect(optionValues[0]).toBe("");
    for (const [value, label] of expectedRoles) {
      expect(optionValues).toContain(value);
      expect(screen.getByRole("option", { name: label })).toHaveValue(value);
    }

    await user.selectOptions(roleSelect, "police_legal_review");
    await user.selectOptions(screen.getByLabelText(/检索模式/), "compare");
    expect(screen.queryByLabelText(/历史时点日期/)).not.toBeInTheDocument();
    expect(screen.queryByLabelText(/按虚拟案例情境分析/)).not.toBeInTheDocument();
    expect(roleSelect.value).toBe("police_legal_review");

    const textarea = screen.getByLabelText(/问题或虚拟案例情境/);
    await user.type(textarea, "Role focus question");
    await user.click(screen.getByRole("button", { name: /提交问题/ }));
    await waitFor(() => {
      expect(askQuestion).toHaveBeenCalledTimes(1);
    });
    expect(askQuestion.mock.calls[0][0]).toEqual({
      question: "Role focus question",
      mode: "compare",
      userRole: "police_legal_review",
    });
    expect(askQuestion.mock.calls[0][0]).not.toHaveProperty("queryDate");
    expect(askQuestion.mock.calls[0][0]).not.toHaveProperty("isFictionalCase");

    await user.selectOptions(roleSelect, "");
    expect(roleSelect.value).toBe("");
    await user.click(screen.getByRole("button", { name: /提交问题/ }));
    await waitFor(() => {
      expect(askQuestion).toHaveBeenCalledTimes(2);
    });
    const clearedSubmission = askQuestion.mock.calls[1][0];
    expect(clearedSubmission.question).toBe("Role focus question");
    expect(clearedSubmission.userRole).toBeUndefined();
  });

  it("提供示例问题，仅填充问题输入框而不提交或重置状态", async () => {
    const answer = normalizeAnswerResponse({
      question: "Existing question",
      mode: "wiki",
      status: "answered",
      answer: "Existing answer must stay visible.",
      claims: [],
    });
    const askQuestion = vi.fn().mockResolvedValue(answer);
    const client = makeMockClient({ askQuestion });
    const fetchSpy = vi.spyOn(globalThis, "fetch");
    const user = userEvent.setup();
    render(<App apiClient={client} />);

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "向知识 Wiki 提问" })).toBeInTheDocument();
    });

    const textarea = screen.getByLabelText(/问题或虚拟案例情境/) as HTMLTextAreaElement;
    const modeSelect = screen.getByLabelText(/检索模式/) as HTMLSelectElement;
    const roleSelect = screen.getByLabelText(/回答岗位侧重点/) as HTMLSelectElement;

    await user.selectOptions(modeSelect, "vector_rag");
    await user.selectOptions(roleSelect, "traffic_police");
    await user.type(textarea, "Existing question");
    await user.click(screen.getByRole("button", { name: /提交问题/ }));

    await waitFor(() => {
      expect(screen.getByText("Existing answer must stay visible.")).toBeInTheDocument();
    });
    expect(askQuestion).toHaveBeenCalledTimes(1);
    askQuestion.mockClear();
    fetchSpy.mockClear();

    const group = screen.getByRole("group", { name: "试试这些问题" });
    const buttons = within(group).getAllByTestId("example-question-btn");
    expect(buttons.length).toBe(2);
    expect(buttons.map((button) => button.textContent)).toEqual(
      EXAMPLE_QUESTIONS.map((example) => `${example.tag}${example.question}`),
    );

    const allExamples = EXAMPLE_QUESTIONS.map((example) => example.question).join("\n");
    expect(allExamples).toMatch(/听证/);
    expect(allExamples).toMatch(/几日|5日/);
    expect(allExamples).toMatch(/公开/);
    // 已实测验证的版本对比题放在首位，旧的“查封、扣押”示例题不得回归
    expect(EXAMPLE_QUESTIONS[0].tag).toBe("版本对比");
    expect(EXAMPLE_QUESTIONS[0].question).toContain("3日内提出听证");
    expect(EXAMPLE_QUESTIONS[0].question).toContain("5日");
    expect(EXAMPLE_QUESTIONS[0].focus).toMatch(/Wiki 串起现行五日、旧版三日及版本变化/);
    expect(EXAMPLE_QUESTIONS[1].question).toMatch(/内容可以区分处理.*诉讼中又要提交什么证据/);
    expect(EXAMPLE_QUESTIONS[1].focus).toMatch(/Wiki 覆盖可区分处理和诉讼举证/);
    expect(allExamples).not.toMatch(/查封|扣押/);
    // 每题都给出可核对的观察方向，并提示可切到对比模式
    for (const example of EXAMPLE_QUESTIONS) {
      expect(example.tag.length).toBeGreaterThan(0);
      expect(example.focus.length).toBeGreaterThan(0);
    }
    expect(within(group).getByText("跨文件综合")).toBeInTheDocument();
    expect(within(group).getByText("版本对比")).toBeInTheDocument();
    expect(within(group).getByTestId("example-questions-hint")).toHaveTextContent(
      /同一道题并排运行 Wiki 与向量基线/,
    );
    expect(within(group).getByTestId("example-questions-hint")).toHaveTextContent(
      /最近一次本地复测差异.*结果会随活动索引与模型变化/,
    );

    for (const [index, example] of EXAMPLE_QUESTIONS.entries()) {
      const button = buttons[index];
      expect(button).toHaveAttribute("type", "button");
      await user.click(button);
      expect(textarea.value).toBe(example.question);
      // 不改变检索模式、岗位侧重等既有选择
      expect(modeSelect.value).toBe("vector_rag");
      expect(roleSelect.value).toBe("traffic_police");
      expect(screen.queryByLabelText(/历史时点日期/)).not.toBeInTheDocument();
      expect(screen.queryByLabelText(/按虚拟案例情境分析/)).not.toBeInTheDocument();
      // 不清除现有回答，不跳转页面，不产生错误提示
      expect(screen.getByText("Existing answer must stay visible.")).toBeInTheDocument();
      expect(screen.getByRole("heading", { name: "向知识 Wiki 提问" })).toBeInTheDocument();
      expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    }

    // 等待可能的异步提交，确认示例点击不会自动提交或发起请求
    await new Promise((resolve) => setTimeout(resolve, 25));
    expect(askQuestion).not.toHaveBeenCalled();
    expect(fetchSpy).not.toHaveBeenCalled();
    expect(textarea.value).toBe(EXAMPLE_QUESTIONS[EXAMPLE_QUESTIONS.length - 1].question);
    fetchSpy.mockRestore();
  });

  it("点“对比提问”会填入示例题并把检索模式切到对比，不自动提交", async () => {
    const askQuestion = vi.fn();
    const client = makeMockClient({ askQuestion });
    const user = userEvent.setup();
    render(<App apiClient={client} />);

    const textarea = screen.getByLabelText(/问题或虚拟案例情境/) as HTMLTextAreaElement;
    const modeSelect = screen.getByLabelText(/检索模式/) as HTMLSelectElement;
    expect(modeSelect.value).toBe("wiki_ssot");

    const compareButtons = screen.getAllByTestId("example-compare-btn");
    expect(compareButtons).toHaveLength(EXAMPLE_QUESTIONS.length);
    await user.click(compareButtons[1]);

    expect(textarea.value).toBe(EXAMPLE_QUESTIONS[1].question);
    expect(modeSelect.value).toBe("compare");
    expect(askQuestion).not.toHaveBeenCalled();

    // 普通示例按钮仍只填入题目，不改变检索模式
    await user.click(screen.getAllByTestId("example-question-btn")[0]);
    expect(textarea.value).toBe(EXAMPLE_QUESTIONS[0].question);
    expect(modeSelect.value).toBe("compare");
  });

  it("示例问题支持键盘操作且不提交表单", async () => {
    const askQuestion = vi.fn();
    const client = makeMockClient({ askQuestion });
    const fetchSpy = vi.spyOn(globalThis, "fetch");
    const user = userEvent.setup();
    render(<App apiClient={client} />);

    const textarea = screen.getByLabelText(/问题或虚拟案例情境/) as HTMLTextAreaElement;
    const buttons = screen.getAllByTestId("example-question-btn");

    buttons[0].focus();
    expect(buttons[0]).toHaveFocus();
    await user.keyboard("{Enter}");
    expect(textarea.value).toBe(EXAMPLE_QUESTIONS[0].question);

    buttons[1].focus();
    expect(buttons[1]).toHaveFocus();
    await user.keyboard(" ");
    expect(textarea.value).toBe(EXAMPLE_QUESTIONS[1].question);

    await new Promise((resolve) => setTimeout(resolve, 25));
    expect(askQuestion).not.toHaveBeenCalled();
    expect(fetchSpy).not.toHaveBeenCalled();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    fetchSpy.mockRestore();
  });

  it("在 compare 模式下并排渲染 Wiki-as-SSOT 与向量 RAG 基线面板", async () => {
    const compareAnswer = normalizeAnswerResponse({
      question: "Compare deadlines",
      mode: "wiki",
      status: "answered",
      answer: "Wiki found 15 working days.",
      claims: [
        {
          claim_id: "C1",
          statement: "15 working days",
          confidence: "supported",
          validity_status: "effective",
          evidence: [
            {
              source_id: "src-1",
              regulation_name: "Sample Law",
              provision_number: "Art 10",
              excerpt: "15 working days",
              validity_status: "effective",
            },
          ],
        },
      ],
      baseline_comparison: {
        question: "Compare deadlines",
        mode: "vector_baseline",
        status: "insufficient_evidence",
        answer: "Insufficient evidence in raw chunks.",
        claims: [],
      },
    });

    const askQuestion = vi.fn().mockResolvedValue(compareAnswer);
    const client = makeMockClient({ askQuestion });
    const user = userEvent.setup();
    render(<App apiClient={client} />);

    await user.selectOptions(screen.getByLabelText(/检索模式/), "compare");
    await user.type(screen.getByLabelText(/问题或虚拟案例情境/), "Compare deadlines");
    await user.click(screen.getByRole("button", { name: /提交问题/ }));

    await waitFor(() => {
      expect(screen.getByText("Wiki 单一事实来源回答")).toBeInTheDocument();
      expect(screen.getByText("向量 RAG 基线回答")).toBeInTheDocument();
      expect(screen.getByTestId("compare-overview")).toBeInTheDocument();
    });
    expect(screen.getAllByText("Wiki 单一事实来源").length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText("向量 RAG 基线").length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText("证据不足").length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText("效力未经核实").length).toBeGreaterThanOrEqual(1);
  });

  it("对比总览并排展示结果状态、关键要点、依据来源、检索路径与差异要点", async () => {
    const compareAnswer = normalizeAnswerResponse({
      question:
        "整理培训材料时翻出一张旧告知书，上面印着“3日内提出听证”；新样张改成了“5日”。现在该按哪版讲？",
      mode: "wiki",
      approach: "wiki_ssot",
      status: "answered",
      validity_notice: "current_effective",
      answer:
        "应按现行五日规定讲；旧三日规定属于已被取代的版本。应注明五日从行政机关告知后计算。",
      claims: [
        {
          claim_id: "C1",
          statement: "行政处罚听证应按现行《行政处罚法》第六十四条讲：当事人须在行政机关告知后五日内提出。",
          confidence: "supported",
          validity_status: "effective",
          evidence: [
            {
              source_id: "src_bb7696e614c3",
              regulation_name: "中华人民共和国行政处罚法",
              provision_number: "第六十四条",
              wiki_page: "sources/src_bb7696e614c3",
              excerpt: "当事人要求听证的，应当在行政机关告知后五日内提出",
              validity_status: "effective",
            },
          ],
        },
        {
          claim_id: "C2",
          statement: "旧《行政处罚法》第四十二条规定告知后三日内提出，证据标注该版本已被取代。",
          confidence: "supported",
          validity_status: "amended",
          evidence: [
            {
              source_id: "src_78885e107bb3",
              regulation_name: "中华人民共和国行政处罚法",
              provision_number: "第四十二条",
              wiki_page: "concepts/concep-f7869042d5",
              excerpt: "当事人要求听证的，应当在行政机关告知后三日内提出",
              validity_status: "amended",
            },
          ],
        },
      ],
      retrieval_trace: {
        strategy: "graph+hybrid",
        channels_attempted: ["graph", "hybrid"],
        wiki_pages_used: ["sources/src_bb7696e614c3", "concepts/concep-f7869042d5"],
        chunk_count: 8,
      },
      baseline_comparison: {
        question: "Compare hearing deadline",
        mode: "vector_baseline",
        status: "insufficient_evidence",
        validity_notice: "insufficient_evidence",
        answer: "从活动索引中检索到的证据不足；无法给出确定的法律结论。",
        notices: [
          {
            kind: "unsupported_claim",
            message: "部分模型断言未被有效的检索证据支撑（C2），已标记为不受支持。",
          },
          { kind: "insufficient_evidence", message: "模型报告检索到的证据不足以回答。" },
        ],
        claims: [
          {
            claim_id: "C1",
            statement: "应讲授现行《行政许可法》第四十七条：申请人可在被告知听证权利之日起五日内申请听证。",
            confidence: "supported",
            validity_status: "effective",
            evidence: [
              {
                source_id: "src_ce59b6f49a9e",
                regulation_name: "中华人民共和国行政许可法",
                provision_number: "第四十七条",
                wiki_page: "sources/src_ce59b6f49a9e",
                excerpt: "申请人、利害关系人在被告知听证权利之日起五日内提出听证申请的",
                validity_status: "effective",
              },
            ],
          },
          {
            claim_id: "C2",
            statement: "所提供的旧条文记录为已修订，且摘录也规定五日；未提供旧版曾规定三日的证据。",
            confidence: "insufficient_evidence",
            evidence: [],
          },
          {
            claim_id: "C3",
            statement: "场景称申请公开整个行政执法案卷，且案卷同时含有执法材料和可能可公开部分。",
            section: "key_facts",
            confidence: "insufficient_evidence",
            requires_verification: true,
            evidence: [],
          },
        ],
        retrieval_trace: {
          strategy: "vector_baseline",
          channels_attempted: ["vector_baseline"],
          wiki_pages_used: ["sources/src_ce59b6f49a9e", "sources/src_2af4439512c5"],
          chunk_count: 8,
        },
      },
    });

    const askQuestion = vi.fn().mockResolvedValue(compareAnswer);
    const client = makeMockClient({ askQuestion });
    const user = userEvent.setup();
    render(<App apiClient={client} />);

    await user.selectOptions(screen.getByLabelText(/检索模式/), "compare");
    await user.type(screen.getByLabelText(/问题或虚拟案例情境/), "Compare hearing deadline");
    await user.click(screen.getByRole("button", { name: /提交问题/ }));

    const overview = await screen.findByTestId("compare-overview");
    const wikiCol = within(overview).getByTestId("compare-col-wiki");
    const baselineCol = within(overview).getByTestId("compare-col-baseline");
    expect(within(wikiCol).getByText("Wiki 单一事实来源")).toBeInTheDocument();
    expect(within(baselineCol).getByText("向量 RAG 基线")).toBeInTheDocument();

    const wikiPoints = within(overview).getByTestId("compare-points-wiki");
    expect(wikiPoints).toHaveTextContent("第六十四条");
    expect(wikiPoints).toHaveTextContent("第四十二条");
    const baselinePoints = within(overview).getByTestId("compare-points-baseline");
    expect(baselinePoints).toHaveTextContent("未受支持");
    expect(baselinePoints).toHaveTextContent("题设前提");
    expect(baselinePoints).toHaveTextContent("场景称申请公开整个行政执法案卷");

    const wikiCitations = within(overview).getByTestId("compare-citations-wiki");
    expect(wikiCitations).toHaveTextContent("《中华人民共和国行政处罚法》第六十四条");
    expect(wikiCitations).toHaveTextContent("《中华人民共和国行政处罚法》第四十二条");
    const baselineCitations = within(overview).getByTestId("compare-citations-baseline");
    expect(baselineCitations).toHaveTextContent("《中华人民共和国行政许可法》第四十七条");

    const wikiRetrieval = within(overview).getByTestId("compare-retrieval-wiki");
    expect(wikiRetrieval).toHaveTextContent("graph → hybrid");
    expect(wikiRetrieval).toHaveTextContent("concepts/concep-f7869042d5");
    const baselineRetrieval = within(overview).getByTestId("compare-retrieval-baseline");
    expect(baselineRetrieval).toHaveTextContent("vector_baseline");
    expect(baselineRetrieval).toHaveTextContent("sources/src_ce59b6f49a9e");
    expect(baselineRetrieval).toHaveTextContent("题设前提 1");

    const differences = within(overview).getByTestId("compare-differences");
    const diffItems = within(differences).getAllByTestId("compare-diff-item");
    expect(diffItems.length).toBeGreaterThanOrEqual(3);
    expect(differences).toHaveTextContent("结果状态不同：Wiki 为「有证据支持」，向量基线为「证据不足」");
    expect(differences).toHaveTextContent("引用法规不同");
    expect(differences).toHaveTextContent("命中页面不同");
    expect(differences).toHaveTextContent("concepts/concep-f7869042d5");
  });

  it("在回答底部列出命中的 Wiki 页面", () => {
    const answer = normalizeAnswerResponse({
      question: "许可听证要提前几天通知？",
      mode: "wiki",
      status: "answered",
      answer: "应提前七日通知。",
      claims: [],
      retrieval_trace: {
        channels_used: ["concept_pages", "graph", "hybrid"],
        wiki_pages_used: [
          "wiki/concepts/concep-a.md",
          "wiki/procedures/procedur-b.md",
        ],
      },
    });

    render(<AnswerView answer={answer} />);

    const wikiPages = screen.getByTestId("wiki-pages-used");
    expect(wikiPages).toHaveTextContent("命中的 Wiki 页面");
    expect(wikiPages).toHaveTextContent("wiki/concepts/concep-a.md");
    expect(wikiPages).toHaveTextContent("wiki/procedures/procedur-b.md");
  });

  it("导入效力状态默认为未知，上传后重置，并展示待索引警告", async () => {
    const pendingJob: ImportJobRecord = {
      job_id: "imp-pending-1",
      source_id: "src_pending1",
      filename: "local-rule.txt",
      status: "parsed",
      parse_status: "ok",
      ocr_status: "not_needed",
      index_status: "pending",
      chunk_count: 4,
      wiki_page: "wiki/sources/src_pending1.md",
      warnings: [
        "Auto-commit/auto-sync skipped because pre-existing uncommitted edits touch generated paths.",
      ],
      can_retry: false,
    };

    const uploadFile = vi.fn().mockResolvedValue(pendingJob);
    const client = makeMockClient({
      listImports: vi.fn().mockResolvedValue([]),
      uploadFile,
    });

    const user = userEvent.setup();
    render(<App apiClient={client} />);

    await user.click(screen.getByRole("button", { name: /导入资料/ }));

    const validitySelect = screen.getByLabelText(/效力状态/) as HTMLSelectElement;
    expect(validitySelect.value).toBe("unknown");

    await user.selectOptions(validitySelect, "effective");
    expect(validitySelect.value).toBe("effective");

    const fileInput = screen.getByLabelText(/来源文档/);
    const txtFile = new File(["Article 1 text"], "local-rule.txt", { type: "text/plain" });
    await user.upload(fileInput, txtFile);
    await user.click(screen.getByRole("button", { name: /导入文件/ }));

    await waitFor(() => {
      expect(screen.getByTestId("import-result")).toBeInTheDocument();
    });

    // 上传成功后，效力状态重置为未知（不会停留在 "effective"）
    expect(validitySelect.value).toBe("unknown");

    // 待索引导入必须渲染警告横幅并保留后端警告
    const resultBanner = screen.getByTestId("import-result");
    expect(resultBanner).toHaveClass("alert-warn");
    expect(resultBanner).toHaveTextContent("已导入 local-rule.txt（等待索引）：");
    expect(screen.getByTestId("import-warnings")).toHaveTextContent(
      "Auto-commit/auto-sync skipped because pre-existing uncommitted edits touch generated paths.",
    );
  });

  it("准确渲染历史版本与已废止/无证据结论徽标", () => {
    const answer = normalizeAnswerResponse({
      question: "What was the rule on 2020-06-01?",
      mode: "wiki",
      as_of_date: "2020-06-01",
      validity_notice: "historical_as_of_2020-06-01",
      status: "answered_with_caveats",
      answer: "Historical provision applied on 2020-06-01; one claim lacks evidence.",
      claims: [
        {
          claim_id: "C1",
          statement: "Provision was not in force on 2020-06-01.",
          confidence: "supported",
          validity_status: "repealed",
          evidence: [
            {
              source_id: "src-old",
              regulation_name: "Old Regulation",
              provision_number: "Article 1",
              excerpt: "Original text.",
              validity: {
                status: "repealed",
                determination: "not_in_force",
                effective_from: "2015-01-01",
                effective_to: "2019-01-01",
              },
            },
          ],
        },
        {
          claim_id: "C2",
          statement: "Unbacked extra assertion.",
          supported: true,
          confidence: "supported",
          validity_status: "effective",
          evidence: [],
        },
      ],
    });

    render(<AnswerView answer={answer} />);

    expect(screen.getByText("历史时点：2020-06-01")).toHaveClass("chip-warn");
    expect(screen.queryByText(/^现行有效/)).not.toBeInTheDocument();
    expect(screen.queryByText(/Evidenced \(0\)/i)).not.toBeInTheDocument();

    const claimCards = screen.getAllByTestId("answer-claim");
    expect(claimCards).toHaveLength(2);

    const firstClaim = within(claimCards[0]);
    expect(firstClaim.getByText("非现行有效（1）")).toHaveClass("chip-danger");
    expect(firstClaim.getByText("效力：已废止")).toHaveClass("chip-danger");
    expect(firstClaim.getByText("效力判定：非现行有效")).toHaveClass("chip-danger");
    expect(firstClaim.getByText("效力状态：已废止")).toHaveClass("chip-danger");

    const secondClaim = within(claimCards[1]);
    expect(secondClaim.getByText("无证据支持 / 存在缺口")).toHaveClass("chip-danger");
    expect(secondClaim.queryByText(/Validity:/i)).not.toBeInTheDocument();
  });

  it("在清单重新加载后保留上传警告，对冷加载的待处理/进行中任务给出警告，并在出错时清除陈旧横幅", async () => {
    const uploadedPendingJob: ImportJobRecord = {
      job_id: "imp-20261218014316-2e5dcb",
      source_id: "src_50eca83b0352",
      filename: "reg1.txt",
      status: "parsed",
      parse_status: "ok",
      ocr_status: "not_needed",
      index_status: "pending",
      chunk_count: 4,
      wiki_page: "wiki/sources/src_50eca83b0352.md",
      warnings: [
        "Auto-commit/auto-sync skipped because pre-existing uncommitted edits touch generated paths: data/manifests/imports.json",
      ],
      can_retry: false,
    };

    // 匹配真实 GET /api/imports 载荷：持久化的 ImportJob 会省略临时警告
    const coldManifestJobs: ImportJobRecord[] = [
      {
        job_id: "imp-20261218014316-2e5dcb",
        source_id: "src_50eca83b0352",
        filename: "reg1.txt",
        status: "parsed",
        parse_status: "ok",
        ocr_status: "not_needed",
        index_status: "pending",
        chunk_count: 4,
        wiki_page: "wiki/sources/src_50eca83b0352.md",
        warnings: [],
        can_retry: false,
      },
      {
        job_id: "imp-in-progress-1",
        source_id: "src_busy",
        filename: "compiling-doc.docx",
        status: "compiling",
        parse_status: "ok",
        ocr_status: "not_needed",
        index_status: "pending",
        chunk_count: 10,
        warnings: [],
        can_retry: false,
      },
    ];

    const listImports = vi
      .fn()
      .mockResolvedValueOnce([coldManifestJobs[1]])
      .mockResolvedValueOnce(coldManifestJobs);
    const uploadFile = vi
      .fn()
      .mockResolvedValueOnce(uploadedPendingJob)
      .mockRejectedValueOnce(new Error("HTTP 500 internal error"));

    const client = makeMockClient({ listImports, uploadFile });
    const user = userEvent.setup();
    render(<App apiClient={client} />);

    await user.click(screen.getByRole("button", { name: /导入资料/ }));
    await waitFor(() => {
      expect(screen.getByText("compiling-doc.docx")).toBeInTheDocument();
    });
    // 冷加载的进行中任务必须在清单表中显示明确警告
    expect(screen.getByText(/导入仍在进行中/)).toBeInTheDocument();

    const fileInput = screen.getByLabelText(/来源文档/);
    const f1 = new File(["Article 1 text"], "reg1.txt", { type: "text/plain" });
    await user.upload(fileInput, f1);
    await user.click(screen.getByRole("button", { name: /导入文件/ }));

    await waitFor(() => {
      expect(screen.getByTestId("import-warnings")).toHaveTextContent(
        "pre-existing uncommitted edits touch generated paths",
      );
    });

    // 通过 GET /api/imports 重新加载清单（会省略警告）时必须保留会话警告
    await user.click(screen.getByRole("button", { name: /重新加载清单/ }));
    await waitFor(() => {
      expect(listImports).toHaveBeenCalledTimes(2);
    });
    expect(screen.getAllByText(/pre-existing uncommitted edits touch generated paths/).length).toBeGreaterThanOrEqual(2);

    // 后续上传抛出异常时必须清除上一次陈旧的导入结果横幅
    const f2 = new File(["Article 2 text"], "reg2.txt", { type: "text/plain" });
    await user.upload(fileInput, f2);
    await user.click(screen.getByRole("button", { name: /导入文件/ }));
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent("HTTP 500 internal error");
    });
    expect(screen.queryByTestId("import-result")).not.toBeInTheDocument();
  });

  it("渲染真实 api_adapter 的历史 unknown_validity、历史错误与非实质证据载荷，不误标状态", () => {
    // 1. 真实 api_adapter 载荷：带 unknown_validity 的历史查询
    const histUnknown = normalizeAnswerResponse({
      question: "示例地方通知在2020-06-01是否有效？",
      mode: "wiki",
      as_of_date: "2020-06-01",
      answer: "未记录生效日期，无法确认2020-06-01效力。",
      status: "answered_with_caveats",
      validity_notice: "unknown_validity",
      uncertainty_flags: ["historical_query", "unknown_validity"],
      notices: [
        {
          kind: "historical_query",
          message: "Validity was evaluated as of 2020-06-01 (historical date requested).",
          evidence_ids: [],
          claim_ids: [],
        },
        {
          kind: "unknown_validity",
          message: "Validity of 地方补充通知 could not be confirmed for 2020-06-01.",
          evidence_ids: [],
          claim_ids: [],
        },
      ],
      claims: [
        {
          claim_id: "C1",
          statement: "地方通知要求补充电子申报表。",
          confidence: "unknown_validity",
          validity_status: "unknown",
          evidence: [
            {
              source_id: "src-unk",
              regulation_name: "地方补充通知",
              provision_number: "第一条",
              excerpt: "第一条 申请人需补充电子申报表。",
              validity_status: "unknown",
            },
          ],
          section: "general",
          requires_verification: false,
        },
      ],
    });
    const { rerender } = render(<AnswerView answer={histUnknown} />);
    expect(screen.getByText("历史时点：2020-06-01")).toHaveClass("chip-warn");
    expect(screen.getByText("效力未知")).toHaveClass("chip-warn");
    expect(screen.getByText("效力未知（1）")).toHaveClass("chip-warn");
    expect(screen.queryByText(/^现行有效/)).not.toBeInTheDocument();
    expect(screen.queryByText(/^有证据支持$/)).not.toBeInTheDocument();

    // 2. 真实 api_adapter 载荷：非实质性的 Wiki 上下文证据（confidence=insufficient_evidence）
    const nonSubstantive = normalizeAnswerResponse({
      question: "审批时限是多少？",
      mode: "wiki",
      as_of_date: null,
      answer: "Insufficient evidence was retrieved from the active index; no certain legal conclusion can be provided.",
      status: "insufficient_evidence",
      validity_notice: "insufficient_evidence",
      uncertainty_flags: ["unsupported_claim", "insufficient_evidence"],
      notices: [
        {
          kind: "unsupported_claim",
          message: "C1 is backed only by non-substantive context.",
          evidence_ids: [],
          claim_ids: ["C1"],
        },
      ],
      claims: [
        {
          claim_id: "C1",
          statement: "无直接法条位置的百科概述声明。",
          confidence: "insufficient_evidence",
          validity_status: "effective",
          evidence: [
            {
              source_id: null,
              regulation_name: "概念页概述",
              provision_number: null,
              official_url: null,
              wiki_page: "wiki/concepts/licensing.md",
              location: "wiki/concepts/licensing.md",
              excerpt: "概括性说明，无具体条文定位。",
              validity_status: "effective",
            },
          ],
          section: "general",
          requires_verification: false,
        },
      ],
    });
    rerender(<AnswerView answer={nonSubstantive} />);
    expect(screen.getByText("证据不足")).toHaveClass("chip-warn");
    expect(screen.getByText("效力未经核实")).toHaveClass("chip-warn");
    expect(screen.getByText("无证据支持 / 存在缺口")).toHaveClass("chip-danger");
    expect(screen.queryByText(/^现行有效/)).not.toBeInTheDocument();
    expect(screen.queryByText(/效力：现行有效/)).not.toBeInTheDocument();
    expect(screen.getByText(/不能为该结论提供可追溯的一手来源支持/)).toBeInTheDocument();

    // 3. 真实 api_adapter 载荷：模型调用失败的历史查询
    const histError = normalizeAnswerResponse({
      question: "示例申请期限是多久？",
      mode: "wiki",
      as_of_date: "2020-06-01",
      answer: "The answer could not be generated because the model call or output failed.",
      status: "error",
      validity_notice: "historical_as_of_2020-06-01",
      uncertainty_flags: ["historical_query"],
      notices: [
        {
          kind: "historical_query",
          message: "Validity was evaluated as of 2020-06-01 (historical date requested).",
          evidence_ids: [],
          claim_ids: [],
        },
      ],
      claims: [],
      error: "LLM endpoint timed out",
    });
    rerender(<AnswerView answer={histError} />);
    expect(screen.getByText("错误")).toHaveClass("chip-danger");
    expect(screen.getByText("历史时点：2020-06-01")).toHaveClass("chip-danger");
    expect(screen.queryByText(/^现行有效/)).not.toBeInTheDocument();

    // 4. 引用已废止法规的当前查询绝不能显示“现行有效”或“有证据支持”
    const currentRepealed = normalizeAnswerResponse({
      question: "现行规定期限是多少？",
      mode: "wiki",
      as_of_date: null,
      status: "answered",
      validity_notice: "current_effective",
      answer: "旧条例规定十五日。",
      claims: [
        {
          claim_id: "C1",
          statement: "旧条例第一条规定十五日。",
          confidence: "supported",
          validity_status: "repealed",
          evidence: [
            {
              source_id: "src-old",
              regulation_name: "已废止条例",
              provision_number: "第一条",
              excerpt: "第一条 应当在十五日内提出。",
              validity_status: "repealed",
            },
          ],
        },
      ],
    });
    rerender(<AnswerView answer={currentRepealed} />);
    expect(screen.getByText("已回答（含注意事项）")).toHaveClass("chip-warn");
    expect(screen.getByText("包含非现行有效依据")).toHaveClass("chip-danger");
    expect(screen.getByText("非现行有效（1）")).toHaveClass("chip-danger");
    expect(screen.queryByText(/^现行有效/)).not.toBeInTheDocument();
    expect(screen.queryByText(/^有证据支持$/)).not.toBeInTheDocument();
  });

  it("核对已解析/待索引来源与未入索引来源在实时 active_index.source_ids 中的成员关系，同步后清除陈旧警告并保留真实警告", async () => {
    const liveMemberJob: ImportJobRecord = {
      job_id: "imp-live-86",
      source_id: "src_live_001",
      filename: "national-law-001.pdf",
      status: "parsed",
      parse_status: "ok",
      ocr_status: "not_needed",
      index_status: "pending",
      chunk_count: 14,
      wiki_page: "wiki/sources/src_live_001.md",
      warnings: [],
      can_retry: false,
    };

    const unindexedNewJob: ImportJobRecord = {
      job_id: "imp-new-unindexed",
      source_id: "src_new_unindexed",
      filename: "fresh-notice.txt",
      status: "parsed",
      parse_status: "ok",
      ocr_status: "not_needed",
      index_status: "pending",
      chunk_count: 3,
      wiki_page: "wiki/sources/src_new_unindexed.md",
      warnings: [],
      can_retry: false,
    };

    const staleClaimedIndexedNotInActive: ImportJobRecord = {
      job_id: "imp-stale-claimed",
      source_id: "src_evicted_002",
      filename: "evicted-policy.md",
      status: "indexed",
      parse_status: "ok",
      ocr_status: "not_needed",
      index_status: "succeeded",
      chunk_count: 6,
      wiki_page: "wiki/sources/src_evicted_002.md",
      warnings: [],
      can_retry: false,
    };

    const uploadedPendingWithMixedWarnings: ImportJobRecord = {
      job_id: "imp-upload-sync",
      source_id: "src_uploaded_sync",
      filename: "shaanxi-rule.txt",
      status: "parsed",
      parse_status: "ok",
      ocr_status: "not_needed",
      index_status: "pending",
      chunk_count: 5,
      wiki_page: "wiki/sources/src_uploaded_sync.md",
      warnings: [
        "Auto-commit/auto-sync skipped because pre-existing uncommitted edits touch generated paths: data/manifests/imports.json",
        "Kept stale generated page wiki/concepts/old.md because it still linked from wiki/concepts/overview.md",
      ],
      can_retry: false,
    };

    const initialStatus: SystemStatus = {
      service_status: "ok",
      reachable: true,
      active_index: {
        index_version: "idx-live-86",
        wiki_revision: "rev-live-86",
        source_ids: ["src_live_001"],
      },
      sync: { status: "succeeded", active_revision: "rev-live-86", target_revision: "rev-live-86" },
      sync_history: [],
      config_warnings: [],
    };

    const syncedStatus: SystemStatus = {
      ...initialStatus,
      active_index: {
        index_version: "idx-live-87",
        wiki_revision: "rev-live-87",
        source_ids: ["src_live_001", "src_uploaded_sync"],
      },
      sync: { status: "succeeded", active_revision: "rev-live-87", target_revision: "rev-live-87" },
    };

    const getStatus = vi
      .fn()
      .mockResolvedValueOnce(initialStatus)
      .mockResolvedValueOnce(initialStatus)
      .mockResolvedValueOnce(initialStatus)
      .mockResolvedValue(syncedStatus);

    const listImports = vi
      .fn()
      .mockResolvedValueOnce([liveMemberJob, unindexedNewJob, staleClaimedIndexedNotInActive])
      .mockResolvedValue([
        { ...uploadedPendingWithMixedWarnings, warnings: [] },
        liveMemberJob,
        unindexedNewJob,
        staleClaimedIndexedNotInActive,
      ]);

    const uploadFile = vi.fn().mockResolvedValue(uploadedPendingWithMixedWarnings);
    const client = makeMockClient({ getStatus, listImports, uploadFile });
    const user = userEvent.setup();
    render(<App apiClient={client} />);

    await user.click(screen.getByRole("button", { name: /导入资料/ }));
    await waitFor(() => {
      expect(screen.getByText("national-law-001.pdf")).toBeInTheDocument();
    });

    // 1. 属于实时 active_index.source_ids 且已解析/待索引的来源显示已索引 + chip-ok，且无警告
    const liveRow = screen.getByText("national-law-001.pdf").closest("tr")!;
    const liveCells = within(liveRow).getAllByRole("cell");
    expect(within(liveCells[1]).getByText("已解析")).toHaveClass("chip-ok");
    expect(within(liveCells[3]).getByText("已索引")).toHaveClass("chip-ok");
    expect(liveCells[4]).not.toHaveTextContent(/not yet indexed|unavailable/i);

    // 2. 未入索引的新来源显示待处理 + chip-warn + 明确警告
    const unindexedRow = screen.getByText("fresh-notice.txt").closest("tr")!;
    const unindexedCells = within(unindexedRow).getAllByRole("cell");
    expect(within(unindexedCells[1]).getByText("已解析")).toHaveClass("chip-warn");
    expect(within(unindexedCells[3]).getByText("待处理")).toHaveClass("chip-warn");
    expect(unindexedCells[4]).toHaveTextContent(/尚未进入活动搜索索引/);

    // 3. 声称已索引/成功但不在 active_index.source_ids 中的陈旧任务显示待处理（而非成功）
    const evictedRow = screen.getByText("evicted-policy.md").closest("tr")!;
    const evictedCells = within(evictedRow).getAllByRole("cell");
    expect(within(evictedCells[1]).getByText("已索引")).toHaveClass("chip-warn");
    expect(within(evictedCells[3]).getByText("待处理")).toHaveClass("chip-warn");
    expect(within(evictedCells[3]).queryByText("成功")).not.toBeInTheDocument();
    expect(evictedCells[4]).toHaveTextContent(/尚未进入活动搜索索引/);

    // 4. 上传未入索引文件，同时带有陈旧索引警告和真实编译器警告
    const fileInput = screen.getByLabelText(/来源文档/);
    await user.upload(fileInput, new File(["Article 1"], "shaanxi-rule.txt", { type: "text/plain" }));
    await user.click(screen.getByRole("button", { name: /导入文件/ }));

    await waitFor(() => {
      expect(screen.getByTestId("import-result")).toHaveTextContent("已导入 shaanxi-rule.txt（等待索引）：");
    });
    expect(screen.getByTestId("import-warnings")).toHaveTextContent(/Auto-commit\/auto-sync skipped/i);
    expect(screen.getByTestId("import-warnings")).toHaveTextContent(/Kept stale generated page/i);

    // 5. 来源进入 active_index.source_ids 后刷新清单与状态，陈旧索引警告被清除，真实警告保留
    await user.click(screen.getByRole("button", { name: /重新加载清单/ }));
    await waitFor(() => {
      expect(screen.getByTestId("import-result")).toHaveTextContent("已导入 shaanxi-rule.txt（含警告）：");
    });
    expect(screen.getByTestId("import-result")).toHaveClass("alert-warn");
    expect(screen.getByTestId("import-result")).toHaveTextContent("索引：已索引。");
    expect(screen.getByTestId("import-warnings")).not.toHaveTextContent(/Auto-commit\/auto-sync skipped/i);
    expect(screen.getByTestId("import-warnings")).toHaveTextContent(/Kept stale generated page/i);

    const syncedRow = screen.getByText("shaanxi-rule.txt").closest("tr")!;
    const syncedCells = within(syncedRow).getAllByRole("cell");
    expect(within(syncedCells[1]).getByText("已解析")).toHaveClass("chip-warn");
    expect(within(syncedCells[3]).getByText("已索引")).toHaveClass("chip-ok");
    expect(syncedCells[4]).not.toHaveTextContent(/Auto-commit\/auto-sync skipped/i);
    expect(syncedCells[4]).toHaveTextContent(/Kept stale generated page/i);
  });

  it("后端状态离线时，历史 succeeded 任务渲染为未知并带警告（绝不显示成功）", async () => {
    const historicalSucceededJob: ImportJobRecord = {
      job_id: "imp-hist-ok",
      source_id: "src_hist_001",
      filename: "historical-indexed.pdf",
      status: "indexed",
      parse_status: "ok",
      ocr_status: "not_needed",
      index_status: "succeeded",
      chunk_count: 11,
      wiki_page: "wiki/sources/src_hist_001.md",
      warnings: [],
      can_retry: false,
    };

    const offlineStatus: SystemStatus = {
      service_status: "offline",
      reachable: false,
      active_index: {},
      sync: { status: "unknown" },
      sync_history: [],
      config_warnings: [],
      connection_error: "Unable to reach backend",
    };

    const client = makeMockClient({
      getStatus: vi.fn().mockResolvedValue(offlineStatus),
      listImports: vi.fn().mockResolvedValue([historicalSucceededJob]),
      uploadFile: vi.fn().mockResolvedValue(historicalSucceededJob),
    });

    const user = userEvent.setup();
    render(<App apiClient={client} />);

    await user.click(screen.getByRole("button", { name: /导入资料/ }));
    await waitFor(() => {
      expect(screen.getByText("historical-indexed.pdf")).toBeInTheDocument();
    });

    expect(screen.getByTestId("import-status-unreachable")).toHaveTextContent(
      /活动索引状态不可用/,
    );

    const row = screen.getByText("historical-indexed.pdf").closest("tr")!;
    const cells = within(row).getAllByRole("cell");
    expect(within(cells[1]).getByText("已索引")).toHaveClass("chip-warn");
    expect(within(cells[3]).getByText("未知")).toHaveClass("chip-warn");
    expect(within(cells[3]).queryByText("成功")).not.toBeInTheDocument();
    expect(cells[4]).toHaveTextContent(/活动索引状态不可用，暂时无法确认/);

    // 即使直接传入陈旧的 activeIndex.source_ids 且 statusReachable=false，仍必须显示未知
    const { container } = render(
      <ImportPanel
        imports={[historicalSucceededJob]}
        loadingImports={false}
        importsError={null}
        activeIndex={{
          index_version: "idx-stale",
          wiki_revision: "rev-stale",
          source_ids: ["src_hist_001"],
        }}
        statusReachable={false}
        onUpload={vi.fn()}
        onRetryImport={vi.fn()}
        onRefreshImports={vi.fn()}
      />,
    );
    const directRow = within(container).getByText("historical-indexed.pdf").closest("tr")!;
    const directCells = within(directRow).getAllByRole("cell");
    expect(within(directCells[1]).getByText("已索引")).toHaveClass("chip-warn");
    expect(within(directCells[3]).getByText("未知")).toHaveClass("chip-warn");
    expect(within(directCells[3]).queryByText("成功")).not.toBeInTheDocument();
    expect(within(directCells[3]).queryByText("已索引")).not.toBeInTheDocument();
    expect(directCells[4]).toHaveTextContent(/活动索引状态不可用/);
  });

  it("active_index.source_ids 存在但缺少 source_id 时，渲染为未知并带警告（绝不显示待处理或成功）", async () => {
    const missingSourcePending: ImportJobRecord = {
      job_id: "imp-missing-sid-pending",
      source_id: null,
      filename: "orphan-pending.txt",
      status: "parsed",
      parse_status: "ok",
      ocr_status: "not_needed",
      index_status: "pending",
      chunk_count: 2,
      warnings: [],
      can_retry: false,
    };

    const missingSourceSucceeded: ImportJobRecord = {
      job_id: "imp-missing-sid-ok",
      source_id: "   ",
      filename: "orphan-succeeded.pdf",
      status: "indexed",
      parse_status: "ok",
      ocr_status: "not_needed",
      index_status: "succeeded",
      chunk_count: 4,
      warnings: [],
      can_retry: false,
    };

    const onUpload = vi.fn().mockResolvedValue(missingSourcePending);
    const user = userEvent.setup();

    render(
      <ImportPanel
        imports={[missingSourcePending, missingSourceSucceeded]}
        loadingImports={false}
        importsError={null}
        activeIndex={{
          index_version: "idx-10",
          wiki_revision: "rev-10",
          source_ids: ["src_live_001"],
        }}
        statusReachable={true}
        onUpload={onUpload}
        onRetryImport={vi.fn()}
        onRefreshImports={vi.fn()}
      />,
    );

    const pendingRow = screen.getByText("orphan-pending.txt").closest("tr")!;
    const pendingCells = within(pendingRow).getAllByRole("cell");
    expect(within(pendingCells[1]).getByText("已解析")).toHaveClass("chip-warn");
    expect(within(pendingCells[3]).getByText("未知")).toHaveClass("chip-warn");
    expect(within(pendingCells[3]).queryByText("待处理")).not.toBeInTheDocument();
    expect(pendingCells[4]).toHaveTextContent(/缺少来源编号（source_id），暂时无法确认/);

    const succeededRow = screen.getByText("orphan-succeeded.pdf").closest("tr")!;
    const succeededCells = within(succeededRow).getAllByRole("cell");
    expect(within(succeededCells[1]).getByText("已索引")).toHaveClass("chip-warn");
    expect(within(succeededCells[3]).getByText("未知")).toHaveClass("chip-warn");
    expect(within(succeededCells[3]).queryByText("成功")).not.toBeInTheDocument();
    expect(succeededCells[4]).toHaveTextContent(/缺少来源编号（source_id），暂时无法确认/);

    // 缺少 source_id 时，上传结果横幅同样报告未知（而非待处理）
    const fileInput = screen.getByLabelText(/来源文档/);
    await user.upload(fileInput, new File(["Article 1"], "orphan-pending.txt", { type: "text/plain" }));
    await user.click(screen.getByRole("button", { name: /导入文件/ }));
    await waitFor(() => {
      expect(screen.getByTestId("import-result")).toHaveTextContent(
        "已导入 orphan-pending.txt（索引状态未知）：",
      );
    });
    expect(screen.getByTestId("import-result")).toHaveClass("alert-warn");
    expect(screen.getByTestId("import-result")).toHaveTextContent("索引：未知。");
    expect(screen.getByTestId("import-warnings")).toHaveTextContent(/缺少来源编号/);
  });

  it("即使 source_id 已在 active_index.source_ids 中，也在清单行和上传横幅中区分解析/OCR 失败与部分解析", async () => {
    const failedJobInActive: ImportJobRecord = {
      job_id: "imp-hard-fail",
      source_id: "src_hard_fail",
      filename: "corrupt-scan.pdf",
      status: "failed",
      parse_status: "failed",
      ocr_status: "error",
      index_status: "failed",
      error_stage: "ocr",
      error: "OCR engine crashed",
      can_retry: true,
    };

    const parseFailedNonFatalStatus: ImportJobRecord = {
      job_id: "imp-parse-fail-row",
      source_id: "src_parse_fail",
      filename: "broken-ocr.pdf",
      status: "parsed",
      parse_status: "failed",
      ocr_status: "failed",
      index_status: "pending",
      chunk_count: 0,
      warnings: [],
      can_retry: false,
    };

    const partialParseIndexed: ImportJobRecord = {
      job_id: "imp-partial-indexed",
      source_id: "src_partial_indexed",
      filename: "partial-scan.pdf",
      status: "parsed",
      parse_status: "partial",
      ocr_status: "ok",
      index_status: "pending",
      chunk_count: 5,
      wiki_page: "wiki/sources/src_partial_indexed.md",
      warnings: ["auto_compile disabled; source was imported but not compiled"],
      can_retry: false,
    };

    const onUpload = vi
      .fn()
      .mockResolvedValueOnce(partialParseIndexed)
      .mockResolvedValueOnce(parseFailedNonFatalStatus);
    const user = userEvent.setup();

    render(
      <ImportPanel
        imports={[failedJobInActive, parseFailedNonFatalStatus, partialParseIndexed]}
        loadingImports={false}
        importsError={null}
        activeIndex={{
          index_version: "idx-parse-test",
          wiki_revision: "rev-parse-test",
          source_ids: ["src_hard_fail", "src_parse_fail", "src_partial_indexed"],
        }}
        statusReachable={true}
        onUpload={onUpload}
        onRetryImport={vi.fn()}
        onRefreshImports={vi.fn()}
      />,
    );

    // 1. 即使 source_id 出现在 active_index.source_ids 中，硬失败任务也绝不会被提升为已索引
    const hardFailRow = screen.getByText("corrupt-scan.pdf").closest("tr")!;
    const hardFailCells = within(hardFailRow).getAllByRole("cell");
    expect(within(hardFailCells[1]).getByText("失败")).toHaveClass("chip-danger");
    expect(within(hardFailCells[3]).getByText("失败")).toHaveClass("chip-danger");
    expect(hardFailCells[4]).toHaveTextContent("OCR engine crashed");
    expect(within(hardFailCells[5]).getByRole("button", { name: "重试" })).toBeInTheDocument();

    // 2. 总体状态未失败但 parse_status=failed 时显示 chip-danger 和解析/OCR 失败警告
    const parseFailRow = screen.getByText("broken-ocr.pdf").closest("tr")!;
    const parseFailCells = within(parseFailRow).getAllByRole("cell");
    expect(within(parseFailCells[1]).getByText("已解析")).toHaveClass("chip-danger");
    expect(within(parseFailCells[3]).getByText("已索引")).toHaveClass("chip-danger");
    expect(parseFailCells[4]).toHaveTextContent(/解析或 OCR 失败/);

    // 3. 位于 active_index.source_ids 的部分解析保持警告（绝不 chip-ok），去除陈旧索引警告并展示部分解析警告
    const partialRow = screen.getByText("partial-scan.pdf").closest("tr")!;
    const partialCells = within(partialRow).getAllByRole("cell");
    expect(within(partialCells[1]).getByText("已解析")).toHaveClass("chip-warn");
    expect(within(partialCells[3]).getByText("已索引")).toHaveClass("chip-warn");
    expect(partialCells[4]).toHaveTextContent(/仅完成部分解析/);
    expect(partialCells[4]).not.toHaveTextContent(/auto_compile disabled/i);

    // 4. 上传横幅反映部分解析（alert-warn）和解析/OCR 失败（alert-error）
    const fileInput = screen.getByLabelText(/来源文档/);
    await user.upload(fileInput, new File(["%PDF"], "partial-scan.pdf", { type: "application/pdf" }));
    await user.click(screen.getByRole("button", { name: /导入文件/ }));
    await waitFor(() => {
      expect(screen.getByTestId("import-result")).toHaveTextContent(
        "已导入 partial-scan.pdf（部分解析）：",
      );
    });
    expect(screen.getByTestId("import-result")).toHaveClass("alert-warn");
    expect(screen.getByTestId("import-warnings")).toHaveTextContent(/仅完成部分解析/);
    expect(screen.getByTestId("import-warnings")).not.toHaveTextContent(/auto_compile disabled/i);

    await user.upload(fileInput, new File(["%PDF"], "broken-ocr.pdf", { type: "application/pdf" }));
    await user.click(screen.getByRole("button", { name: /导入文件/ }));
    await waitFor(() => {
      expect(screen.getByTestId("import-result")).toHaveTextContent(
        "已导入 broken-ocr.pdf，但解析/OCR 失败：",
      );
    });
    expect(screen.getByTestId("import-result")).toHaveClass("alert-error");
    expect(screen.getByTestId("import-warnings")).toHaveTextContent(/解析或 OCR 失败/);
  });

  it("没有活动索引元数据时渲染未知并给出元数据不可用警告", async () => {
    const previousSuccessJob: ImportJobRecord = {
      job_id: "imp-no-meta-ok",
      source_id: "src_no_meta_1",
      filename: "prior-success.pdf",
      status: "indexed",
      parse_status: "ok",
      ocr_status: "not_needed",
      index_status: "succeeded",
      chunk_count: 8,
      wiki_page: "wiki/sources/src_no_meta_1.md",
      warnings: [],
      can_retry: false,
    };

    const pendingJob: ImportJobRecord = {
      job_id: "imp-no-meta-pending",
      source_id: "src_no_meta_2",
      filename: "uninitialized-pending.txt",
      status: "parsed",
      parse_status: "ok",
      ocr_status: "not_needed",
      index_status: "pending",
      chunk_count: 2,
      warnings: [],
      can_retry: false,
    };

    const onUpload = vi.fn().mockResolvedValue(previousSuccessJob);
    const user = userEvent.setup();

    const { rerender } = render(
      <ImportPanel
        imports={[previousSuccessJob, pendingJob]}
        loadingImports={false}
        importsError={null}
        activeIndex={{}}
        statusReachable={true}
        onUpload={onUpload}
        onRetryImport={vi.fn()}
        onRefreshImports={vi.fn()}
      />,
    );

    const prevRow = screen.getByText("prior-success.pdf").closest("tr")!;
    const prevCells = within(prevRow).getAllByRole("cell");
    expect(within(prevCells[1]).getByText("已索引")).toHaveClass("chip-warn");
    expect(within(prevCells[3]).getByText("未知")).toHaveClass("chip-warn");
    expect(within(prevCells[3]).queryByText("成功")).not.toBeInTheDocument();
    expect(prevCells[4]).toHaveTextContent(/活动索引元数据不可用，暂时无法确认/);

    const pendRow = screen.getByText("uninitialized-pending.txt").closest("tr")!;
    const pendCells = within(pendRow).getAllByRole("cell");
    expect(within(pendCells[1]).getByText("已解析")).toHaveClass("chip-warn");
    expect(within(pendCells[3]).getByText("未知")).toHaveClass("chip-warn");
    expect(within(pendCells[3]).queryByText("待处理")).not.toBeInTheDocument();
    expect(pendCells[4]).toHaveTextContent(/活动索引元数据不可用，暂时无法确认/);

    // activeIndex 为空时，上传横幅也显示未知（绝不为 ok/succeeded）
    const fileInput = screen.getByLabelText(/来源文档/);
    await user.upload(fileInput, new File(["%PDF"], "prior-success.pdf", { type: "application/pdf" }));
    await user.click(screen.getByRole("button", { name: /导入文件/ }));
    await waitFor(() => {
      expect(screen.getByTestId("import-result")).toHaveTextContent(
        "已导入 prior-success.pdf（索引状态未知）：",
      );
    });
    expect(screen.getByTestId("import-result")).toHaveClass("alert-warn");
    expect(screen.getByTestId("import-result")).toHaveTextContent("索引：未知。");
    expect(screen.getByTestId("import-warnings")).toHaveTextContent(
      /活动索引元数据不可用/,
    );

    // activeIndex 为 null 时行为相同
    rerender(
      <ImportPanel
        imports={[previousSuccessJob]}
        loadingImports={false}
        importsError={null}
        activeIndex={null}
        statusReachable={true}
        onUpload={onUpload}
        onRetryImport={vi.fn()}
        onRefreshImports={vi.fn()}
      />,
    );
    const nullMetaRow = screen.getByText("prior-success.pdf").closest("tr")!;
    const nullMetaCells = within(nullMetaRow).getAllByRole("cell");
    expect(within(nullMetaCells[3]).getByText("未知")).toHaveClass("chip-warn");
    expect(nullMetaCells[4]).toHaveTextContent(/活动索引元数据不可用/);
  });

  it("显示可见的“知识 Wiki”导航入口，保持问答/导入页签与状态栏完整，并以中文渲染 Wiki 内容", async () => {
    const wikiPages = {
      items: [
        {
          page_id: "src_000f9813ef7e",
          title: "最高人民法院关于审理政府信息公开行政案件适用法律若干问题的解释",
          page_type: "source",
          path: "sources/src_000f9813ef7e.md",
          summary: "最高人民法院司法解释",
          source_id: "src_000f9813ef7e",
        },
      ],
      total: 91,
      index_version: "idx-2026-01",
      wiki_revision: "f3ffb4d999",
    };
    const wikiDetail = {
      page_id: "src_000f9813ef7e",
      title: "最高人民法院关于审理政府信息公开行政案件适用法律若干问题的解释",
      page_type: "source",
      path: "sources/src_000f9813ef7e.md",
      frontmatter: {
        id: "src_000f9813ef7e",
        type: "source",
        title: "最高人民法院关于审理政府信息公开行政案件适用法律若干问题的解释",
        regulation_title: "最高人民法院关于审理政府信息公开行政案件适用法律若干问题的解释",
        issuing_authority: "最高人民法院",
        effective_from: "2025-06-01",
        validity_status: "effective",
        official_url: "https://flk.npc.gov.cn/detail?bbbs=ff80818197ef49f7019806db5eea4016",
      },
      body: "# 标题\n\n第一条　政府信息公开案件受理范围。",
      wikilinks: ["concepts/政府信息公开"],
      claims: [],
      index_version: "idx-2026-01",
      wiki_revision: "f3ffb4d999",
    };
    const listWikiPages = vi.fn().mockResolvedValue(wikiPages);
    const getWikiPage = vi.fn().mockResolvedValue(wikiDetail);
    const client = makeMockClient({ listWikiPages, getWikiPage });
    const user = userEvent.setup();
    render(<App apiClient={client} />);

    // 顶部状态栏保留：索引版本、Wiki 修订、同步状态均可见
    await waitFor(() => {
      expect(screen.getByText("idx-2026-01")).toBeInTheDocument();
    });
    expect(screen.getByText("f3ffb4d999")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /索引就绪/ })).toBeInTheDocument();
    expect(screen.getByRole("banner")).toHaveTextContent("本体驱动知识 Wiki");
    expect(screen.getByRole("banner")).toHaveTextContent("本体驱动的知识库");
    expect(screen.getByRole("banner")).toHaveTextContent("索引");
    expect(screen.getByRole("heading", { name: "向知识 Wiki 提问" })).toBeInTheDocument();

    // 三个原有/新增导航入口均可见，知识库导航清晰可点
    const nav = screen.getByRole("navigation", { name: "工作区视图" });
    const askTab = within(nav).getByRole("button", { name: "问答与证据" });
    const wikiTab = within(nav).getByRole("button", { name: "知识 Wiki" });
    const importTab = within(nav).getByRole("button", { name: "导入资料" });
    const syncTab = within(nav).getByRole("button", { name: /同步与索引/ });
    expect(askTab).toHaveAttribute("aria-pressed", "true");
    expect(wikiTab).toBeVisible();
    expect(importTab).toBeVisible();
    expect(syncTab).toBeVisible();

    // 切到知识库页：列表加载并在中文界面显示
    await user.click(wikiTab);
    await waitFor(() => {
      expect(listWikiPages).toHaveBeenCalledTimes(1);
      expect(screen.getByTestId("wiki-page-list")).toBeInTheDocument();
    });
    expect(wikiTab).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByText("知识 Wiki 页面")).toBeInTheDocument();
    expect(screen.getByTestId("wiki-list-meta")).toHaveTextContent("共 91 页");
    expect(screen.getByText("最高人民法院关于审理政府信息公开行政案件适用法律若干问题的解释")).toBeInTheDocument();
    // 状态栏在知识库页仍保留
    const banner = screen.getByRole("banner");
    expect(within(banner).getByRole("button", { name: /索引就绪/ })).toBeInTheDocument();
    expect(within(banner).getByText("idx-2026-01")).toBeInTheDocument();
    expect(within(banner).getByText("f3ffb4d999")).toBeInTheDocument();

    // 点击条目查看详情
    await user.click(screen.getAllByTestId("wiki-page-item")[0]);
    await waitFor(() => {
      expect(screen.getByTestId("wiki-detail")).toHaveTextContent("元数据");
    });
    expect(getWikiPage).toHaveBeenCalledWith("src_000f9813ef7e");
    expect(screen.getByTestId("wiki-metadata")).toHaveTextContent("最高人民法院");
    expect(screen.getByTestId("wiki-body")).toHaveTextContent("第一条 政府信息公开案件受理范围。");
    expect(screen.getByRole("button", { name: "← 返回列表" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "访问官方来源 ↗" })).toHaveAttribute(
      "href",
      "https://flk.npc.gov.cn/detail?bbbs=ff80818197ef49f7019806db5eea4016",
    );

    // 返回列表后仍可切换回提问与导入页签（导航未被遮挡）
    await user.click(screen.getByTestId("wiki-back"));
    expect(screen.getByTestId("wiki-page-list")).toBeInTheDocument();
    await user.click(askTab);
    expect(screen.getByRole("heading", { name: "向知识 Wiki 提问" })).toBeInTheDocument();
    expect(screen.getByLabelText(/回答岗位侧重点/)).toBeInTheDocument();
    await user.click(importTab);
    expect(screen.getByRole("heading", { name: "导入资料到知识 Wiki" })).toBeInTheDocument();
    expect(screen.queryByTestId("wiki-panel")).not.toBeInTheDocument();
    // 切到同步页时状态横幅/状态栏仍存在
    await user.click(syncTab);
    expect(screen.getByRole("heading", { name: "同步知识 Wiki 索引" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /索引就绪/ })).toBeInTheDocument();
  });

  it("提供“场景本体”导航入口并展示场景驱动本体生成与审核界面", async () => {
    const client = makeMockClient();
    const user = userEvent.setup();
    render(<App apiClient={client} />);

    const nav = screen.getByRole("navigation", { name: "工作区视图" });
    const ontologyTab = within(nav).getByRole("button", { name: "场景本体" });
    expect(ontologyTab).toBeVisible();
    await user.click(ontologyTab);
    expect(ontologyTab).toHaveAttribute("aria-pressed", "true");
    expect(
      screen.getByRole("heading", { name: "场景驱动本体生成" }),
    ).toBeInTheDocument();
    expect(await screen.findByTestId("ontology-no-active")).toHaveTextContent(
      "尚无已批准的场景本体生效",
    );
    expect(screen.getByTestId("ontology-generate")).toBeInTheDocument();
  });

  it("展示本体驱动知识 Wiki 品牌与简洁优势说明", async () => {
    const client = makeMockClient();
    const user = userEvent.setup();
    render(<App apiClient={client} />);

    const banner = screen.getByRole("banner");
    expect(banner).toHaveTextContent("本体驱动知识 Wiki");
    expect(banner).toHaveTextContent("本体驱动的知识库");
    expect(banner).not.toHaveTextContent("法律知识库");
    expect(banner).not.toHaveTextContent("本地概念验证");
    expect(banner).not.toHaveTextContent("Git Markdown 单一事实来源");
    expect(banner).not.toHaveTextContent("结论级法律与办事证据");
    expect(banner).not.toHaveTextContent("人读人改");
    expect(banner).not.toHaveTextContent("像改 Word");

    expect(screen.getByTestId("product-value-strip")).toHaveTextContent("本体建模");
    expect(screen.getByTestId("product-value-strip")).toHaveTextContent("知识治理");
    expect(screen.getByTestId("product-value-strip")).toHaveTextContent("证据检索");
    expect(screen.getByTestId("product-value-strip")).toHaveTextContent("效果对比");

    // 问答首页直接展示真实问答入口，不再渲染价值说明卡
    expect(screen.getByRole("heading", { name: "向知识 Wiki 提问" })).toBeInTheDocument();
    expect(screen.queryByTestId("wiki-value-panel")).not.toBeInTheDocument();
    const homeText = document.body.textContent ?? "";
    expect(homeText).not.toContain("人读人改");
    expect(homeText).not.toContain("像改 Word");
    expect(homeText).not.toContain("在线编辑入口待接入");
    expect(homeText).not.toContain("法律知识库");

    await user.click(screen.getByRole("button", { name: "知识 Wiki" }));
    await waitFor(() => {
      expect(screen.getByTestId("wiki-panel")).toBeInTheDocument();
    });
    const wikiPanel = screen.getByTestId("wiki-panel");
    expect(within(wikiPanel).queryByTestId("wiki-value-panel")).not.toBeInTheDocument();
    expect(wikiPanel.textContent ?? "").not.toMatch(/编辑说明|像改 Word|在线编辑/);
    expect(screen.getByRole("heading", { name: "知识 Wiki 页面" })).toBeInTheDocument();
    expect(screen.getByTestId("wiki-list-meta")).toHaveTextContent("共 0 页");
  });

  it("问答、导入、同步与状态界面均使用中文用户文案", async () => {
    const client = makeMockClient({
      listImports: vi.fn().mockResolvedValue([
        {
          job_id: "imp-cn-1",
          source_id: "src_cn_1",
          filename: "示例法规.pdf",
          status: "indexed",
          parse_status: "ok",
          ocr_status: "not_needed",
          index_status: "succeeded",
          chunk_count: 3,
        },
      ]),
    });
    const user = userEvent.setup();
    render(<App apiClient={client} />);

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /索引就绪/ })).toBeInTheDocument();
    });

    const assertNoLegacyEnglish = () => {
      const text = document.body.textContent ?? "";
      for (const legacy of [
        "Question & Evidence",
        "Local File Import",
        "Sync & Index Status",
        "Ask the Knowledge Wiki",
        "Retrieval mode",
        "Historical date",
        "Fictional case analysis format",
        "Answer focus role",
        "Ask Question",
        "Backend offline",
        "Refresh",
      ]) {
        expect(text).not.toContain(legacy);
      }
    };
    assertNoLegacyEnglish();
    expect(screen.getByText(/默认按现行有效版本作答/)).toBeInTheDocument();
    expect(screen.getByRole("option", { name: /Wiki 单一事实来源/ })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: /向量 RAG 基线/ })).toBeInTheDocument();
    expect(screen.queryByLabelText(/历史时点日期/)).not.toBeInTheDocument();
    expect(screen.queryByLabelText(/按虚拟案例情境分析/)).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "导入资料" }));
    expect(screen.getByRole("heading", { name: "导入资料到知识 Wiki" })).toBeInTheDocument();
    expect(screen.getByText("导入清单与解析 / 索引状态")).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: "文件 / 来源" })).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: "总体状态" })).toBeInTheDocument();
    assertNoLegacyEnglish();

    await user.click(screen.getByRole("button", { name: /同步与索引/ }));
    expect(screen.getByRole("heading", { name: "同步知识 Wiki 索引" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "同步运行历史" })).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: "目标修订" })).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: "状态" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "执行同步" })).toBeInTheDocument();
    assertNoLegacyEnglish();
  });

  it("切换页签返回同步页时重新拉取状态并保留同步运行历史", async () => {
    const statusWithHistory: SystemStatus = {
      service_status: "ok",
      reachable: true,
      active_index: {
        index_version: "idx-hist-1",
        wiki_revision: "hist-rev-77",
      },
      sync: {
        status: "succeeded",
        target_revision: "hist-rev-77",
        active_revision: "hist-rev-77",
      },
      sync_history: [
        {
          run_id: "run-hist-77",
          target_revision: "hist-rev-77",
          active_revision: "hist-rev-77",
          status: "succeeded",
          started_at: "2026-12-20T08:00:00Z",
          finished_at: "2026-12-20T08:01:00Z",
        },
      ],
      config_warnings: [],
    };
    const getStatus = vi.fn().mockResolvedValue(statusWithHistory);
    const client = makeMockClient({ getStatus });
    const user = userEvent.setup();
    render(<App apiClient={client} />);

    const nav = screen.getByRole("navigation", { name: "工作区视图" });
    const syncTab = within(nav).getByRole("button", { name: /同步与索引/ });
    const askTab = within(nav).getByRole("button", { name: "问答与证据" });

    const historySection = () =>
      screen.getByRole("heading", { name: "同步运行历史" }).closest("section")!;

    await user.click(syncTab);
    await waitFor(() => {
      expect(within(historySection()).getByText("hist-rev-77")).toBeInTheDocument();
    });

    const callsBeforeSwitch = getStatus.mock.calls.length;
    await user.click(askTab);
    await user.click(syncTab);
    await waitFor(() => {
      expect(getStatus.mock.calls.length).toBeGreaterThan(callsBeforeSwitch);
      expect(within(historySection()).getByText("hist-rev-77")).toBeInTheDocument();
    });
    expect(
      within(historySection()).queryByText("后端尚未报告任何同步运行记录。"),
    ).not.toBeInTheDocument();
  });

  it("在 App 的 Wiki 页签编辑 Wiki 页面，保存并同步，然后刷新活动索引状态", async () => {
    const makeStatus = (indexVersion: string, wikiRevision: string): SystemStatus => ({
      service_status: "ok",
      reachable: true,
      active_index: {
        index_version: indexVersion,
        wiki_revision: wikiRevision,
        ontology_version: "0.1.0",
      },
      sync: {
        status: "succeeded",
        target_revision: wikiRevision,
        active_revision: wikiRevision,
        index_version: indexVersion,
      },
      sync_history: [],
      config_warnings: [],
    });
    const originalDetail = {
      page_id: "src_edit_001",
      title: "可编辑示例法规",
      page_type: "source",
      path: "sources/src_edit_001.md",
      frontmatter: { id: "src_edit_001", type: "source", title: "可编辑示例法规" },
      body: "# 标题\n\n第一条 原始正文。",
      wikilinks: [],
      claims: [],
      index_version: "idx-2026-01",
      wiki_revision: "f3ffb4d999",
    };
    const newBody = "# 标题\n\n第一条 修改后的正文。";
    const newRevision = "newrev1234";
    const newIndexVersion = "idx-2026-02";
    const updatedDetail = {
      ...originalDetail,
      body: newBody,
      index_version: newIndexVersion,
      wiki_revision: newRevision,
    };
    const listPages = {
      items: [
        {
          page_id: "src_edit_001",
          title: "可编辑示例法规",
          page_type: "source",
          path: "sources/src_edit_001.md",
          summary: "示例",
          source_id: "src_edit_001",
        },
      ],
      total: 1,
      index_version: "idx-2026-01",
      wiki_revision: "f3ffb4d999",
    };
    const updatedListPages = {
      ...listPages,
      index_version: newIndexVersion,
      wiki_revision: newRevision,
    };
    const getStatus = vi
      .fn()
      .mockResolvedValueOnce(makeStatus("idx-2026-01", "f3ffb4d999"))
      .mockResolvedValue(makeStatus(newIndexVersion, newRevision));
    const getWikiPage = vi
      .fn()
      .mockResolvedValueOnce(originalDetail)
      .mockResolvedValue(updatedDetail);
    const listWikiPages = vi
      .fn()
      .mockResolvedValueOnce(listPages)
      .mockResolvedValue(updatedListPages);
    const saveWikiPage = vi.fn().mockResolvedValue({
      ok: true,
      status: "published",
      page_id: "src_edit_001",
      title: "可编辑示例法规",
      updated_path: "data/wiki/sources/src_edit_001.md",
      page_path: "sources/src_edit_001.md",
      changed: true,
      published: true,
      wiki_revision: newRevision,
      working_tree_revision: newRevision,
      index_version: newIndexVersion,
      active_index_version: newIndexVersion,
      content_sha256: "c".repeat(64),
      commit: {
        committed: true,
        revision: newRevision,
        paths: ["data/wiki/sources/src_edit_001.md"],
        message: "更新法规正文",
      },
      sync: {
        status: "succeeded",
        target_revision: newRevision,
        active_revision: newRevision,
        index_version: newIndexVersion,
      },
      warnings: [],
    });
    const client = makeMockClient({
      getStatus,
      getWikiPage,
      listWikiPages,
      saveWikiPage,
    });
    const user = userEvent.setup();
    render(<App apiClient={client} />);

    await waitFor(() => {
      expect(screen.getByText("idx-2026-01")).toBeInTheDocument();
    });
    const nav = screen.getByRole("navigation", { name: "工作区视图" });
    await user.click(within(nav).getByRole("button", { name: "知识 Wiki" }));
    await waitFor(() => {
      expect(screen.getByTestId("wiki-page-list")).toBeInTheDocument();
    });
    await user.click(screen.getAllByTestId("wiki-page-item")[0]);
    await waitFor(() => {
      expect(screen.getByTestId("wiki-detail")).toHaveTextContent("可编辑示例法规");
    });

    await user.click(screen.getByTestId("wiki-edit-toggle"));
    const textarea = screen.getByTestId("wiki-edit-body");
    await user.clear(textarea);
    await user.type(textarea, newBody);
    await user.type(screen.getByTestId("wiki-edit-commit-message"), "更新法规正文");
    await user.click(screen.getByTestId("wiki-save-and-sync"));

    await waitFor(() => {
      expect(saveWikiPage).toHaveBeenCalledTimes(1);
    });
    expect(saveWikiPage).toHaveBeenCalledWith({
      pageId: "src_edit_001",
      body: newBody,
      commitMessage: "更新法规正文",
      sync: true,
      expectedSha256: null,
    });
    await waitFor(() => {
      expect(screen.getByTestId("wiki-body")).toHaveTextContent("修改后的正文");
    });
    expect(screen.getByTestId("wiki-edit-status")).toHaveTextContent("已将主分支修订发布到活动索引。");
    expect(screen.getByTestId("wiki-edit-status")).toHaveTextContent(
      `活动索引 Wiki 修订：${newRevision}`,
    );
    expect(screen.getByTestId("wiki-edit-status")).toHaveTextContent(
      `活动索引版本：${newIndexVersion}`,
    );
    // 发布后刷新活动索引状态栏和 Wiki 列表
    await waitFor(() => {
      expect(within(screen.getByRole("banner")).getByText(newIndexVersion)).toBeInTheDocument();
    });
    expect(within(screen.getByRole("banner")).getByText(newRevision)).toBeInTheDocument();
    expect(getStatus).toHaveBeenCalledTimes(2);
    expect(listWikiPages).toHaveBeenCalledTimes(2);
  });
});
