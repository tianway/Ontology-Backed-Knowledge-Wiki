import { describe, expect, it, vi } from "vitest";
import {
  ApiClientError,
  WikiApiClient,
  isSupportedUploadFile,
  normalizeAnswerResponse,
  normalizeImportJob,
  normalizeOntologyActiveResponse,
  normalizeOntologyCandidate,
  normalizeWikiPageDetail,
  normalizeWikiPagesResponse,
  normalizeWikiEditResponse,
  validateEffectiveDateRange,
} from "./api";
import { determinationBadgeClass, recordedValidityStatusBadgeClass } from "./validity";

describe("WikiApiClient 与数据规范化", () => {
  it("校验支持的上传扩展名", () => {
    expect(isSupportedUploadFile("law.pdf")).toBe(true);
    expect(isSupportedUploadFile("guidance.DOCX")).toBe(true);
    expect(isSupportedUploadFile("notes.md")).toBe(true);
    expect(isSupportedUploadFile("notes.markdown")).toBe(true);
    expect(isSupportedUploadFile("plain.txt")).toBe(true);
    expect(isSupportedUploadFile("archive.zip")).toBe(false);
    expect(isSupportedUploadFile("script.exe")).toBe(false);
  });

  it("规范化 src/qa Answer 模型载荷中的结论、引用、提示与索引元数据", () => {
    const normalized = normalizeAnswerResponse({
      question: "What is the statutory filing timeline?",
      approach: "wiki_ssot",
      status: "answered_with_caveats",
      summary: "Applicants must submit within 15 working days.",
      query_date: "2024-05-01",
      historical_query: true,
      legal_version_mode: "historical",
      index_metadata: {
        index_version: "idx-002",
        wiki_revision: "abc1234567",
        ontology_version: "0.1.0",
      },
      notices: [
        {
          kind: "unknown_validity",
          message: "Effective start date not recorded for provincial notice.",
        },
      ],
      claims: [
        {
          claim_id: "c1",
          text: "Filing must be reviewed within 15 working days.",
          supported: true,
          evidence: [
            {
              evidence_id: "ev-1",
              source_id: "src-1",
              regulation_name: "Sample Regulation",
              provision_number: "Article 12",
              official_url: "https://www.gov.cn/sample",
              location: { page: 4, paragraph: 2 },
              excerpt: "Review shall be completed within 15 working days.",
              wiki_page: "wiki/sources/src-1.md",
            },
          ],
        },
      ],
      retrieval: {
        channels_used: ["concept_page", "graph"],
        concept_hits: 1,
        graph_hits: 2,
        hybrid_hits: 0,
        vector_hits: 0,
      },
    });

    expect(normalized.historical_query).toBe(true);
    expect(normalized.index_metadata.wiki_revision).toBe("abc1234567");
    expect(normalized.claims).toHaveLength(1);
    expect(normalized.claims[0].evidence[0].location_text).toBe("page 4, paragraph 2");
    expect(normalized.citations).toHaveLength(1);
    expect(normalized.notices[0].kind).toBe("unknown_validity");
  });

  it("保留人工编写 Wiki 引用证据的 metadata（来源类型、章节与正文）", () => {
    const normalized = normalizeAnswerResponse({
      question: "示例办理的窗口期是多久？",
      approach: "wiki_ssot",
      status: "answered_with_caveats",
      summary: "根据人工编写的 Wiki 页面，窗口期为五个工作日。",
      query_date: "2026-12-17",
      historical_query: false,
      legal_version_mode: "current",
      index_metadata: { index_version: "idx-authored", wiki_revision: "rev-authored" },
      notices: [],
      claims: [
        {
          claim_id: "C1",
          text: "示例办理的窗口期为五个工作日。",
          supported: true,
          requires_verification: false,
          evidence: [
            {
              evidence_id: "E1",
              source_id: null,
              regulation_name: "示例人工概念",
              provision_number: null,
              official_url: null,
              wiki_page: "concept-authored-demo",
              location: "concept-authored-demo",
              excerpt: null,
              metadata: {
                authored_wiki: true,
                wiki_context_only: true,
                wiki_section: "办理要点",
                wiki_context_text: "示例办理的窗口期为五个工作日，由人工在 Wiki 中记录。",
              },
            },
          ],
        },
      ],
    });

    const evidence = normalized.claims[0].evidence[0];
    expect(evidence.metadata?.authored_wiki).toBe(true);
    expect(evidence.metadata?.wiki_section).toBe("办理要点");
    expect(evidence.metadata?.wiki_context_text).toContain("五个工作日");
    // 引用列表也由同一规范化路径派生，需保留 metadata
    expect(normalized.citations[0].metadata?.authored_wiki).toBe(true);
    expect(normalized.citations[0].metadata?.wiki_section).toBe("办理要点");
  });

  it("兼容顶层字段形式的人工编写 Wiki 引用元数据", () => {
    const normalized = normalizeAnswerResponse({
      question: "示例问题",
      approach: "wiki_ssot",
      status: "answered_with_caveats",
      summary: "示例摘要",
      query_date: "2026-12-17",
      historical_query: false,
      legal_version_mode: "current",
      index_metadata: { index_version: "idx-authored", wiki_revision: "rev-authored" },
      notices: [],
      claims: [
        {
          claim_id: "C1",
          text: "示例结论",
          supported: true,
          requires_verification: false,
          evidence: [
            {
              evidence_id: "E1",
              source_id: null,
              wiki_page: "concept-authored-demo",
              excerpt: null,
              authored_wiki: true,
              wiki_section: "备注",
              wiki_context_text: "顶层字段形式的 Wiki 正文。",
            },
          ],
        },
      ],
    });

    const evidence = normalized.claims[0].evidence[0];
    expect(evidence.metadata?.authored_wiki).toBe(true);
    expect(evidence.metadata?.wiki_section).toBe("备注");
    expect(evidence.metadata?.wiki_context_text).toBe("顶层字段形式的 Wiki 正文。");
  });

  it("解析 FastAPI 校验错误数组与自定义错误阶段", async () => {
    const mockFetch = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          detail: [{ loc: ["body", "question"], msg: "field required" }],
        }),
        { status: 422, headers: { "Content-Type": "application/json" } },
      ),
    );

    const client = new WikiApiClient({ baseUrl: "http://localhost:8000", fetchImpl: mockFetch });
    await expect(client.askQuestion({ question: "test", mode: "wiki_ssot" })).rejects.toMatchObject(
      {
        name: "ApiClientError",
        status: 422,
        message: "body.question: field required",
      },
    );
  });

  it("后端返回 404 时从 /api/query 回退到 /api/ask", async () => {
    const mockFetch = vi
      .fn()
      .mockResolvedValueOnce(new Response("Not Found", { status: 404 }))
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            question: "test",
            approach: "wiki_ssot",
            status: "answered",
            summary: "Fallback endpoint answered.",
            claims: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );

    const client = new WikiApiClient({ baseUrl: "", fetchImpl: mockFetch });
    const result = await client.askQuestion({ question: "test", mode: "wiki_ssot" });
    expect(result.summary).toBe("Fallback endpoint answered.");
    expect(mockFetch).toHaveBeenCalledTimes(2);
    expect(mockFetch.mock.calls[1][0]).toBe("/api/ask");
  });

  it("在发送网络请求前拒绝不支持的文件类型", async () => {
    const mockFetch = vi.fn();
    const client = new WikiApiClient({ fetchImpl: mockFetch });
    const badFile = new File(["hello"], "bad.xlsx", { type: "application/octet-stream" });

    await expect(client.uploadFile(badFile)).rejects.toBeInstanceOf(ApiClientError);
    expect(mockFetch).not.toHaveBeenCalled();
  });

  it("规范化带解析阶段错误的失败导入任务", () => {
    const job = normalizeImportJob({
      job_id: "imp-9",
      filename: "scan.pdf",
      status: "failed",
      parse_status: "failed",
      ocr_status: "error",
      error_stage: "ocr",
      error: "Tesseract binary not found in PATH",
    });
    expect(job.status).toBe("failed");
    expect(job.error_stage).toBe("ocr");
    expect(job.can_retry).toBe(true);
  });

  it("题目给定的关键事实按题设前提展示，只有待补充查明的事实要求核实", () => {
    const normalized = normalizeAnswerResponse({
      question: "如何处理这个案例？",
      status: "answered_with_caveats",
      claims: [
        {
          claim_id: "C1",
          statement: "申请公开整个行政执法案卷，案卷同时可能含有可公开内容。",
          section: "key_facts",
          requires_verification: true,
          evidence: [],
        },
      ],
      case_analysis: {
        key_facts: ["申请公开整个行政执法案卷，案卷同时可能含有可公开内容。"],
        facts_to_verify: ["核实案卷各部分是否属于执法案卷信息及能否区分处理。"],
      },
    });

    expect(normalized.case_analysis?.key_facts[0]).toMatchObject({
      section: "key_facts",
      supported: false,
      requires_verification: false,
      evidence: [],
    });
    expect(normalized.case_analysis?.facts_to_verify[0]).toMatchObject({
      section: "facts_to_verify",
      requires_verification: true,
    });
  });

  it("处理 vector_baseline 历史 insufficient_evidence 且 case_analysis 无证据的复现用例", () => {
    const normalized = normalizeAnswerResponse({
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

    expect(normalized.approach).toBe("vector_rag");
    expect(normalized.historical_query).toBe(true);
    expect(normalized.legal_version_mode).toBe("historical");
    expect(normalized.query_date).toBe("2020-06-01");
    expect(normalized.status).toBe("insufficient_evidence");

    expect(normalized.claims).toHaveLength(1);
    expect(normalized.claims[0]).toMatchObject({
      section: "concrete_steps",
      text: "No support",
      supported: false,
      requires_verification: false,
      confidence: "insufficient_evidence",
      evidence: [],
    });

    expect(normalized.case_analysis?.facts_to_verify).toHaveLength(1);
    expect(normalized.case_analysis?.facts_to_verify[0]).toMatchObject({
      section: "facts_to_verify",
      text: "Check date",
      supported: false,
      requires_verification: true,
      evidence: [],
    });

    expect(normalized.case_analysis?.concrete_steps).toHaveLength(1);
    expect(normalized.case_analysis?.concrete_steps[0]).toMatchObject({
      section: "concrete_steps",
      text: "No support",
      supported: false,
      requires_verification: false,
      confidence: "insufficient_evidence",
      evidence: [],
    });
  });

  it("规范化规范的 src/qa/api_adapter.py 载荷，将 case_analysis 字符串关联到结论、效力和冲突", () => {
    const normalized = normalizeAnswerResponse({
      question: "如果示例申请逾期了，应当如何办理？",
      mode: "wiki",
      as_of_date: "2020-06-01",
      answer: "需核实具体申请日期，并注意两项规定存在冲突。",
      status: "conflict",
      validity_notice: "conflict",
      uncertainty_flags: ["conflict", "historical_query"],
      notices: [
        {
          kind: "conflict",
          message: "两部规范性文件对补正期限规定不一致。",
          evidence_ids: ["E1", "E2"],
          claim_ids: ["C1"],
        },
        {
          kind: "historical_query",
          message: "Answering as of historical date 2020-06-01.",
          evidence_ids: [],
          claim_ids: [],
        },
      ],
      conflicts: [
        {
          topic: "conflict-1",
          description: "两部规范性文件对补正期限规定不一致。",
          positions: [
            {
              statement: "应当在五日内一次告知。",
              regulation_name: "示例条例A",
              provision_number: "第一条",
              effective_date: "2019-01-01",
              source_url: "https://example.invalid/a",
            },
            {
              statement: "应当在十日内一次告知。",
              regulation_name: "示例办法B",
              provision_number: "第五条",
              effective_date: "2020-01-01",
              source_url: "https://example.invalid/b",
            },
          ],
        },
      ],
      claims: [
        {
          claim_id: "C1",
          statement: "受理机关应当在法定期间内一次性告知补正。",
          confidence: "conflict",
          validity_status: "effective",
          section: "applicable_basis",
          requires_verification: false,
          evidence: [
            {
              source_id: "src-a",
              regulation_name: "示例条例A",
              provision_number: "第一条",
              official_url: "https://example.invalid/a",
              wiki_page: "wiki/sources/src-a.md",
              location: "第一条",
              excerpt: "应当在五日内一次告知。",
              issuing_authority: "国务院",
              effective_date: "2019-01-01",
              validity_status: "effective",
            },
          ],
        },
        {
          claim_id: "C2",
          statement: "核实申请人提交材料的具体日期。",
          confidence: "partial",
          validity_status: null,
          section: "facts_to_verify",
          requires_verification: true,
          evidence: [],
        },
      ],
      case_analysis: {
        applicable_basis: ["受理机关应当在法定期间内一次性告知补正。"],
        key_facts: [],
        facts_to_verify: ["核实申请人提交材料的具体日期。"],
        procedure_requirements: [],
        available_courses_of_action: [],
        concrete_steps: [],
      },
      retrieval_trace: {
        strategy: "provision_lookup+graph",
        wiki_pages_used: ["wiki/sources/src-a.md"],
        graph_hops: 2,
        chunk_count: 3,
        latency_ms: 145,
        channels_attempted: ["provision_lookup", "graph"],
        filtered_out: [],
      },
      index_metadata: {
        index_revision: "idx-rev-99",
        wiki_revision: "rev-test-abc",
      },
      model: {
        provider: "openai_compatible",
        model: "test-model",
        prompt_version: "qa-wiki-v1",
      },
      prompt_version: "qa-wiki-v1",
      error: null,
      baseline_comparison: null,
    });

    expect(normalized.approach).toBe("wiki_ssot");
    expect(normalized.status).toBe("conflict");
    expect(normalized.historical_query).toBe(true);
    expect(normalized.query_date).toBe("2020-06-01");
    expect(normalized.index_metadata.index_version).toBe("idx-rev-99");
    expect(normalized.retrieval.channels_used).toEqual(["provision_lookup", "graph"]);
    expect(normalized.retrieval.graph_hits).toBe(2);
    expect(normalized.retrieval.vector_hits).toBe(3);

    // 当 notices[] 已包含冲突提示时，不应重复添加
    expect(normalized.notices.filter((n) => n.kind === "conflict")).toHaveLength(1);
    expect(normalized.conflicts).toHaveLength(1);
    expect(normalized.conflicts?.[0].positions).toHaveLength(2);

    // 关联后的 case_analysis 结论保留证据、claim_id、confidence、validity_status 与核实状态
    const basisClaim = normalized.case_analysis?.applicable_basis[0];
    expect(basisClaim?.claim_id).toBe("C1");
    expect(basisClaim?.supported).toBe(true);
    expect(basisClaim?.confidence).toBe("conflict");
    expect(basisClaim?.validity_status).toBe("effective");
    expect(basisClaim?.evidence).toHaveLength(1);
    expect(basisClaim?.evidence[0].validity).toMatchObject({
      status: "effective",
      effective_from: "2019-01-01",
    });

    const verifyClaim = normalized.case_analysis?.facts_to_verify[0];
    expect(verifyClaim?.claim_id).toBe("C2");
    expect(verifyClaim?.supported).toBe(false);
    expect(verifyClaim?.requires_verification).toBe(true);
    expect(verifyClaim?.evidence).toEqual([]);
  });

  it("规范化嵌套的 baseline_comparison 与包装形式的对比载荷", () => {
    const nested = normalizeAnswerResponse({
      question: "Compare timelines",
      mode: "wiki",
      answer: "Wiki answer",
      status: "answered",
      claims: [
        {
          claim_id: "C1",
          statement: "15 working days",
          confidence: "supported",
          evidence: [{ source_id: "s1", excerpt: "15 working days" }],
        },
      ],
      baseline_comparison: {
        question: "Compare timelines",
        mode: "vector_baseline",
        answer: "Insufficient evidence",
        status: "insufficient_evidence",
        claims: [],
      },
    });

    expect(nested.approach).toBe("wiki_ssot");
    expect(nested.baseline_comparison?.approach).toBe("vector_rag");
    expect(nested.baseline_comparison?.status).toBe("insufficient_evidence");

    const wrapped = normalizeAnswerResponse({
      question: "Historical compare",
      as_of_date: "2020-06-01",
      wiki: {
        mode: "wiki",
        status: "answered",
        answer: "Wiki historical",
        claims: [],
      },
      vector_baseline: {
        status: "insufficient_evidence",
        answer: "Baseline historical",
        claims: [],
      },
    });

    expect(wrapped.approach).toBe("wiki_ssot");
    expect(wrapped.historical_query).toBe(true);
    expect(wrapped.query_date).toBe("2020-06-01");
    expect(wrapped.baseline_comparison?.approach).toBe("vector_rag");
    expect(wrapped.baseline_comparison?.historical_query).toBe(true);
    expect(wrapped.baseline_comparison?.query_date).toBe("2020-06-01");
  });

  it("将查询模式映射为规范后端请求载荷，不发送历史或虚拟案例字段", async () => {
    const mockFetch = vi.fn().mockImplementation(async () =>
      new Response(
        JSON.stringify({
          question: "test",
          mode: "vector_baseline",
          status: "insufficient_evidence",
          answer: "none",
          claims: [],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );
    const client = new WikiApiClient({ baseUrl: "", fetchImpl: mockFetch });

    await client.askQuestion({
      question: "Baseline test",
      mode: "vector_rag",
    });
    await client.askQuestion({
      question: "Compare test",
      mode: "compare",
    });
    await client.askQuestion({
      question: "Wiki test",
      mode: "wiki_ssot",
    });

    const firstBody = JSON.parse(String(mockFetch.mock.calls[0][1]?.body));
    expect(firstBody).toMatchObject({
      question: "Baseline test",
      mode: "vector_baseline",
      approach: "vector_rag",
      include_comparison: false,
    });
    for (const body of [
      firstBody,
      JSON.parse(String(mockFetch.mock.calls[1][1]?.body)),
      JSON.parse(String(mockFetch.mock.calls[2][1]?.body)),
    ]) {
      expect(body).not.toHaveProperty("as_of_date");
      expect(body).not.toHaveProperty("is_fictional_case");
      expect(body).not.toHaveProperty("query_date");
      expect(body).not.toHaveProperty("options");
    }

    const secondBody = JSON.parse(String(mockFetch.mock.calls[1][1]?.body));
    expect(secondBody).toMatchObject({
      mode: "compare",
      approach: "wiki_ssot",
      include_comparison: true,
    });

    const thirdBody = JSON.parse(String(mockFetch.mock.calls[2][1]?.body));
    expect(thirdBody).toMatchObject({
      mode: "wiki",
      approach: "wiki_ssot",
      include_comparison: false,
    });
  });

  it("将可选的 user_role 作为顶层字段发送，默认与清空时省略，并保持 compare 为单值", async () => {
    const mockFetch = vi.fn().mockImplementation(async () =>
      new Response(
        JSON.stringify({
          question: "test",
          mode: "wiki",
          status: "answered",
          answer: "ok",
          claims: [],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );
    const client = new WikiApiClient({ baseUrl: "", fetchImpl: mockFetch });

    const allTokens = [
      "police_office_staff",
      "police_case_leader",
      "police_legal_review",
      "frontline_police",
      "traffic_police",
      "public_security_service_window",
      "public_information_officer",
      "government_data_officer",
      "police_procurement",
      "police_training",
      "police_legal_supervision",
      "public_security_licensing",
      "police_case_handler",
    ] as const;

    const question = "Unchanged question body?";
    await client.askQuestion({ question, mode: "wiki_ssot" });
    const defaultBody = JSON.parse(String(mockFetch.mock.calls[0][1]?.body));
    expect(defaultBody.question).toBe(question);
    expect("user_role" in defaultBody).toBe(false);

    for (let i = 0; i < allTokens.length; i += 1) {
      const token = allTokens[i];
      await client.askQuestion({ question, mode: "wiki_ssot", userRole: token });
      const body = JSON.parse(String(mockFetch.mock.calls[i + 1][1]?.body));
      expect(body.question).toBe(question);
      expect(body.user_role).toBe(token);
      expect("user_role" in (body.options ?? {})).toBe(false);
    }

    await client.askQuestion({ question, mode: "compare", userRole: "traffic_police" });
    const compareBody = JSON.parse(
      String(mockFetch.mock.calls[allTokens.length + 1][1]?.body),
    );
    expect(compareBody.mode).toBe("compare");
    expect(compareBody.include_comparison).toBe(true);
    expect(compareBody.question).toBe(question);
    expect(compareBody.user_role).toBe("traffic_police");

    await client.askQuestion({ question, mode: "wiki_ssot", userRole: undefined });
    const clearedBody = JSON.parse(
      String(mockFetch.mock.calls[allTokens.length + 2][1]?.body),
    );
    expect("user_role" in clearedBody).toBe(false);
    expect(clearedBody.question).toBe(question);
  });

  it("规范化未知同步状态以及没有上一版活动索引的首次同步失败", async () => {
    const mockFetch = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ service_status: "ok", active_index: {} }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            service_status: "degraded",
            active_index: {},
            sync: {
              status: "failed",
              target_revision: "first-rev",
              error_summary: "Initial index build failed",
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            service_status: "degraded",
            active_index: { index_version: "idx-1", wiki_revision: "rev-1" },
            sync: {
              status: "failed",
              target_revision: "rev-2",
              active_revision: "rev-1",
              error_summary: "Projection failed",
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );

    const client = new WikiApiClient({ baseUrl: "", fetchImpl: mockFetch });

    const unknownStatus = await client.getStatus();
    expect(unknownStatus.reachable).toBe(true);
    expect(unknownStatus.sync.status).toBe("unknown");

    const firstFailure = await client.getStatus();
    expect(firstFailure.sync.status).toBe("failed");
    expect(firstFailure.sync.previous_index_preserved).toBe(false);

    const subsequentFailure = await client.getStatus();
    expect(subsequentFailure.sync.status).toBe("failed");
    expect(subsequentFailure.sync.previous_index_preserved).toBe(true);
  });

  it("上传 validity_status 默认为 unknown，转发生效日期，并拒绝倒置的日期区间", async () => {
    const mockFetch = vi.fn().mockImplementation(async () =>
      new Response(
        JSON.stringify({
          job_id: "imp-20261217-01",
          source_id: "src_abc123",
          filename: "notice.txt",
          status: "parsed",
          parse_status: "ok",
          ocr_status: "not_needed",
          index_status: "pending",
          chunk_count: 3,
          wiki_page: "wiki/sources/src_abc123.md",
          warnings: [
            "Current branch 'feature/test' is not the main branch 'main'; auto-sync skipped because only merged revisions may be published.",
          ],
          can_retry: false,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );
    const client = new WikiApiClient({ baseUrl: "", fetchImpl: mockFetch });
    const file = new File(["Article 1 sample text"], "notice.txt", { type: "text/plain" });

    expect(validateEffectiveDateRange("2024-05-01", "2024-05-01")).toMatch(/不含当日|必须晚于/);
    expect(validateEffectiveDateRange("2024-05-02", "2024-05-01")).toMatch(/不含当日|必须晚于/);
    expect(validateEffectiveDateRange("2024-05-01", "2024-05-02")).toBeNull();

    await expect(
      client.uploadFile(file, {
        effective_from: "2024-05-01",
        effective_to: "2024-05-01",
      }),
    ).rejects.toMatchObject({
      name: "ApiClientError",
      code: "INVALID_DATE_RANGE",
      field: "effective_to",
    });
    expect(mockFetch).not.toHaveBeenCalled();

    const job = await client.uploadFile(file, {
      title: "Sample Notice",
      effective_from: "2024-05-01",
      effective_to: "2025-05-01",
    });
    expect(mockFetch).toHaveBeenCalledTimes(1);
    const sentBody = mockFetch.mock.calls[0][1]?.body as FormData;
    expect(sentBody).toBeInstanceOf(FormData);
    expect(sentBody.get("validity_status")).toBe("unknown");
    expect(sentBody.get("effective_from")).toBe("2024-05-01");
    expect(sentBody.get("effective_to")).toBe("2025-05-01");

    expect(job.status).toBe("parsed");
    expect(job.index_status).toBe("pending");
    expect(job.warnings).toEqual([
      "Current branch 'feature/test' is not the main branch 'main'; auto-sync skipped because only merged revisions may be published.",
    ]);
  });

  it("即使原始载荷中 claims 标记 supported=true，也将无证据结论强制设为 supported=false", () => {
    const normalized = normalizeAnswerResponse({
      question: "What is the penalty?",
      mode: "wiki",
      status: "answered_with_caveats",
      answer: "Partial answer.",
      claims: [
        {
          claim_id: "C1",
          statement: "Unbacked assertion",
          supported: true,
          confidence: "supported",
          evidence: [],
        },
      ],
    });
    expect(normalized.claims[0].supported).toBe(false);
    expect(normalized.claims[0].evidence).toEqual([]);
  });

  it("区分效力判定与记录状态徽标，不将记录的 effective 混同于确认的 in_force", () => {
    expect(determinationBadgeClass("in_force")).toBe("chip chip-ok");
    expect(determinationBadgeClass("not_in_force")).toBe("chip chip-danger");
    expect(determinationBadgeClass("unknown")).toBe("chip chip-warn");

    expect(recordedValidityStatusBadgeClass("effective")).toBe("chip chip-neutral");
    expect(recordedValidityStatusBadgeClass("现行有效")).toBe("chip chip-neutral");
    expect(recordedValidityStatusBadgeClass("repealed")).toBe("chip chip-danger");
    expect(recordedValidityStatusBadgeClass("已废止")).toBe("chip chip-danger");
    expect(recordedValidityStatusBadgeClass("amended")).toBe("chip chip-warn");
    expect(recordedValidityStatusBadgeClass("draft")).toBe("chip chip-warn");
    expect(recordedValidityStatusBadgeClass("unknown")).toBe("chip chip-warn");
  });

  it("对无证据、空证据或非现行有效的当前载荷，降级过于乐观的 answered 状态", () => {
    const zeroClaims = normalizeAnswerResponse({
      question: "No claims returned",
      mode: "wiki",
      status: "answered",
      validity_notice: "current_effective",
      answer: "Unverified summary",
      claims: [],
    });
    expect(zeroClaims.status).toBe("insufficient_evidence");

    const emptyEvidenceObj = normalizeAnswerResponse({
      question: "Empty evidence placeholder",
      mode: "wiki",
      status: "answered",
      answer: "Claim with empty object",
      claims: [
        {
          claim_id: "C1",
          statement: "Unbacked statement",
          supported: true,
          confidence: "supported",
          validity_status: "effective",
          evidence: [{}],
        },
      ],
    });
    expect(emptyEvidenceObj.status).toBe("insufficient_evidence");
    expect(emptyEvidenceObj.claims[0].supported).toBe(false);
    expect(emptyEvidenceObj.claims[0].evidence).toEqual([]);
    expect(emptyEvidenceObj.claims[0].confidence).toBe("insufficient_evidence");
    expect(emptyEvidenceObj.claims[0].validity_status).toBeNull();

    const currentRepealed = normalizeAnswerResponse({
      question: "Current rule check",
      mode: "wiki",
      status: "answered",
      validity_notice: "current_effective",
      answer: "Repealed rule cited.",
      claims: [
        {
          claim_id: "C1",
          statement: "Old rule",
          confidence: "supported",
          evidence: [
            {
              source_id: "src-1",
              regulation_name: "Current Law",
              excerpt: "Text A",
              validity_status: "effective",
            },
            {
              source_id: "src-2",
              regulation_name: "Repealed Law",
              excerpt: "Text B",
              validity_status: "repealed",
            },
          ],
        },
      ],
    });
    expect(currentRepealed.status).toBe("answered_with_caveats");
    expect(currentRepealed.claims[0].validity_status).toBe("repealed");
  });

  it("准确规范化真实后端的对比与历史 unknown_validity API 载荷", () => {
    const realCompare = normalizeAnswerResponse({
      question: "Article 2 Applicants shall submit Form A within 15 working days",
      mode: "compare",
      as_of_date: null,
      answer: "Applicants shall submit Form A within 15 working days.",
      status: "answered",
      validity_notice: "current_effective",
      uncertainty_flags: [],
      notices: [],
      conflicts: [],
      claims: [
        {
          claim_id: "C1",
          statement: "Submit Form A within 15 working days.",
          confidence: "supported",
          validity_status: "effective",
          evidence: [
            {
              source_id: "src_50eca83b0352",
              regulation_name: "First Regulation",
              provision_number: "Article 2",
              excerpt: "Applicants shall submit Form A within 15 working days.",
              validity_status: "effective",
            },
          ],
          section: "general",
          requires_verification: false,
        },
      ],
      index_metadata: {
        index_version: "idx-001",
        wiki_revision: "abc1234",
        approach: "wiki_ssot",
      },
      baseline_comparison: {
        question: "Article 2 Applicants shall submit Form A within 15 working days",
        mode: "vector_baseline",
        as_of_date: null,
        answer: "Insufficient evidence.",
        status: "insufficient_evidence",
        validity_notice: "insufficient_evidence",
        claims: [],
        index_metadata: {
          index_version: "idx-001",
          wiki_revision: "abc1234",
          approach: "vector_rag",
        },
      },
    });
    expect(realCompare.approach).toBe("wiki_ssot");
    expect(realCompare.status).toBe("answered");
    expect(realCompare.baseline_comparison?.approach).toBe("vector_rag");
    expect(realCompare.baseline_comparison?.status).toBe("insufficient_evidence");

    const historicalUnknown = normalizeAnswerResponse({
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
    expect(historicalUnknown.historical_query).toBe(true);
    expect(historicalUnknown.query_date).toBe("2020-06-01");
    expect(historicalUnknown.validity_notice).toBe("unknown_validity");
    expect(historicalUnknown.status).toBe("answered_with_caveats");
    expect(historicalUnknown.claims[0].confidence).toBe("unknown_validity");
  });

  it("保留来自数组、单值及 metadata 字段的导入任务警告，并在 runSync 中保留同步历史", async () => {
    const job = normalizeImportJob({
      job_id: "imp-warn-1",
      filename: "draft.txt",
      status: "parsed",
      parse_status: "ok",
      index_status: "pending",
      warnings: ["auto_compile disabled; source was imported but not compiled"],
      warning: "Not a Git repository: auto-commit/auto-sync skipped",
      metadata: {
        warnings: ["auto_compile disabled; source was imported but not compiled"],
      },
    });
    expect(job.warnings).toEqual([
      "auto_compile disabled; source was imported but not compiled",
      "Not a Git repository: auto-commit/auto-sync skipped",
    ]);

    const mockFetch = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            sync: { status: "succeeded", target_revision: "rev-2", active_revision: "rev-2" },
            active_index: { index_version: "idx-2", wiki_revision: "rev-2" },
            history: [
              { run_id: "sync-2", status: "succeeded", target_revision: "rev-2", started_at: "2026-12-17T08:00:00Z" },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            service_status: "ok",
            active_index: { index_version: "idx-2", wiki_revision: "rev-2" },
            sync: { status: "succeeded", target_revision: "rev-2", active_revision: "rev-2" },
            config_warnings: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );

    const client = new WikiApiClient({ baseUrl: "", fetchImpl: mockFetch });
    const updated = await client.runSync("rev-2");
    expect(updated.sync_history).toHaveLength(1);
    expect(updated.sync_history[0].run_id).toBe("sync-2");
  });

  it("从 /api/status 响应解析 history 为 sync_history", async () => {
    const mockFetch = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          service_status: "ok",
          active_index: { index_version: "idx-9", wiki_revision: "rev-9" },
          sync: { status: "succeeded", target_revision: "rev-9", active_revision: "rev-9" },
          history: [
            {
              run_id: "run-9",
              status: "succeeded",
              target_revision: "rev-9",
              active_revision: "rev-9",
              started_at: "2026-12-20T08:00:00Z",
              finished_at: "2026-12-20T08:01:00Z",
            },
          ],
          config_warnings: [],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    const client = new WikiApiClient({ baseUrl: "", fetchImpl: mockFetch });
    const status = await client.getStatus();
    expect(status.sync_history).toHaveLength(1);
    expect(status.sync_history[0].run_id).toBe("run-9");
    expect(status.sync_history[0].target_revision).toBe("rev-9");
    expect(status.sync_history[0].status).toBe("succeeded");
  });

  it("规范化来自 /api/status 与 /api/sync/status 的 active_index.source_ids 并去重", async () => {
    const mockFetch = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            service_status: "ok",
            active_index: {
              index_version: "idx-86",
              wiki_revision: "rev-86",
              source_ids: ["src-a", "src-b", "src-a", "", null],
            },
            sync: { status: "succeeded", active_revision: "rev-86", target_revision: "rev-86" },
            config_warnings: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(new Response("Not Found", { status: 404 }))
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            active_index: {
              index_version: "idx-fallback",
              wiki_revision: "rev-fallback",
              source_ids: ["src-c", "src-c"],
            },
            sync: { status: "succeeded", active_revision: "rev-fallback" },
            history: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );

    const client = new WikiApiClient({ baseUrl: "", fetchImpl: mockFetch });
    const status = await client.getStatus();
    expect(status.reachable).toBe(true);
    expect(status.active_index.source_ids).toEqual(["src-a", "src-b"]);

    const fallbackStatus = await client.getStatus();
    expect(fallbackStatus.reachable).toBe(true);
    expect(fallbackStatus.active_index.source_ids).toEqual(["src-c"]);
  });

  it("通过 GET /api/wiki/pages 携带 query、page_type 和 limit 列出 Wiki 页面，并规范化契约载荷", async () => {
    const mockFetch = vi.fn().mockImplementation(async () =>
      new Response(
        JSON.stringify({
          items: [
            {
              page_id: "src_000f9813ef7e",
              title: "最高人民法院关于审理政府信息公开行政案件适用法律若干问题的解释",
              page_type: "source",
              path: "sources/src_000f9813ef7e.md",
              summary: "最高人民法院司法解释",
              source_id: "src_000f9813ef7e",
            },
            {
              page_id: "concept_licensing",
              title: "行政许可概念页",
              page_type: "concept",
              path: "concepts/licensing.md",
              summary: "跨来源概念页",
            },
          ],
          total: 91,
          index_version: "idx-2026-01",
          wiki_revision: "f3ffb4d999",
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );
    const client = new WikiApiClient({ baseUrl: "", fetchImpl: mockFetch });

    const defaultList = await client.listWikiPages();
    expect(mockFetch.mock.calls[0][0]).toBe("/api/wiki/pages?query=&page_type=&limit=50");
    expect(defaultList.total).toBe(91);
    expect(defaultList.index_version).toBe("idx-2026-01");
    expect(defaultList.wiki_revision).toBe("f3ffb4d999");
    expect(defaultList.items).toHaveLength(2);
    expect(defaultList.items[0]).toMatchObject({
      page_id: "src_000f9813ef7e",
      page_type: "source",
      path: "sources/src_000f9813ef7e.md",
      source_id: "src_000f9813ef7e",
    });
    expect(defaultList.items[1].source_id).toBeNull();

    await client.listWikiPages({ query: "行政复议 期限", pageType: "source", limit: 100 });
    expect(mockFetch.mock.calls[1][0]).toBe(
      "/api/wiki/pages?query=%E8%A1%8C%E6%94%BF%E5%A4%8D%E8%AE%AE+%E6%9C%9F%E9%99%90&page_type=source&limit=100",
    );
  });

  it("防御性地规范化 Wiki 页面列表载荷，并丢弃缺少 page_id 的条目", () => {
    const normalized = normalizeWikiPagesResponse({
      items: [
        { page_id: "p1", title: "页面一", page_type: "SOURCE", path: "sources/p1.md", summary: "" },
        { title: "缺少标识" },
      ],
      total: "1",
    });
    expect(normalized.items).toHaveLength(1);
    expect(normalized.items[0].page_type).toBe("source");
    expect(normalized.items[0].summary).toBe("");
    expect(normalized.total).toBe(1);
  });

  it("通过 GET /api/wiki/page?page_id=... 加载 Wiki 页面并规范化详情字段", async () => {
    const mockFetch = vi.fn().mockImplementation(async () =>
      new Response(
        JSON.stringify({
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
          body: "# 最高人民法院关于审理政府信息公开行政案件适用法律若干问题的解释\n\n第一条 正文",
          wikilinks: ["concepts/licensing", "concepts/licensing", ""],
          claims: [
            {
              id: "clm_da6f3169ccde",
              text: "第一条 正文",
              status: "supported",
              source_id: "src_000f9813ef7e",
              provision_number: "第一条",
              validity: { status: "effective", effective_from: "2025-06-01" },
              evidence: [
                {
                  source_id: "src_000f9813ef7e",
                  regulation_name: "最高人民法院关于审理政府信息公开行政案件适用法律若干问题的解释",
                  provision_number: "第一条",
                  location: { provision_number: "第一条", paragraph: 5 },
                  excerpt: "第一条 正文",
                  official_url: "https://flk.npc.gov.cn/detail?bbbs=ff80818197ef49f7019806db5eea4016",
                },
              ],
            },
          ],
          index_version: "idx-2026-01",
          wiki_revision: "f3ffb4d999",
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );
    const client = new WikiApiClient({ baseUrl: "", fetchImpl: mockFetch });
    const detail = await client.getWikiPage("src_000f9813ef7e");

    expect(mockFetch.mock.calls[0][0]).toBe("/api/wiki/page?page_id=src_000f9813ef7e");
    expect(detail.page_id).toBe("src_000f9813ef7e");
    expect(detail.page_type).toBe("source");
    expect(detail.wikilinks).toEqual(["concepts/licensing"]);
    expect(detail.frontmatter.issuing_authority).toBe("最高人民法院");
    expect(detail.index_version).toBe("idx-2026-01");
    expect(detail.wiki_revision).toBe("f3ffb4d999");
    expect(detail.claims).toHaveLength(1);
    expect(detail.claims[0].claim_id).toBe("clm_da6f3169ccde");
    expect(detail.claims[0].text).toBe("第一条 正文");
    expect(detail.claims[0].provision_number).toBe("第一条");
    expect(detail.claims[0].validity?.status).toBe("effective");
    expect(detail.claims[0].evidence).toHaveLength(1);
    expect(detail.claims[0].evidence[0].location_text).toBe("第一条, paragraph 5");
    expect(detail.body).toContain("第一条 正文");
  });

  it("将 Wiki 页面 404 错误作为 ApiClientError 暴露，并在请求前拒绝缺少 page_id 的调用", async () => {
    const mockFetch = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ detail: "Wiki page not found: src_missing" }), {
        status: 404,
        headers: { "Content-Type": "application/json" },
      }),
    );
    const client = new WikiApiClient({ baseUrl: "", fetchImpl: mockFetch });
    await expect(client.getWikiPage("src_missing")).rejects.toMatchObject({
      name: "ApiClientError",
      status: 404,
      message: "Wiki page not found: src_missing",
    });

    mockFetch.mockClear();
    await expect(client.getWikiPage("   ")).rejects.toMatchObject({
      name: "ApiClientError",
      status: 400,
      code: "MISSING_PAGE_ID",
    });
    expect(mockFetch).not.toHaveBeenCalled();
  });

  it("规范化含字符串结论且缺少可选数组的原始 Wiki 详情载荷", () => {
    const detail = normalizeWikiPageDetail({
      page_id: "procedure_x",
      title: "办事程序",
      page_type: "procedure",
      path: "procedures/x.md",
      frontmatter: { title: "办事程序" },
      body: "第一步",
      claims: ["直接字符串声明"],
    });
    expect(detail.wikilinks).toEqual([]);
    expect(detail.claims).toHaveLength(1);
    expect(detail.claims[0].text).toBe("直接字符串声明");
    expect(detail.claims[0].evidence).toEqual([]);
  });

  it("通过 PUT /api/wiki/page 保存 Wiki 页面，支持仅保存与保存并同步载荷", async () => {
    const editPayload = {
      ok: true,
      status: "saved",
      page_id: "sources/src_1",
      title: "示例法规",
      updated_path: "data/wiki/sources/src_1.md",
      page_path: "sources/src_1.md",
      changed: true,
      published: false,
      wiki_revision: "oldrev",
      working_tree_revision: "oldrev",
      index_version: "idx-old",
      active_index_version: "idx-old",
      content_sha256: "a".repeat(64),
      compile: { ok: true, status: "validated", protected_generated_blocks: ["metadata"] },
      commit: null,
      sync: null,
      warnings: ["Saved to the working tree but not committed or published."],
    };
    const mockFetch = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify(editPayload), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            ...editPayload,
            status: "published",
            published: true,
            wiki_revision: "newrev",
            index_version: "idx-new",
            active_index_version: "idx-new",
            commit: {
              committed: true,
              revision: "newrev",
              paths: ["data/wiki/sources/src_1.md"],
              message: "补充备注",
            },
            sync: {
              run_id: "run-1",
              status: "succeeded",
              target_revision: "newrev",
              active_revision: "newrev",
              index_version: "idx-new",
              previous_index_preserved: true,
            },
            warnings: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );
    const client = new WikiApiClient({ baseUrl: "", fetchImpl: mockFetch });

    const saved = await client.saveWikiPage({
      pageId: " sources/src_1 ",
      body: "新正文",
      commitMessage: "  补充备注  ",
      sync: false,
    });
    expect(mockFetch.mock.calls[0][0]).toBe("/api/wiki/page");
    expect(mockFetch.mock.calls[0][1]).toMatchObject({ method: "PUT" });
    expect(JSON.parse(mockFetch.mock.calls[0][1].body as string)).toEqual({
      page_id: "sources/src_1",
      body: "新正文",
      sync: false,
      commit_message: "补充备注",
    });
    expect(saved.status).toBe("saved");
    expect(saved.published).toBe(false);
    expect(saved.commit).toBeNull();
    expect(saved.sync).toBeNull();
    expect(saved.content_sha256).toBe("a".repeat(64));
    expect(saved.compile?.protected_generated_blocks).toEqual(["metadata"]);
    expect(saved.warnings).toEqual(["Saved to the working tree but not committed or published."]);

    const synced = await client.saveWikiPage({
      pageId: "sources/src_1",
      body: "新正文",
      commitMessage: "补充备注",
      sync: true,
      expectedSha256: "a".repeat(64),
    });
    expect(JSON.parse(mockFetch.mock.calls[1][1].body as string)).toEqual({
      page_id: "sources/src_1",
      body: "新正文",
      sync: true,
      commit_message: "补充备注",
      expected_sha256: "a".repeat(64),
    });
    expect(synced.status).toBe("published");
    expect(synced.published).toBe(true);
    expect(synced.commit?.committed).toBe(true);
    expect(synced.commit?.revision).toBe("newrev");
    expect(synced.sync?.status).toBe("succeeded");
    expect(synced.sync?.active_revision).toBe("newrev");
    expect(synced.wiki_revision).toBe("newrev");
    expect(synced.index_version).toBe("idx-new");
  });

  it("在请求前拒绝缺少 page_id 的调用，并解析后端错误详情", async () => {
    const mockFetch = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          detail: "The Wiki page changed since it was read.",
          error_code: "WIKI_EDIT_CONFLICT",
          stage: "wiki",
          field: "expected_sha256",
          details: { expected_sha256: "a".repeat(64), current_sha256: "b".repeat(64) },
        }),
        { status: 409, headers: { "Content-Type": "application/json" } },
      ),
    );
    const client = new WikiApiClient({ baseUrl: "", fetchImpl: mockFetch });
    await expect(
      client.saveWikiPage({ pageId: "   ", body: "正文", sync: false }),
    ).rejects.toMatchObject({ name: "ApiClientError", status: 400, code: "MISSING_PAGE_ID" });
    expect(mockFetch).not.toHaveBeenCalled();

    await expect(
      client.saveWikiPage({ pageId: "sources/src_1", body: "正文", sync: false }),
    ).rejects.toMatchObject({
      name: "ApiClientError",
      status: 409,
      code: "WIKI_EDIT_CONFLICT",
      field: "expected_sha256",
      details: { expected_sha256: "a".repeat(64), current_sha256: "b".repeat(64) },
    });
  });

  it("通过 POST /api/wiki/page/sync 发布已保存页面，并在需要时回退到路径路由", async () => {
    const published = {
      ok: true,
      status: "published",
      page_id: "concepts/licensing",
      changed: true,
      published: true,
      wiki_revision: "rev-new",
      index_version: "idx-new",
      active_index_version: "idx-new",
      commit: { committed: true, revision: "rev-new", message: "发布已保存修改" },
      sync: { status: "succeeded", target_revision: "rev-new", active_revision: "rev-new" },
      warnings: [],
    };
    const mockFetch = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify(published), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ detail: "Not Found" }), {
          status: 404,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify(published), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
    const client = new WikiApiClient({ baseUrl: "", fetchImpl: mockFetch });

    const result = await client.syncWikiPage({
      pageId: "concepts/licensing",
      commitMessage: "发布已保存修改",
    });
    expect(mockFetch.mock.calls[0][0]).toBe("/api/wiki/page/sync");
    expect(mockFetch.mock.calls[0][1]).toMatchObject({ method: "POST" });
    expect(JSON.parse(mockFetch.mock.calls[0][1].body as string)).toEqual({
      page_id: "concepts/licensing",
      commit_message: "发布已保存修改",
    });
    expect(result.published).toBe(true);
    expect(result.wiki_revision).toBe("rev-new");

    // 首个路由缺失（通用 404）-> 使用编码后的页面 ID 回退到路径路由。
    const fallback = await client.syncWikiPage({
      pageId: "concepts/licensing",
      commitMessage: "发布已保存修改",
    });
    expect(mockFetch.mock.calls[1][0]).toBe("/api/wiki/page/sync");
    expect(mockFetch.mock.calls[2][0]).toBe("/api/wiki/page/concepts/licensing/sync");
    expect(JSON.parse(mockFetch.mock.calls[2][1].body as string)).toEqual({
      commit_message: "发布已保存修改",
    });
    expect(fallback.status).toBe("published");
  });

  it("对有意义的 404 错误不回退到路径路由", async () => {
    const mockFetch = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          detail: "No active index",
          error_code: "NO_ACTIVE_INDEX",
          stage: "wiki",
        }),
        { status: 404, headers: { "Content-Type": "application/json" } },
      ),
    );
    const client = new WikiApiClient({ baseUrl: "", fetchImpl: mockFetch });
    await expect(
      client.syncWikiPage({ pageId: "concepts/licensing" }),
    ).rejects.toMatchObject({ status: 404, code: "NO_ACTIVE_INDEX" });
    expect(mockFetch).toHaveBeenCalledTimes(1);
  });

  it("防御性地规范化 Wiki 编辑响应", () => {
    const normalized = normalizeWikiEditResponse({
      status: "published",
      page_id: "sources/src_1",
      changed: true,
      published: true,
      warnings: ["w1", "", 3],
      commit: { committed: true, revision: "rev-1", paths: ["p", 2], conflicts: null },
      sync: { status: "ok", target_revision: "rev-1", previous_index_preserved: true },
    });
    expect(normalized.ok).toBe(true);
    expect(normalized.status).toBe("published");
    expect(normalized.published).toBe(true);
    expect(normalized.warnings).toEqual(["w1", "3"]);
    expect(normalized.commit).toMatchObject({
      committed: true,
      revision: "rev-1",
      paths: ["p", "2"],
    });
    expect(normalized.sync?.status).toBe("succeeded");
    expect(normalized.sync?.previous_index_preserved).toBe(true);

    const minimal = normalizeWikiEditResponse({});
    expect(minimal.ok).toBe(true);
    expect(minimal.status).toBe("saved");
    expect(minimal.published).toBe(false);
    expect(minimal.changed).toBe(true);
    expect(minimal.commit).toBeNull();
    expect(minimal.sync).toBeNull();
    expect(minimal.warnings).toEqual([]);
  });
});

describe("场景本体 API 与数据规范化", () => {
  it("规范化活动本体与候选本体的实体、属性、关系和校验结果", () => {
    const active = normalizeOntologyActiveResponse({
      active: true,
      active_ontology_id: "onto_abc123def456",
      core_ontology_version: "0.1.0",
      core_entity_types: ["Scenario", "Procedure"],
      core_relations: [
        { name: "SCENARIO_USES_PROCEDURE", subject_type: "Scenario", object_type: "Procedure" },
      ],
      ontology: {
        ontology_id: "onto_abc123def456",
        name: "居住证办理场景本体",
        scenario: "办理居住证",
        status: "approved",
        core_entity_types: ["Scenario", "Procedure"],
        entity_types: [
          {
            name: "Applicant",
            label: "申请人",
            properties: [
              {
                name: "applicant_name",
                label: "姓名",
                data_type: "string",
                required: true,
                enum_values: ["A", "", null],
              },
            ],
          },
        ],
        relations: [
          {
            name: "SUBMITS",
            label: "提交",
            subject_type: "Applicant",
            object_type: "Application",
          },
        ],
        approved_at: "2026-12-21T10:00:00Z",
        approved_by: "human_reviewer",
      },
    });
    expect(active.active).toBe(true);
    expect(active.active_ontology_id).toBe("onto_abc123def456");
    expect(active.core_entity_types).toEqual(["Scenario", "Procedure"]);
    expect(active.ontology?.name).toBe("居住证办理场景本体");
    expect(active.ontology?.entity_types[0].properties[0]).toMatchObject({
      name: "applicant_name",
      label: "姓名",
      data_type: "string",
      required: true,
      enum_values: ["A"],
    });
    expect(active.ontology?.relations[0]).toMatchObject({
      name: "SUBMITS",
      subject_type: "Applicant",
      object_type: "Application",
    });

    const candidate = normalizeOntologyCandidate({
      ontology_id: "onto_abc123def456",
      name: "候选",
      scenario: "场景",
      status: "pending",
      is_active: false,
      validation: {
        valid: false,
        issues: [
          "纯字符串问题",
          { code: "unknown_relation_type", path: "relations[0].object_type", message: "未声明类型" },
        ],
      },
      entity_types: [],
      relations: [],
    });
    expect(candidate.status).toBe("pending");
    expect(candidate.is_active).toBe(false);
    expect(candidate.validation.valid).toBe(false);
    expect(candidate.validation.issues).toHaveLength(2);
    expect(candidate.validation.issues[0].message).toBe("纯字符串问题");
    expect(candidate.validation.issues[1]).toMatchObject({
      code: "unknown_relation_type",
      path: "relations[0].object_type",
      message: "未声明类型",
    });

    const inactive = normalizeOntologyActiveResponse({});
    expect(inactive.active).toBe(false);
    expect(inactive.ontology).toBeNull();
    expect(inactive.core_entity_types).toEqual([]);
    expect(inactive.core_relations).toEqual([]);
  });

  it("调用本体生成、编辑与批准端点并发送正确请求体", async () => {
    const mockFetch = vi
      .fn()
      .mockImplementation(async () =>
        new Response(
          JSON.stringify({
            ontology_id: "onto_abc123def456",
            name: "候选本体",
            scenario: "场景",
            status: "pending",
            validation: { valid: true, issues: [] },
            is_active: false,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );
    const client = new WikiApiClient({ baseUrl: "", fetchImpl: mockFetch });

    await client.generateOntology("  场景  ", ["src-a"], "  候选本体  ");
    expect(mockFetch.mock.calls[0][0]).toBe("/api/ontology/generate");
    expect(JSON.parse(mockFetch.mock.calls[0][1].body as string)).toEqual({
      scenario: "场景",
      source_ids: ["src-a"],
      name: "候选本体",
    });

    await client.updateOntologyCandidate("onto_abc123def456", {
      name: "修订名称",
      entity_types: [],
      relations: [],
    });
    expect(mockFetch.mock.calls[1][0]).toBe("/api/ontology/candidates/onto_abc123def456");
    expect(mockFetch.mock.calls[1][1].method).toBe("PUT");
    expect(JSON.parse(mockFetch.mock.calls[1][1].body as string)).toEqual({
      name: "修订名称",
      entity_types: [],
      relations: [],
    });

    await client.createOntologyUpdateDraft("onto_abc123def456");
    expect(mockFetch.mock.calls[2][0]).toBe(
      "/api/ontology/candidates/onto_abc123def456/revise",
    );
    expect(mockFetch.mock.calls[2][1].method).toBe("POST");

    await client.approveOntologyCandidate("onto_abc123def456", true);
    expect(mockFetch.mock.calls[3][0]).toBe(
      "/api/ontology/candidates/onto_abc123def456/approve",
    );
    expect(mockFetch.mock.calls[3][1].method).toBe("POST");
    expect(JSON.parse(mockFetch.mock.calls[3][1].body as string)).toEqual({ apply: true });

    await expect(client.generateOntology("   ", [])).rejects.toMatchObject({
      code: "MISSING_SCENARIO",
      field: "scenario",
    });
    await expect(client.updateOntologyCandidate("  ", {})).rejects.toMatchObject({
      code: "MISSING_ONTOLOGY_ID",
    });
  });
});
