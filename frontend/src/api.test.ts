import { describe, expect, it, vi } from "vitest";
import { ApiClientError, formatEvidenceLocation, WikiApiClient } from "./api";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("WikiApiClient", () => {
  it("通过 DELETE 请求移除草稿资料和知识库", async () => {
    const fetchMock = vi.fn<typeof fetch>(async () => jsonResponse({ id: "kb-1", revision: 2, source_id: "src-1" }));
    const client = new WikiApiClient({ token: "tok", fetchImpl: fetchMock as unknown as typeof fetch });

    await client.deleteDocument("kb-1", "src-1", 4);
    await client.deleteKb("kb-1", 4);

    expect(fetchMock.mock.calls.map(([url, init]) => [url, init?.method])).toEqual([
      ["/api/kb/kb-1/documents/src-1?revision=4", "DELETE"],
      ["/api/kb/kb-1?revision=4", "DELETE"],
    ]);
  });

  it("通过账户密码登录并返回 Bearer token", async () => {
    const fetchMock = vi.fn(async () => jsonResponse({ token: "session-token" }));
    const client = new WikiApiClient({
      token: "",
      fetchImpl: fetchMock as unknown as typeof fetch,
    });

    await expect(client.login("owner", "secret")).resolves.toBe("session-token");
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/auth/login");
    expect(JSON.parse(String(init.body))).toEqual({ account: "owner", password: "secret" });
  });

  it("发送认证头并解析状态与知识库列表", async () => {
    const fetchMock = vi.fn(async () =>
      jsonResponse({
        state: "uninitialized",
        libraries: [{ id: "kb-1", name: "知识库一", state: "uninitialized", active: null, role: "owner" }],
      }),
    );
    const client = new WikiApiClient({
      baseUrl: "http://localhost:8000/",
      apiPrefix: "/api/",
      token: "secret-token",
      fetchImpl: fetchMock as unknown as typeof fetch,
    });

    const status = await client.getStatus();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("http://localhost:8000/api/status");
    expect((init.headers as Record<string, string>).Authorization).toBe("Bearer secret-token");
    expect(status).toEqual({
      state: "uninitialized",
      libraries: [
        { id: "kb-1", name: "知识库一", state: "uninitialized", active: null, role: "owner" },
      ],
    });
  });

  it("创建知识库、保存本体与审核版本时发送正确请求体", async () => {
    const fetchMock = vi.fn(async (url: string) => {
      if (url.endsWith("/kb")) return jsonResponse({ id: "kb-1" });
      if (url.endsWith("/ontology")) {
        return jsonResponse({
          revision: 1,
          ontology: { name: "本体", types: [{ id: "t", name: "T" }], relations: [] },
          affected: { entities: ["e1"], relations: [], pages: ["p1"] },
        });
      }
      return jsonResponse({ revision: 2, ontology_version: "onto-1" });
    });
    const client = new WikiApiClient({
      token: "tok",
      fetchImpl: fetchMock as unknown as typeof fetch,
    });

    await expect(client.createKb("我的库")).resolves.toEqual({ id: "kb-1" });
    const createCall = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(createCall[0]).toBe("/api/kb");
    expect(createCall[1].method).toBe("POST");
    expect(createCall[1].body).toBe(JSON.stringify({ name: "我的库" }));

    const schema = { name: "本体", types: [{ id: "t", name: "T" }], relations: [] };
    const saved = await client.saveOntology("kb-1", 0, schema);
    expect(saved.revision).toBe(1);
    expect(saved.affected).toEqual({ entities: ["e1"], relations: [], pages: ["p1"] });
    const saveCall = fetchMock.mock.calls[1] as unknown as [string, RequestInit];
    expect(saveCall[0]).toBe("/api/kb/kb-1/ontology");
    expect(saveCall[1].method).toBe("PUT");
    expect(JSON.parse(String(saveCall[1].body))).toEqual({ revision: 0, ontology: schema });

    const approved = await client.approveOntology("kb-1", 1);
    expect(approved).toEqual({ revision: 2, ontology_version: "onto-1" });
    const approveCall = fetchMock.mock.calls[2] as unknown as [string, RequestInit];
    expect(approveCall[0]).toBe("/api/kb/kb-1/ontology/approve");
    expect(JSON.parse(String(approveCall[1].body))).toEqual({ revision: 1 });
  });

  it("本体校验遇到 422 时返回校验问题而不是抛出", async () => {
    const fetchMock = vi.fn(async () =>
      jsonResponse({ detail: { valid: false, issues: ["需要本体名称", "至少定义一种实体类型"] } }, 422),
    );
    const client = new WikiApiClient({
      token: "tok",
      fetchImpl: fetchMock as unknown as typeof fetch,
    });
    const result = await client.validateOntology("kb-1", { name: "", types: [] });
    expect(result).toEqual({
      valid: false,
      issues: ["需要本体名称", "至少定义一种实体类型"],
    });
  });

  it("上传资料使用 multipart 表单且不覆盖 Content-Type", async () => {
    const fetchMock = vi.fn(async () => jsonResponse({ id: "doc-1" }));
    const client = new WikiApiClient({
      token: "tok",
      fetchImpl: fetchMock as unknown as typeof fetch,
    });
    const file = new File(["hello"], "notes.txt", { type: "text/plain" });
    await client.uploadDocument("kb-1", file, "读书笔记");

    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/kb/kb-1/documents");
    expect(init.method).toBe("POST");
    expect(init.body).toBeInstanceOf(FormData);
    const headers = init.headers as Record<string, string>;
    expect(headers.Authorization).toBe("Bearer tok");
    expect(headers["Content-Type"]).toBeUndefined();
    const form = init.body as FormData;
    expect(form.get("title")).toBe("读书笔记");
    expect((form.get("file") as File).name).toBe("notes.txt");
  });

  it("候选确认、页面保存和回滚调用对应接口", async () => {
    const fetchMock = vi.fn(async (url: string) => {
      if (url.includes("/candidates/")) return jsonResponse({ revision: 3 });
      if (url.endsWith("/pages")) return jsonResponse({ revision: 4, pages: { p1: { id: "p1", title: "标题", body: "正文", evidence: [] } } });
      return jsonResponse({ active: "rel-0", version: "rel-0", state: "published", epoch: 2 });
    });
    const client = new WikiApiClient({
      token: "tok",
      fetchImpl: fetchMock as unknown as typeof fetch,
    });

    await client.confirmCandidate("kb-1", "cand-1", 2);
    const confirmCall = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(confirmCall[0]).toBe("/api/kb/kb-1/candidates/cand-1/confirm");
    expect(JSON.parse(String(confirmCall[1].body))).toEqual({ revision: 2 });

    const saved = await client.savePages("kb-1", 3, [
      { id: "p1", title: "标题", body: "正文", evidence: [] },
    ]);
    expect(saved.revision).toBe(4);
    expect(saved.pages[0].id).toBe("p1");
    const pagesCall = fetchMock.mock.calls[1] as unknown as [string, RequestInit];
    expect(pagesCall[0]).toBe("/api/kb/kb-1/pages");
    expect(pagesCall[1].method).toBe("PUT");
    expect(JSON.parse(String(pagesCall[1].body))).toEqual({
      revision: 3,
      pages: { p1: { id: "p1", title: "标题", body: "正文", evidence: [] } },
    });

    const rolled = await client.rollback("kb-1", "rel-0");
    expect(rolled).toEqual({ active: "rel-0", version: "rel-0", state: "published", epoch: 2 });
    const rollbackCall = fetchMock.mock.calls[2] as unknown as [string, RequestInit];
    expect(rollbackCall[0]).toBe("/api/kb/kb-1/rollback");
    expect(JSON.parse(String(rollbackCall[1].body))).toEqual({ version: "rel-0" });
  });

  it("归一化问答响应中的证据定位字段", async () => {
    const fetchMock = vi.fn(async () =>
      jsonResponse({
        version: "rel-1",
        answer: "回答内容",
        status: "answered_with_caveats",
        evidence: [
          {
            id: "ev-1",
            source_id: "doc-9",
            document_title: "资料九",
            revision: "v3",
            page_number: 4,
            char_start: 12,
            char_end: 30,
            locator: "第4页 第2段",
            excerpt: "摘录内容",
          },
        ],
        notices: ["需要人工复核"],
      }),
    );
    const client = new WikiApiClient({
      token: "tok",
      fetchImpl: fetchMock as unknown as typeof fetch,
    });
    const result = await client.query("kb-1", "问题是什么？");
    expect(result.version).toBe("rel-1");
    expect(result.answer).toBe("回答内容");
    expect(result.evidence[0]).toMatchObject({
      id: "ev-1",
      documentId: "doc-9",
      documentTitle: "资料九",
      version: "v3",
      page: 4,
      charStart: 12,
      charEnd: 30,
      location: "第4页 第2段",
      quote: "摘录内容",
    });
    const queryCall = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(queryCall[0]).toBe("/api/kb/kb-1/query");
    expect(JSON.parse(String(queryCall[1].body))).toEqual({
      question: "问题是什么？",
      limit: 5,
    });
  });

  it("解析结构化回答 blocks 并保留未知类型供安全忽略", async () => {
    const fetchMock = vi.fn(async () =>
      jsonResponse({
        version: "rel-1",
        answer: "兼容回答",
        evidence: [{ id: "e1", source_id: "doc-1", quote: "证据原文" }],
        blocks: [
          { type: "summary", text: "结构化摘要", evidence_ids: ["e1", 3] },
          { type: "evidence", title: "关键证据", evidence_ids: ["e1"] },
          {
            type: "graph_path",
            version: "rel-1",
            truncated: true,
            nodes: [{ id: "n1", name: "A" }],
            edges: [{ id: "r1", source: "n1", target: "n2", kind: "owns", evidence_ids: ["e1", null] }],
          },
          {
            type: "comparison",
            title: "对比要点",
            columns: ["对比项", "内容", "证据"],
            rows: [{ cells: ["A", "x", "e1"], evidence_ids: ["e1", 2] }],
          },
          {
            type: "table",
            title: "资料要点",
            columns: ["条目", "内容", "证据"],
            rows: [{ cells: ["1", "y", "e1"], evidence_ids: ["e1"] }],
          },
          { type: "future_widget", value: 1 },
        ],
      }),
    );
    const client = new WikiApiClient({
      token: "tok",
      fetchImpl: fetchMock as unknown as typeof fetch,
    });
    const result = await client.query("kb-1", "问题");
    expect(result.blocks).toHaveLength(6);
    expect(result.blocks?.[0]).toMatchObject({
      type: "summary",
      text: "结构化摘要",
      evidence_ids: ["e1"],
    });
    expect(result.blocks?.[1]).toMatchObject({
      type: "evidence",
      title: "关键证据",
      evidence_ids: ["e1"],
    });
    expect(result.blocks?.[2]).toMatchObject({ type: "graph_path", truncated: true });
    const graphBlock = result.blocks?.[2] as { edges?: Array<{ evidence_ids?: string[] }> };
    expect(graphBlock.edges?.[0].evidence_ids).toEqual(["e1"]);
    expect(result.blocks?.[3]).toMatchObject({ type: "comparison", title: "对比要点" });
    const comparisonBlock = result.blocks?.[3] as {
      columns?: string[];
      rows?: Array<{ cells?: string[]; evidence_ids?: string[] }>;
    };
    expect(comparisonBlock.columns).toEqual(["对比项", "内容", "证据"]);
    expect(comparisonBlock.rows?.[0].evidence_ids).toEqual(["e1"]);
    expect(result.blocks?.[4]).toMatchObject({ type: "table", title: "资料要点" });
    expect(result.blocks?.[5]).toMatchObject({ type: "future_widget" });
  });

  it("将 409 修订冲突解析为带版本信息的 ApiClientError", async () => {
    const fetchMock = vi.fn(async () =>
      jsonResponse(
        {
          detail: {
            message: "修订已变更，请刷新并合并后重试",
            revision: 5,
            current_revision: 6,
          },
        },
        409,
      ),
    );
    const client = new WikiApiClient({
      token: "tok",
      fetchImpl: fetchMock as unknown as typeof fetch,
    });
    await expect(
      client.saveOntology("kb-1", 4, { name: "本体", types: [] }),
    ).rejects.toMatchObject({
      name: "ApiClientError",
      status: 409,
      revision: 5,
      currentRevision: 6,
      message: "修订已变更，请刷新并合并后重试",
    });
    await expect(
      client.saveOntology("kb-1", 4, { name: "本体", types: [] }),
    ).rejects.toBeInstanceOf(ApiClientError);
  });

  it("解析候选列表与页面列表的多种响应结构", async () => {
    const fetchMock = vi.fn(async (url: string) => {
      if (url.endsWith("/candidates")) {
        return jsonResponse({
          candidates: [
            {
              candidate_id: "c-1",
              kind: "relation",
              source: "e-1",
              target: "e-2",
              evidence: "原文依据",
            },
          ],
        });
      }
      return jsonResponse({
        revision: 2,
        pages: { p1: { page_id: "p1", title: "页面一", content: "正文", sources: ["doc-1"] } },
      });
    });
    const client = new WikiApiClient({
      token: "tok",
      fetchImpl: fetchMock as unknown as typeof fetch,
    });

    const candidates = await client.listCandidates("kb-1");
    expect(candidates).toHaveLength(1);
    expect(candidates[0]).toMatchObject({
      id: "c-1",
      kind: "relation",
      source: "e-1",
      target: "e-2",
    });
    expect(candidates[0].evidence?.[0].quote).toBe("原文依据");

    const pages = await client.getPages("kb-1");
    expect(pages.revision).toBe(2);
    expect(pages.pages).toHaveLength(1);
    expect(pages.pages[0]).toMatchObject({
      id: "p1",
      title: "页面一",
      body: "正文",
    });
    expect(pages.pages[0].evidence[0].document_id).toBe("doc-1");
  });

  it("归一化候选 provenance 中的引文、文档标识与可读位置", async () => {
    const fetchMock = vi.fn(async () =>
      jsonResponse({
        candidates: [
          {
            id: "cand-1",
            kind: "entity",
            type: "record",
            name: "Record",
            provenance: [
              {
                source_id: "doc-1",
                document_sha256: "abcdef0123456789abcdef",
                chunk_id: "chunk-1",
                char_start: 10,
                char_end: 20,
                page: 2,
                heading: "资料",
                paragraph: 1,
                line_start: 2,
                line_end: 3,
                quote: "Record: Record",
              },
            ],
          },
          {
            id: "cand-2",
            kind: "relation",
            provenance: [
              {
                document_id: "doc-2",
                excerpt: "Group owns Record",
                location: { page: 3, paragraph: 2, char_start: 30, char_end: 45 },
              },
            ],
          },
        ],
      }),
    );
    const client = new WikiApiClient({
      token: "tok",
      fetchImpl: fetchMock as unknown as typeof fetch,
    });

    const candidates = await client.listCandidates("kb-1");
    expect(candidates).toHaveLength(2);
    expect(candidates[0].evidence?.[0]).toMatchObject({
      documentId: "doc-1",
      documentSha256: "abcdef0123456789abcdef",
      quote: "Record: Record",
      location: "第 2 页 · 标题：资料 · 第 1 段 · 行 2-3 · 字符 10-20",
      locator: "第 2 页 · 标题：资料 · 第 1 段 · 行 2-3 · 字符 10-20",
      page: 2,
      heading: "资料",
      paragraph: 1,
      lineStart: 2,
      lineEnd: 3,
      charStart: 10,
      charEnd: 20,
    });
    expect(candidates[1].evidence?.[0]).toMatchObject({
      documentId: "doc-2",
      quote: "Group owns Record",
      location: "第 3 页 · 第 2 段 · 字符 30-45",
      charStart: 30,
      charEnd: 45,
    });
  });

  it("将问答证据 location 对象格式化为页、段与字符区间", async () => {
    const fetchMock = vi.fn(async () =>
      jsonResponse({
        version: "rel-1",
        answer: "回答内容",
        status: "answered",
        evidence: [
          {
            id: "ev-1",
            source_id: "doc-1",
            document_title: "团队手册",
            version: "v1",
            location: {
              page: 2,
              heading: "团队手册",
              paragraph: 1,
              line_start: 1,
              line_end: 3,
              char_start: 10,
              char_end: 42,
            },
            quote: "这是证据原文摘录。",
          },
        ],
      }),
    );
    const client = new WikiApiClient({
      token: "tok",
      fetchImpl: fetchMock as unknown as typeof fetch,
    });

    const result = await client.query("kb-1", "问题");
    expect(result.evidence[0]).toMatchObject({
      documentId: "doc-1",
      documentTitle: "团队手册",
      location: "第 2 页 · 标题：团队手册 · 第 1 段 · 行 1-3 · 字符 10-42",
      page: 2,
      heading: "团队手册",
      paragraph: 1,
      lineStart: 1,
      lineEnd: 3,
      charStart: 10,
      charEnd: 42,
      quote: "这是证据原文摘录。",
    });
    expect(result.evidence[0].location).not.toContain("未提供");
    expect(
      formatEvidenceLocation({
        location: { page: 4, paragraph: "3", char_start: 5, char_end: 9 },
      }),
    ).toBe("第 4 页 · 第 3 段 · 字符 5-9");
  });

  it("为现有资料生成候选时发送 all/revision 或 source_id 并解析返回", async () => {
    const fetchMock = vi.fn(async () =>
      jsonResponse({
        revision: 6,
        count: 1,
        candidates: [
          {
            id: "cand-9",
            kind: "entity",
            name: "Record",
            provenance: [{ source_id: "doc-1", quote: "Record: Record" }],
          },
        ],
      }),
    );
    const client = new WikiApiClient({
      token: "tok",
      fetchImpl: fetchMock as unknown as typeof fetch,
    });

    const allResult = await client.extractCandidates("kb-1", { revision: 5, all: true });
    expect(allResult.revision).toBe(6);
    expect(allResult.count).toBe(1);
    expect(allResult.candidates[0]).toMatchObject({ id: "cand-9", name: "Record" });
    expect(allResult.candidates[0].evidence?.[0]).toMatchObject({
      documentId: "doc-1",
      quote: "Record: Record",
    });
    const allCall = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(allCall[0]).toBe("/api/kb/kb-1/candidates/extract");
    expect(allCall[1].method).toBe("POST");
    expect(JSON.parse(String(allCall[1].body))).toEqual({ revision: 5, all: true });

    await client.extractCandidates("kb-1", { revision: 6, sourceId: "doc-1" });
    const sourceCall = fetchMock.mock.calls[1] as unknown as [string, RequestInit];
    expect(JSON.parse(String(sourceCall[1].body))).toEqual({ revision: 6, source_id: "doc-1" });
  });

  it("查询发布任务并归一化状态与诊断字段", async () => {
    const fetchMock = vi.fn(async () =>
      jsonResponse({
        id: "job-7",
        state: "failed",
        attempts: 2,
        error: "对象存储不可用",
      }),
    );
    const client = new WikiApiClient({
      token: "tok",
      fetchImpl: fetchMock as unknown as typeof fetch,
    });

    const job = await client.getJob("kb-1", "job-7");
    expect(job).toMatchObject({
      id: "job-7",
      state: "failed",
      attempts: 2,
      error: "对象存储不可用",
    });
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/kb/kb-1/jobs/job-7");
    expect(init.method ?? "GET").toBe("GET");
  });
});


describe('published original source', () => {
  it('loads a source revision using the cited release and document ids', async () => {
    const fetchMock = vi.fn(async (_url: string) => jsonResponse({
      version: 'release-1', source_id: 'doc-1', sha256: 'abc', title: 'Notes', text: 'Original source text',
    }));
    const client = new WikiApiClient({ baseUrl: 'http://localhost:8000', apiPrefix: '/api', token: 'reader', fetchImpl: fetchMock as unknown as typeof fetch });
    const source = await client.getPublishedSource('kb-1', 'release-1', 'doc-1');
    expect(source.text).toBe('Original source text');
    expect(fetchMock.mock.calls[0]?.[0]).toBe('http://localhost:8000/api/kb/kb-1/releases/release-1/documents/doc-1');
  });

describe("WikiApiClient 候选拒绝契约", () => {
  it("rejectCandidate 发送整数 revision 与可选裁剪后的 reason", async () => {
    const fetchMock = vi.fn(async () => jsonResponse({ revision: 8, candidate: { id: "cand/1", status: "rejected" } }));
    const client = new WikiApiClient({
      token: "tok",
      fetchImpl: fetchMock as unknown as typeof fetch,
    });

    await client.rejectCandidate("kb-1", "cand/1", 7, "  重复抽取  ");
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/kb/kb-1/candidates/cand%2F1/reject");
    expect(init.method).toBe("POST");
    expect(JSON.parse(String(init.body))).toEqual({ revision: 7, reason: "重复抽取" });

    await client.rejectCandidate("kb-1", "cand-2", 8, "   ");
    const [, init2] = fetchMock.mock.calls[1] as unknown as [string, RequestInit];
    expect(JSON.parse(String(init2.body))).toEqual({ revision: 8 });

    await client.rejectCandidate("kb-1", "cand-3", 9);
    const [, init3] = fetchMock.mock.calls[2] as unknown as [string, RequestInit];
    expect(JSON.parse(String(init3.body))).toEqual({ revision: 9 });
  });
});
});
