import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ApiClientError, type WikiApiClient } from "./api";
import { WikiPanel, buildWikiMetadata, safeExternalUrl } from "./components/WikiPanel";
import type {
  WikiEditResponse,
  WikiPageDetail,
  WikiPagesResponse,
  WikiPageSummary,
} from "./types";

function makeSummary(index: number, overrides: Partial<WikiPageSummary> = {}): WikiPageSummary {
  const id = `src_page_${String(index).padStart(3, "0")}`;
  return {
    page_id: id,
    title: `示例法规第 ${index} 号`,
    page_type: "source",
    path: `sources/${id}.md`,
    summary: `第 ${index} 号法规摘要`,
    source_id: id,
    ...overrides,
  };
}

function makeListResponse(
  items: WikiPageSummary[],
  overrides: Partial<WikiPagesResponse> = {},
): WikiPagesResponse {
  return {
    items,
    total: items.length,
    index_version: "idx-2026-01",
    wiki_revision: "f3ffb4d999",
    ...overrides,
  };
}

function makeDetail(overrides: Partial<WikiPageDetail> = {}): WikiPageDetail {
  const pageId = overrides.page_id ?? "src_000f9813ef7e";
  return {
    page_id: pageId,
    title: "最高人民法院关于审理政府信息公开行政案件适用法律若干问题的解释",
    page_type: "source",
    path: `sources/${pageId}.md`,
    frontmatter: {
      id: pageId,
      type: "source",
      title: "最高人民法院关于审理政府信息公开行政案件适用法律若干问题的解释",
      regulation_title: "最高人民法院关于审理政府信息公开行政案件适用法律若干问题的解释",
      document_type: "judicial_interpretation",
      issuing_authority: "最高人民法院",
      jurisdiction: "national",
      publication_date: "2025-05-19",
      effective_from: "2025-06-01",
      effective_to: null,
      validity_status: "effective",
      official_url: "https://flk.npc.gov.cn/detail?bbbs=ff80818197ef49f7019806db5eea4016",
      source_id: pageId,
      provision_count: 15,
    },
    body: "# 标题\n\n第一条　公民、法人或者其他组织认为下列涉政府信息公开行为侵犯其合法权益的，依法提起行政诉讼的，人民法院应当受理。",
    wikilinks: ["concepts/政府信息公开", "procedures/政府信息公开申请"],
    claims: [
      {
        claim_id: "clm_da6f3169ccde",
        text: "第一条　公民、法人或者其他组织认为下列行为侵犯其合法权益的，人民法院应当受理。",
        status: "supported",
        provision_number: "第一条",
        validity: { status: "effective", effective_from: "2025-06-01" },
        evidence: [
          {
            evidence_id: "ev-1",
            source_id: pageId,
            regulation_name: "最高人民法院关于审理政府信息公开行政案件适用法律若干问题的解释",
            provision_number: "第一条",
            official_url: "https://flk.npc.gov.cn/detail?bbbs=ff80818197ef49f7019806db5eea4016",
            location_text: "第一条, paragraph 5",
            excerpt: "第一条　公民、法人或者其他组织认为下列行为侵犯其合法权益的，人民法院应当受理。",
          },
        ],
      },
    ],
    index_version: "idx-2026-01",
    wiki_revision: "f3ffb4d999",
    ...overrides,
  };
}

function makeEditResponse(overrides: Partial<WikiEditResponse> = {}): WikiEditResponse {
  const pageId = overrides.page_id ?? "src_000f9813ef7e";
  return {
    ok: true,
    status: "saved",
    page_id: pageId,
    page_type: "source",
    title: "最高人民法院关于审理政府信息公开行政案件适用法律若干问题的解释",
    updated_path: `data/wiki/sources/${pageId}.md`,
    page_path: `sources/${pageId}.md`,
    changed: true,
    published: false,
    wiki_revision: "f3ffb4d999",
    working_tree_revision: "f3ffb4d999",
    index_version: "idx-2026-01",
    active_index_version: "idx-2026-01",
    content_sha256: "a".repeat(64),
    body_sha256: "b".repeat(64),
    compile: {
      ok: true,
      status: "validated",
      protected_generated_blocks: ["metadata", "provisions", "claims", "related"],
    },
    commit: null,
    sync: null,
    warnings: [],
    ...overrides,
  };
}

function makeMockClient(overrides: Partial<Record<keyof WikiApiClient, unknown>> = {}) {
  const client = {
    listWikiPages: vi.fn().mockResolvedValue(makeListResponse([makeSummary(1), makeSummary(2)])),
    getWikiPage: vi.fn().mockResolvedValue(makeDetail()),
    saveWikiPage: vi.fn(),
    syncWikiPage: vi.fn(),
    ...overrides,
  };
  return {
    client: client as unknown as WikiApiClient,
    listWikiPages: client.listWikiPages as ReturnType<typeof vi.fn>,
    getWikiPage: client.getWikiPage as ReturnType<typeof vi.fn>,
    saveWikiPage: client.saveWikiPage as ReturnType<typeof vi.fn>,
    syncWikiPage: client.syncWikiPage as ReturnType<typeof vi.fn>,
  };
}

describe("WikiPanel 知识 Wiki 页面", () => {
  it("加载并展示页面列表、总数、索引版本与中文页面类型，主要文案为中文", async () => {
    const { client, listWikiPages } = makeMockClient();
    render(<WikiPanel apiClient={client} />);

    expect(screen.getByRole("heading", { name: "知识 Wiki 页面" })).toBeInTheDocument();
    expect(screen.queryByTestId("wiki-value-panel")).not.toBeInTheDocument();
    expect(document.body.textContent ?? "").not.toMatch(/人读人改|像改 Word|在线编辑/);
    expect(screen.getByText(/正在加载知识 Wiki 页面/)).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getAllByTestId("wiki-page-item")).toHaveLength(2);
    });

    expect(listWikiPages).toHaveBeenCalledWith({ query: "", pageType: "", limit: 100 });
    const meta = screen.getByTestId("wiki-list-meta");
    expect(meta).toHaveTextContent("共 2 页");
    expect(meta).toHaveTextContent("idx-2026-01");
    expect(meta).toHaveTextContent("f3ffb4d999");
    expect(screen.getByText("示例法规第 1 号")).toBeInTheDocument();
    expect(screen.getByText("示例法规第 2 号")).toBeInTheDocument();
    expect(screen.getAllByText("法规原文").length).toBeGreaterThanOrEqual(2);

    // 主要可见文案应为中文（不含旧版英文标题/控件）
    const text = document.body.textContent ?? "";
    for (const english of [
      "Ask the Knowledge Wiki",
      "Local File Import",
      "Sync & Index Status",
      "Search",
      "Clear",
      "Next",
      "Previous",
      "Loading",
    ]) {
      expect(text).not.toContain(english);
    }
    expect(text).toMatch(/[知识库页面搜索筛选共索引版本]/);
  });

  it("可分页浏览 91 个页面，并加载超出首批数量的全部页面", async () => {
    const items = Array.from({ length: 91 }, (_, idx) => makeSummary(idx + 1));
    const listWikiPages = vi
      .fn()
      .mockResolvedValueOnce(makeListResponse(items.slice(0, 50), { total: 91 }))
      .mockResolvedValueOnce(makeListResponse(items, { total: 91 }));
    const { client } = makeMockClient({ listWikiPages });
    const user = userEvent.setup();
    render(<WikiPanel apiClient={client} />);

    await waitFor(() => {
      expect(screen.getAllByTestId("wiki-page-item")).toHaveLength(20);
    });
    expect(screen.getByTestId("wiki-list-meta")).toHaveTextContent("共 91 页");
    expect(screen.getByTestId("wiki-truncated")).toHaveTextContent("当前已加载 50 / 共 91 页");
    expect(screen.getByTestId("wiki-page-list")).not.toHaveTextContent("示例法规第 21 号");

    const pager = screen.getByTestId("wiki-pagination");
    expect(pager).toHaveTextContent("第 1 / 3 页");
    expect(within(pager).getByRole("button", { name: "上一页" })).toBeDisabled();

    await user.click(within(pager).getByRole("button", { name: "下一页" }));
    expect(pager).toHaveTextContent("第 2 / 3 页");
    expect(screen.getByText("示例法规第 21 号")).toBeInTheDocument();
    expect(screen.queryByText("示例法规第 1 号")).not.toBeInTheDocument();

    await user.click(within(pager).getByRole("button", { name: "下一页" }));
    expect(pager).toHaveTextContent("第 3 / 3 页");
    expect(screen.getByText("示例法规第 41 号")).toBeInTheDocument();
    expect(within(pager).getByRole("button", { name: "下一页" })).toBeDisabled();

    // 加载全部 91 页：请求更大的 limit，并移除截断提示
    await user.click(screen.getByRole("button", { name: "加载全部（91 页）" }));
    await waitFor(() => {
      expect(listWikiPages).toHaveBeenLastCalledWith({ query: "", pageType: "", limit: 100 });
    });
    await waitFor(() => {
      expect(screen.queryByTestId("wiki-truncated")).not.toBeInTheDocument();
    });
    // 91 页 / 每页 20 条 = 5 页
    expect(screen.getByTestId("wiki-pagination")).toHaveTextContent("第 3 / 5 页");
  });

  it("支持按关键词搜索、按页面类型筛选，并可清除条件", async () => {
    const { client, listWikiPages } = makeMockClient();
    const user = userEvent.setup();
    render(<WikiPanel apiClient={client} />);

    await waitFor(() => {
      expect(screen.getAllByTestId("wiki-page-item")).toHaveLength(2);
    });

    const input = screen.getByTestId("wiki-search-input");
    await user.type(input, "行政复议");
    await user.click(screen.getByRole("button", { name: "搜索" }));

    await waitFor(() => {
      expect(listWikiPages).toHaveBeenLastCalledWith({
        query: "行政复议",
        pageType: "",
        limit: 100,
      });
    });

    await user.selectOptions(screen.getByTestId("wiki-type-filter"), "source");
    await waitFor(() => {
      expect(listWikiPages).toHaveBeenLastCalledWith({
        query: "行政复议",
        pageType: "source",
        limit: 100,
      });
    });
    await waitFor(() => {
      expect(screen.getByTestId("wiki-list-meta")).toHaveTextContent("已应用搜索 / 筛选条件");
    });

    await user.click(screen.getByRole("button", { name: "清除" }));
    await waitFor(() => {
      expect(listWikiPages).toHaveBeenLastCalledWith({ query: "", pageType: "", limit: 100 });
    });
    expect((screen.getByTestId("wiki-search-input") as HTMLInputElement).value).toBe("");
    expect((screen.getByTestId("wiki-type-filter") as HTMLSelectElement).value).toBe("");
  });

  it("点击条目加载详情：展示元数据、官方来源链接、wikilinks、条款与正文，并可返回列表及跳转关联页", async () => {
    const detail = makeDetail({ page_id: "src_page_001" });
    const linkedDetail = makeDetail({
      page_id: "concepts/政府信息公开",
      title: "政府信息公开（概念页）",
      page_type: "concept",
      path: "concepts/政府信息公开.md",
      frontmatter: { id: "concepts/政府信息公开", type: "concept", title: "政府信息公开（概念页）", summary: "概念页摘要" },
      body: "概念页正文内容",
      wikilinks: [],
      claims: [],
    });
    const getWikiPage = vi.fn().mockImplementation(async (pageId: string) =>
      pageId === detail.page_id ? detail : linkedDetail,
    );
    const { client } = makeMockClient({ getWikiPage });
    const user = userEvent.setup();
    render(<WikiPanel apiClient={client} />);

    await waitFor(() => {
      expect(screen.getAllByTestId("wiki-page-item")).toHaveLength(2);
    });
    await user.click(screen.getAllByTestId("wiki-page-item")[0]);

    await waitFor(() => {
      expect(screen.getByTestId("wiki-detail")).toHaveTextContent(detail.title);
    });
    expect(getWikiPage).toHaveBeenCalledWith("src_page_001");

    const metadata = screen.getByTestId("wiki-metadata");
    expect(metadata).toHaveTextContent("法规名称");
    expect(metadata).toHaveTextContent("发布机关");
    expect(metadata).toHaveTextContent("最高人民法院");
    expect(metadata).toHaveTextContent("效力状态");
    expect(metadata).toHaveTextContent("现行有效");
    expect(metadata).toHaveTextContent("效力起始日期");
    expect(metadata).toHaveTextContent("2025-06-01");
    expect(metadata).toHaveTextContent("发布日期");
    expect(metadata).toHaveTextContent("司法解释");
    expect(metadata).toHaveTextContent("国家（中国）");

    const officialLink = screen.getByRole("link", { name: "访问官方来源 ↗" });
    expect(officialLink).toHaveAttribute(
      "href",
      "https://flk.npc.gov.cn/detail?bbbs=ff80818197ef49f7019806db5eea4016",
    );
    expect(officialLink).toHaveAttribute("target", "_blank");
    expect(officialLink).toHaveAttribute("rel", "noopener noreferrer");

    const wikilinks = screen.getByTestId("wiki-wikilinks");
    expect(wikilinks).toHaveTextContent("关联页面（2）");
    expect(within(wikilinks).getByRole("button", { name: "concepts/政府信息公开" })).toBeInTheDocument();

    const claim = screen.getByTestId("wiki-claim");
    expect(claim).toHaveTextContent("第一条");
    expect(claim).toHaveTextContent("第一条 公民、法人或者其他组织认为下列行为侵犯其合法权益的，人民法院应当受理。");
    expect(claim).toHaveTextContent("最高人民法院关于审理政府信息公开行政案件适用法律若干问题的解释");
    expect(claim).toHaveTextContent("官方来源 ↗");

    expect(screen.getByTestId("wiki-body")).toHaveTextContent("第一条 公民、法人或者其他组织认为下列涉政府信息公开行为");

    // 点击 wikilink 打开关联页面
    await user.click(within(wikilinks).getByRole("button", { name: "concepts/政府信息公开" }));
    await waitFor(() => {
      expect(getWikiPage).toHaveBeenLastCalledWith("concepts/政府信息公开");
    });
    await waitFor(() => {
      expect(screen.getByTestId("wiki-detail")).toHaveTextContent("政府信息公开（概念页）");
    });
    expect(screen.getByTestId("wiki-detail")).toHaveTextContent("概念页正文内容");

    // 返回列表后列表仍在
    await user.click(screen.getByTestId("wiki-back"));
    expect(screen.getByTestId("wiki-page-list")).toBeInTheDocument();
    expect(screen.getAllByTestId("wiki-page-item")).toHaveLength(2);
  });

  it("正文与元数据按纯文本渲染，不执行或注入 HTML，危险链接不会被渲染为可点击链接", async () => {
    const maliciousBody =
      '<img src="x" onerror="window.__xss=1"> <script>window.__xss=2</script> <a href="javascript:alert(1)">危险链接</a>';
    const detail = makeDetail({
      page_id: "src_page_001",
      title: "注入测试页面",
      body: maliciousBody,
      frontmatter: {
        id: "src_xss",
        type: "source",
        title: "注入测试页面",
        official_url: "javascript:alert(1)",
        regulation_title: "注入测试法规",
        issuing_authority: "测试机关",
      },
      claims: [
        {
          claim_id: "clm_xss",
          text: '声明中包含 <img src=x onerror="window.__xss=3"> 标签',
          status: "supported",
          evidence: [
            {
              evidence_id: "ev-xss",
              regulation_name: "注入测试法规",
              excerpt: "原文 <script>alert(1)</script> 片段",
              official_url: "javascript:alert(2)",
            },
          ],
        },
      ],
    });
    const { client } = makeMockClient({ getWikiPage: vi.fn().mockResolvedValue(detail) });
    const user = userEvent.setup();
    const { container } = render(<WikiPanel apiClient={client} />);

    await waitFor(() => {
      expect(screen.getAllByTestId("wiki-page-item")).toHaveLength(2);
    });
    await user.click(screen.getAllByTestId("wiki-page-item")[0]);

    await waitFor(() => {
      expect(screen.getByTestId("wiki-detail")).toHaveTextContent("注入测试页面");
    });

    const body = screen.getByTestId("wiki-body");
    // 原始 HTML 以纯文本形式呈现
    expect(body).toHaveTextContent('<img src="x" onerror="window.__xss=1">');
    expect(body).toHaveTextContent("<script>window.__xss=2</script>");
    // 未真正创建危险元素
    expect(body.querySelector("img")).toBeNull();
    expect(body.querySelector("script")).toBeNull();
    expect(body.querySelector("a")).toBeNull();
    expect(container.querySelector("script")).toBeNull();
    // 详情与条款中的危险链接不会成为可点击的 javascript: 链接
    const links = screen.queryAllByRole("link");
    for (const link of links) {
      expect(link.getAttribute("href") ?? "").not.toMatch(/^javascript:/i);
    }
    expect(screen.queryByRole("link", { name: "访问官方来源 ↗" })).not.toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "官方来源 ↗" })).not.toBeInTheDocument();
  });

  it("列表加载失败（后端离线/404）时以中文显示错误并可重试", async () => {
    const listWikiPages = vi
      .fn()
      .mockRejectedValueOnce(
        new ApiClientError("无法连接本地后端 API：Failed to fetch。请确认 FastAPI 服务已启动。", {
          status: 0,
          stage: "network",
          code: "BACKEND_UNREACHABLE",
        }),
      )
      .mockResolvedValueOnce(makeListResponse([makeSummary(1)]));
    const { client } = makeMockClient({ listWikiPages });
    const user = userEvent.setup();
    render(<WikiPanel apiClient={client} />);

    await waitFor(() => {
      expect(screen.getByTestId("wiki-list-error")).toBeInTheDocument();
    });
    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent("加载知识 Wiki 页面失败：");
    expect(alert).toHaveTextContent("无法连接后端服务，知识 Wiki 暂不可用");
    expect(screen.getByTestId("wiki-list-error")).toHaveTextContent("请确认本地后端服务已启动后重试");

    await user.click(within(screen.getByTestId("wiki-list-error")).getByRole("button", { name: "重试" }));
    await waitFor(() => {
      expect(screen.getAllByTestId("wiki-page-item")).toHaveLength(1);
    });
    expect(screen.queryByTestId("wiki-list-error")).not.toBeInTheDocument();

    // 404：接口尚未启用时给出明确中文提示
    listWikiPages.mockRejectedValueOnce(
      new ApiClientError("Not Found", { status: 404 }),
    );
    await user.click(screen.getByRole("button", { name: "搜索" }));
    await waitFor(() => {
      expect(screen.getByTestId("wiki-list-error")).toHaveTextContent(
        "知识 Wiki 页面接口不可用（404）。请确认后端已启用 Wiki 页面接口。",
      );
    });
  });

  it("空列表与无匹配结果分别显示中文空态提示", async () => {
    const listWikiPages = vi
      .fn()
      .mockResolvedValueOnce(makeListResponse([], { total: 0 }))
      .mockResolvedValueOnce(makeListResponse([], { total: 0 }));
    const { client } = makeMockClient({ listWikiPages });
    const user = userEvent.setup();
    render(<WikiPanel apiClient={client} />);

    await waitFor(() => {
      expect(screen.getByTestId("wiki-empty")).toHaveTextContent("暂无知识 Wiki 页面");
    });
    expect(screen.getByTestId("wiki-empty")).toHaveTextContent("请确认已导入资料并完成索引同步");

    await user.type(screen.getByTestId("wiki-search-input"), "不存在的关键词");
    await user.click(screen.getByRole("button", { name: "搜索" }));
    await waitFor(() => {
      expect(screen.getByTestId("wiki-empty")).toHaveTextContent(
        "没有找到匹配的页面，请调整关键词或页面类型筛选后重试。",
      );
    });
  });

  it("详情加载 404 时显示中文错误，支持重试与返回列表", async () => {
    const getWikiPage = vi
      .fn()
      .mockRejectedValueOnce(new ApiClientError("Wiki page not found", { status: 404 }))
      .mockResolvedValueOnce(makeDetail());
    const { client } = makeMockClient({ getWikiPage });
    const user = userEvent.setup();
    render(<WikiPanel apiClient={client} />);

    await waitFor(() => {
      expect(screen.getAllByTestId("wiki-page-item")).toHaveLength(2);
    });
    await user.click(screen.getAllByTestId("wiki-page-item")[0]);

    await waitFor(() => {
      expect(screen.getByTestId("wiki-detail-error")).toBeInTheDocument();
    });
    expect(screen.getByTestId("wiki-detail-error")).toHaveTextContent(
      "未找到该知识 Wiki 页面（可能已被移除，或索引尚未同步）。",
    );
    expect(screen.getByTestId("wiki-detail-error")).toHaveTextContent("无法加载页面详情：");

    await user.click(within(screen.getByTestId("wiki-detail-error")).getByRole("button", { name: "重试" }));
    await waitFor(() => {
      expect(screen.getByTestId("wiki-detail")).toHaveTextContent(
        "最高人民法院关于审理政府信息公开行政案件适用法律若干问题的解释",
      );
    });
    expect(getWikiPage).toHaveBeenCalledTimes(2);

    await user.click(screen.getByTestId("wiki-back"));
    expect(screen.getByTestId("wiki-page-list")).toBeInTheDocument();
  });

  it("详情为空数据（无元数据/条款/正文/关联页）时展示中文提示", async () => {
    const emptyDetail = makeDetail({
      page_id: "concept_empty",
      title: "空页面",
      page_type: "concept",
      path: "concepts/empty.md",
      frontmatter: { id: "concept_empty", type: "concept", title: "空页面" },
      body: "",
      wikilinks: [],
      claims: [],
    });
    const { client } = makeMockClient({ getWikiPage: vi.fn().mockResolvedValue(emptyDetail) });
    const user = userEvent.setup();
    render(<WikiPanel apiClient={client} />);

    await waitFor(() => {
      expect(screen.getAllByTestId("wiki-page-item")).toHaveLength(2);
    });
    await user.click(screen.getAllByTestId("wiki-page-item")[0]);

    await waitFor(() => {
      expect(screen.getByTestId("wiki-detail")).toHaveTextContent("空页面");
    });
    expect(screen.getByTestId("wiki-detail")).toHaveTextContent("该页面没有可展示的元数据字段。");
    expect(screen.getByTestId("wiki-detail")).toHaveTextContent("该页面没有结构化条款或声明。");
    expect(screen.getByTestId("wiki-detail")).toHaveTextContent("该页面没有正文内容。");
    expect(screen.queryByTestId("wiki-wikilinks")).not.toBeInTheDocument();
  });
  it("详情页展示页面路径、索引版本、来源与正文元数据，并提供真实的编辑此页入口", async () => {
    const detail = makeDetail({ page_id: "src_page_001", path: "sources/src_page_001.md" });
    const { client } = makeMockClient({ getWikiPage: vi.fn().mockResolvedValue(detail) });
    const user = userEvent.setup();
    render(<WikiPanel apiClient={client} />);

    await waitFor(() => {
      expect(screen.getAllByTestId("wiki-page-item")).toHaveLength(2);
    });
    await user.click(screen.getAllByTestId("wiki-page-item")[0]);

    await waitFor(() => {
      expect(screen.getByTestId("wiki-detail")).toHaveTextContent(detail.title);
    });

    const detailView = screen.getByTestId("wiki-detail");
    expect(detailView).toHaveTextContent("页面标识：src_page_001");
    expect(detailView).toHaveTextContent("页面路径：sources/src_page_001.md");
    expect(detailView).toHaveTextContent("索引版本：idx-2026-01");
    expect(detailView).toHaveTextContent("Wiki 修订：f3ffb4d999");
    expect(detailView).toHaveTextContent("来源编号");
    expect(screen.getByRole("link", { name: "访问官方来源 ↗" })).toHaveAttribute(
      "href",
      "https://flk.npc.gov.cn/detail?bbbs=ff80818197ef49f7019806db5eea4016",
    );
    expect(screen.getByTestId("wiki-body")).toHaveTextContent("第一条");

    // 真实的“编辑此页”入口，且不再有虚假说明卡或待接入文案
    expect(screen.getByRole("button", { name: "编辑此页" })).toBeInTheDocument();
    expect(screen.queryByTestId("wiki-edit-guide")).not.toBeInTheDocument();
    expect(screen.queryByTestId("wiki-edit-status")).not.toBeInTheDocument();
    expect(detailView.textContent ?? "").not.toMatch(/待接入|在线编辑|像改 Word|编辑说明/);
  });

  it("详情页缺少 Markdown 路径时仍展示页面标识与版本，并允许发起编辑", async () => {
    const detail = makeDetail({ page_id: "concept_no_path", path: "", claims: [], wikilinks: [] });
    const { client } = makeMockClient({ getWikiPage: vi.fn().mockResolvedValue(detail) });
    const user = userEvent.setup();
    render(<WikiPanel apiClient={client} />);

    await waitFor(() => {
      expect(screen.getAllByTestId("wiki-page-item")).toHaveLength(2);
    });
    await user.click(screen.getAllByTestId("wiki-page-item")[0]);
    await waitFor(() => {
      expect(screen.getByTestId("wiki-detail")).toHaveTextContent(detail.title);
    });

    const detailView = screen.getByTestId("wiki-detail");
    expect(detailView).toHaveTextContent("页面标识：concept_no_path");
    expect(detailView).toHaveTextContent("索引版本：idx-2026-01");
    expect(detailView).not.toHaveTextContent("页面路径：");
    expect(screen.getByTestId("wiki-edit-toggle")).toHaveTextContent("编辑此页");
    expect(detailView.textContent ?? "").not.toMatch(/在线编辑|未返回 Markdown 路径|编辑说明/);
  });
});

describe("WikiPanel 页面编辑、保存与同步", () => {
  async function openDetailAndEdit(
    user: ReturnType<typeof userEvent.setup>,
    opts: { detail?: WikiPageDetail; overrides?: Partial<Record<keyof WikiApiClient, unknown>> } = {},
  ) {
    const detail = opts.detail ?? makeDetail({ page_id: "src_page_001" });
    const mocks = makeMockClient({
      getWikiPage: vi.fn().mockResolvedValue(detail),
      ...opts.overrides,
    });
    render(<WikiPanel apiClient={mocks.client} />);
    await waitFor(() => {
      expect(screen.getAllByTestId("wiki-page-item")).toHaveLength(2);
    });
    await user.click(screen.getAllByTestId("wiki-page-item")[0]);
    await waitFor(() => {
      expect(screen.getByTestId("wiki-detail")).toHaveTextContent(detail.title);
    });
    await user.click(screen.getByTestId("wiki-edit-toggle"));
    await waitFor(() => {
      expect(screen.getByTestId("wiki-edit-form")).toBeInTheDocument();
    });
    return { detail, mocks };
  }

  it("点击编辑将 Wiki 正文加载进 textarea，可修改正文并填写提交说明", async () => {
    const user = userEvent.setup();
    const { detail } = await openDetailAndEdit(user);

    const textarea = screen.getByTestId("wiki-edit-body") as HTMLTextAreaElement;
    expect(textarea.value).toBe(detail.body);
    expect(screen.getByLabelText("Wiki 正文（Markdown）")).toBe(textarea);

    const newBody = `${detail.body}\n\n人工复核备注：请核对受理条件。`;
    await user.clear(textarea);
    await user.type(textarea, newBody);
    expect(textarea.value).toBe(newBody);

    const commitInput = screen.getByTestId("wiki-edit-commit-message") as HTMLInputElement;
    expect(screen.getByLabelText("提交说明")).toBe(commitInput);
    await user.type(commitInput, "补充人工复核备注");
    expect(commitInput.value).toBe("补充人工复核备注");

    expect(screen.getByRole("button", { name: "仅保存" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "保存并同步" })).toBeEnabled();
    expect(screen.getByTestId("wiki-branch-pr-hint")).toHaveTextContent("Pull Request");
    expect(screen.queryByTestId("wiki-publish")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /编辑说明|在线编辑/ })).not.toBeInTheDocument();
  });

  it("仅保存调用真实 PUT（sync=false），显示工作区保存/commit 状态并出现发布按钮", async () => {
    const user = userEvent.setup();
    const savedResponse = makeEditResponse({
      status: "saved",
      published: false,
      commit: null,
      sync: null,
      content_sha256: "c".repeat(64),
      warnings: ["Saved to the working tree but not committed or published."],
    });
    const saveWikiPage = vi.fn().mockResolvedValue(savedResponse);
    const { mocks, detail } = await openDetailAndEdit(user, {
      overrides: { saveWikiPage },
    });

    const textarea = screen.getByTestId("wiki-edit-body");
    const newBody = `${detail.body}\n\n人工复核备注：仅保存。`;
    await user.clear(textarea);
    await user.type(textarea, newBody);
    await user.type(screen.getByTestId("wiki-edit-commit-message"), "补充复核备注");
    await user.click(screen.getByTestId("wiki-save"));

    await waitFor(() => {
      expect(saveWikiPage).toHaveBeenCalledTimes(1);
    });
    expect(saveWikiPage).toHaveBeenCalledWith({
      pageId: detail.page_id,
      body: newBody,
      commitMessage: "补充复核备注",
      sync: false,
      expectedSha256: null,
    });

    const status = await screen.findByTestId("wiki-edit-status");
    expect(status).toHaveTextContent("已保存到工作区，尚未提交或发布到活动索引。");
    expect(status).toHaveTextContent("提交状态：仅保存到工作区文件，尚未创建 Git 提交。");
    expect(status).toHaveTextContent("活动索引 Wiki 修订：f3ffb4d999");
    expect(status).toHaveTextContent("活动索引版本：idx-2026-01");
    expect(screen.getByTestId("wiki-edit-warnings")).toHaveTextContent(
      "Saved to the working tree but not committed or published.",
    );
    expect(screen.getByTestId("wiki-publish")).toHaveTextContent("发布此修改 / 同步到活动索引");
    expect(screen.getByTestId("wiki-edit-form")).toBeInTheDocument();
    // 仅保存不刷新活动索引详情/列表
    expect(mocks.getWikiPage).toHaveBeenCalledTimes(1);
    expect(mocks.listWikiPages).toHaveBeenCalledTimes(1);
    expect(mocks.syncWikiPage).not.toHaveBeenCalled();
  });

  it("保存并同步调用真实 PUT（sync=true），提交到编辑分支并提示通过 Pull Request 合并后再发布", async () => {
    const user = userEvent.setup();
    const detail = makeDetail({ page_id: "src_page_001" });
    const newBody = `${detail.body}\n\n人工复核备注：提交到分支。`;
    const branch = "wiki-edit/sources-src_page_001-20261219-010101";
    const newRevision = "branchrev5f8a9";
    const branchResponse = makeEditResponse({
      page_id: detail.page_id,
      status: "committed",
      published: false,
      changed: true,
      branch,
      pull_request_required: true,
      wiki_revision: "f3ffb4d999",
      working_tree_revision: newRevision,
      index_version: "idx-2026-01",
      active_index_version: "idx-2026-01",
      commit: {
        committed: true,
        revision: newRevision,
        paths: ["data/wiki/sources/src_page_001.md"],
        message: "补充复核备注",
        branch,
      },
      sync: null,
      warnings: [`修改已提交到编辑分支 ${branch}（revision ${newRevision}），尚未发布。`],
    });
    const saveWikiPage = vi.fn().mockResolvedValue(branchResponse);
    const { mocks } = await openDetailAndEdit(user, {
      overrides: { saveWikiPage },
    });

    const textarea = screen.getByTestId("wiki-edit-body");
    await user.clear(textarea);
    await user.type(textarea, newBody);
    await user.type(screen.getByTestId("wiki-edit-commit-message"), "补充复核备注");
    await user.click(screen.getByTestId("wiki-save-and-sync"));

    await waitFor(() => {
      expect(saveWikiPage).toHaveBeenCalledTimes(1);
    });
    expect(saveWikiPage).toHaveBeenCalledWith({
      pageId: detail.page_id,
      body: newBody,
      commitMessage: "补充复核备注",
      sync: true,
      expectedSha256: null,
    });

    const status = await screen.findByTestId("wiki-edit-status");
    expect(status).toHaveTextContent(
      `修改已提交到编辑分支 ${branch}，尚未发布。请通过 Pull Request 合并到主分支后再发布。`,
    );
    expect(status).toHaveTextContent(`Git 提交：${newRevision}（分支：${branch}）（补充复核备注）`);
    expect(status).not.toHaveTextContent("同步状态：成功");
    expect(status).toHaveTextContent("活动索引 Wiki 修订：f3ffb4d999");
    expect(status).toHaveTextContent("活动索引版本：idx-2026-01");
    expect(screen.getByTestId("wiki-edit-warnings")).toHaveTextContent(branch);
    expect(screen.getByTestId("wiki-edit-form")).toBeInTheDocument();
    // 仅提交分支时不刷新活动索引详情/列表
    expect(mocks.getWikiPage).toHaveBeenCalledTimes(1);
    expect(mocks.listWikiPages).toHaveBeenCalledTimes(1);
    expect(mocks.syncWikiPage).not.toHaveBeenCalled();
  });

  it("无远端直接提交主分支但未发布时不提示 Pull Request", async () => {
    const user = userEvent.setup();
    const detail = makeDetail({ page_id: "src_page_001" });
    const newBody = `${detail.body}\n\n无远端直接提交主分支。`;
    const newRevision = "mainrev123456";
    const mainResponse = makeEditResponse({
      page_id: detail.page_id,
      status: "committed",
      published: false,
      changed: true,
      branch: "main",
      pull_request_required: false,
      working_tree_revision: newRevision,
      commit: {
        committed: true,
        revision: newRevision,
        paths: ["data/wiki/sources/src_page_001.md"],
        message: "直接提交主分支",
        branch: "main",
      },
      warnings: ["未检测到 Git 远端：修改已直接提交到主分支 'main'。"],
    });
    const saveWikiPage = vi.fn().mockResolvedValue(mainResponse);
    await openDetailAndEdit(user, { overrides: { saveWikiPage } });

    const textarea = screen.getByTestId("wiki-edit-body");
    await user.clear(textarea);
    await user.type(textarea, newBody);
    await user.click(screen.getByTestId("wiki-save-and-sync"));

    const status = await screen.findByTestId("wiki-edit-status");
    expect(status).toHaveTextContent("修改已提交到 Git（分支：main），尚未发布到活动索引。");
    expect(status).not.toHaveTextContent("Pull Request");
  });


  it("两步发布：仅保存后取消编辑仍保留待发布状态，点击发布调用真实 POST sync 并刷新详情与列表", async () => {
    const user = userEvent.setup();
    const detail = makeDetail({ page_id: "src_page_001" });
    const newBody = `${detail.body}\n\n两步发布备注。`;
    const newRevision = "twostep999";
    const newIndexVersion = "idx-2026-03";
    const saveWikiPage = vi.fn().mockResolvedValue(
      makeEditResponse({
        status: "saved",
        published: false,
        changed: true,
        warnings: ["Saved to the working tree but not committed or published."],
      }),
    );
    const syncWikiPage = vi.fn().mockResolvedValue(
      makeEditResponse({
        page_id: detail.page_id,
        status: "published",
        published: true,
        changed: true,
        wiki_revision: newRevision,
        working_tree_revision: newRevision,
        index_version: newIndexVersion,
        active_index_version: newIndexVersion,
        commit: { committed: false, revision: newRevision, message: "发布已保存修改", skipped_reason: "already_merged" },
        sync: {
          status: "succeeded",
          target_revision: newRevision,
          active_revision: newRevision,
          index_version: newIndexVersion,
        },
        warnings: [],
      }),
    );
    const getWikiPage = vi
      .fn()
      .mockResolvedValueOnce(detail)
      .mockResolvedValueOnce(
        makeDetail({
          page_id: detail.page_id,
          body: newBody,
          wiki_revision: newRevision,
          index_version: newIndexVersion,
        }),
      )
      .mockResolvedValueOnce(
        makeDetail({
          page_id: detail.page_id,
          body: newBody,
          wiki_revision: newRevision,
          index_version: newIndexVersion,
        }),
      );
    const listWikiPages = vi
      .fn()
      .mockResolvedValueOnce(makeListResponse([makeSummary(1), makeSummary(2)]))
      .mockResolvedValueOnce(
        makeListResponse([makeSummary(1), makeSummary(2)], {
          index_version: newIndexVersion,
          wiki_revision: newRevision,
        }),
      );
    const { client } = makeMockClient({ getWikiPage, listWikiPages, saveWikiPage, syncWikiPage });
    render(<WikiPanel apiClient={client} />);
    await waitFor(() => {
      expect(screen.getAllByTestId("wiki-page-item")).toHaveLength(2);
    });
    await user.click(screen.getAllByTestId("wiki-page-item")[0]);
    await waitFor(() => {
      expect(screen.getByTestId("wiki-detail")).toHaveTextContent(detail.title);
    });
    await user.click(screen.getByTestId("wiki-edit-toggle"));
    const textarea = screen.getByTestId("wiki-edit-body");
    await user.clear(textarea);
    await user.type(textarea, newBody);
    await user.type(screen.getByTestId("wiki-edit-commit-message"), "发布已保存修改");
    await user.click(screen.getByTestId("wiki-save"));
    await screen.findByTestId("wiki-edit-status");

    await user.click(screen.getByTestId("wiki-edit-cancel"));
    const pending = screen.getByTestId("wiki-save-pending");
    expect(pending).toHaveTextContent("已保存到工作区、尚未发布到活动索引");
    expect(pending).toHaveTextContent("活动索引 Wiki 修订：f3ffb4d999");
    expect(screen.getByRole("button", { name: "继续编辑" })).toBeInTheDocument();

    await user.click(screen.getByTestId("wiki-publish"));
    await waitFor(() => {
      expect(syncWikiPage).toHaveBeenCalledTimes(1);
    });
    expect(syncWikiPage).toHaveBeenCalledWith({
      pageId: detail.page_id,
      commitMessage: "发布已保存修改",
    });
    expect(saveWikiPage).toHaveBeenCalledTimes(1);

    await waitFor(() => {
      expect(screen.getByTestId("wiki-detail")).toHaveTextContent("已将主分支修订发布到活动索引。");
    });
    expect(screen.queryByTestId("wiki-save-pending")).not.toBeInTheDocument();
    expect(screen.getByTestId("wiki-edit-status")).toHaveTextContent("同步状态：成功");
    expect(screen.getByTestId("wiki-edit-status")).toHaveTextContent(
      `活动索引 Wiki 修订：${newRevision}`,
    );
    expect(screen.getByTestId("wiki-edit-status")).toHaveTextContent(`活动索引版本：${newIndexVersion}`);
    await waitFor(() => {
      expect(getWikiPage).toHaveBeenCalledTimes(2);
      expect(listWikiPages).toHaveBeenCalledTimes(2);
    });
    await waitFor(() => {
      expect(screen.getByTestId("wiki-body")).toHaveTextContent("两步发布备注。");
    });

    // 返回列表后仍可重新进入详情并加载最新内容
    await user.click(screen.getByTestId("wiki-back"));
    expect(screen.getByTestId("wiki-list-meta")).toHaveTextContent(`索引版本：${newIndexVersion}`);
    await user.click(screen.getAllByTestId("wiki-page-item")[0]);
    await waitFor(() => {
      expect(getWikiPage).toHaveBeenCalledTimes(3);
    });
    await waitFor(() => {
      expect(screen.getByTestId("wiki-body")).toHaveTextContent("两步发布备注。");
    });
  });

  it("发布已合并修订同步失败时显示中文错误并提示旧活动索引已保留", async () => {
    const user = userEvent.setup();
    const saveWikiPage = vi.fn().mockResolvedValue(
      makeEditResponse({
        status: "saved",
        published: false,
        changed: true,
        warnings: ["Saved to the working tree but not committed or published."],
      }),
    );
    const syncWikiPage = vi.fn().mockRejectedValue(
      new ApiClientError("Projection failed during sync", {
        status: 500,
        code: "PROJECTION_FAILED",
        stage: "sync",
        details: {
          saved: true,
          page_id: "src_page_001",
          updated_path: "data/wiki/sources/src_page_001.md",
          page_path: "sources/src_page_001.md",
          content_sha256: "d".repeat(64),
          commit: {
            committed: false,
            revision: "merged-rev-1",
            paths: ["data/wiki/sources/src_page_001.md"],
            skipped_reason: "already_merged",
          },
          sync: {
            status: "failed",
            previous_index_preserved: true,
            active_revision: "oldrev000",
            index_version: "idx-old-01",
            error_summary: "RuntimeError: boom",
          },
          active_index: { wiki_revision: "oldrev000", index_version: "idx-old-01" },
          warnings: ["Sync failed; the previous active index was preserved: boom"],
        },
      }),
    );
    const { mocks } = await openDetailAndEdit(user, {
      overrides: { saveWikiPage, syncWikiPage },
    });

    await user.type(screen.getByTestId("wiki-edit-body"), "\n\n会失败的发布");
    await user.click(screen.getByTestId("wiki-save"));
    await screen.findByTestId("wiki-edit-status");
    await user.click(screen.getByTestId("wiki-publish"));

    const alert = await screen.findByTestId("wiki-edit-error");
    expect(alert).toHaveTextContent(
      "已合并的主分支修订已就绪，但同步到活动索引失败：Projection failed during sync",
    );
    expect(alert).toHaveTextContent("旧的活动索引已保留");
    expect(alert).toHaveTextContent("oldrev000");
    expect(alert).toHaveTextContent("idx-old-01");
    expect(alert).toHaveTextContent("页面查询仍返回同步前的内容");
    expect(screen.getByTestId("wiki-edit-warnings")).toHaveTextContent(
      "Sync failed; the previous active index was preserved: boom",
    );
    expect(screen.getByTestId("wiki-edit-form")).toBeInTheDocument();
    expect(screen.getByTestId("wiki-publish")).toBeInTheDocument();
    expect(mocks.getWikiPage).toHaveBeenCalledTimes(1);
  });

  it("未合并分支发布返回 409 时以中文提示先通过 Pull Request 合并", async () => {
    const user = userEvent.setup();
    const saveWikiPage = vi.fn().mockResolvedValue(
      makeEditResponse({
        status: "saved",
        published: false,
        changed: true,
        warnings: ["Saved to the working tree but not committed or published."],
      }),
    );
    const syncWikiPage = vi.fn().mockRejectedValue(
      new ApiClientError(
        "Current branch 'wiki-edit/x' is not the main branch 'main'.",
        {
          status: 409,
          code: "WIKI_EDIT_MERGE_REQUIRED",
          stage: "git",
          details: { branch: "wiki-edit/x", main_branch: "main" },
        },
      ),
    );
    await openDetailAndEdit(user, { overrides: { saveWikiPage, syncWikiPage } });
    await user.type(screen.getByTestId("wiki-edit-body"), "\n\n未合并分支发布");
    await user.click(screen.getByTestId("wiki-save"));
    await screen.findByTestId("wiki-edit-status");
    await user.click(screen.getByTestId("wiki-publish"));

    const alert = await screen.findByTestId("wiki-edit-error");
    expect(alert).toHaveTextContent("当前分支尚未合并到主分支，不能发布");
    expect(alert).toHaveTextContent("Pull Request");
    expect(screen.getByTestId("wiki-edit-form")).toBeInTheDocument();
  });


  it("同步失败但提交未完成时保留工作区修改并可再次发布", async () => {
    const user = userEvent.setup();
    const saveWikiPage = vi.fn().mockRejectedValue(
      new ApiClientError("Commit failed", {
        status: 500,
        code: "SYNC_FAILED",
        stage: "git",
        details: {
          saved: true,
          commit: { committed: false, revision: "oldrev000", message: "补充复核备注" },
          warnings: ["commit rejected"],
        },
      }),
    );
    await openDetailAndEdit(user, { overrides: { saveWikiPage } });
    await user.type(screen.getByTestId("wiki-edit-body"), "\n\n保存但提交失败");
    await user.click(screen.getByTestId("wiki-save-and-sync"));

    const alert = await screen.findByTestId("wiki-edit-error");
    expect(alert).toHaveTextContent("页面已保存到工作区，但同步到活动索引失败：Commit failed");
    expect(screen.getByTestId("wiki-publish")).toBeInTheDocument();
  });

  it("422 Markdown 校验失败与 409 冲突均以中文准确显示，后续保存携带上次 content_sha256", async () => {
    const user = userEvent.setup();
    const firstSave = makeEditResponse({ content_sha256: "e".repeat(64), status: "saved" });
    const saveWikiPage = vi
      .fn()
      .mockResolvedValueOnce(firstSave)
      .mockRejectedValueOnce(
        new ApiClientError("Malformed okw:generated block markers", {
          status: 422,
          code: "WIKI_VALIDATION_FAILED",
          stage: "validation",
          field: "body",
          details: {
            issues: [
              { file: "sources/src_page_001.md", line: 12, message: "Wikilink target does not exist" },
            ],
          },
        }),
      )
      .mockRejectedValueOnce(
        new ApiClientError("The Wiki page changed since it was read.", {
          status: 409,
          code: "WIKI_EDIT_CONFLICT",
          stage: "wiki",
          field: "expected_sha256",
        }),
      )
      .mockResolvedValueOnce(makeEditResponse({ status: "saved", content_sha256: "f".repeat(64) }));
    const { detail } = await openDetailAndEdit(user, {
      overrides: { saveWikiPage },
    });

    await user.type(screen.getByTestId("wiki-edit-body"), "\n\n第一次保存");
    await user.click(screen.getByTestId("wiki-save"));
    await screen.findByTestId("wiki-edit-status");

    await user.type(screen.getByTestId("wiki-edit-body"), "\n\n损坏的 Markdown");
    await user.click(screen.getByTestId("wiki-save"));
    const validationAlert = await screen.findByTestId("wiki-edit-error");
    expect(validationAlert).toHaveTextContent("Markdown 校验失败");
    expect(validationAlert).toHaveTextContent("Malformed okw:generated block markers");
    expect(validationAlert).toHaveTextContent("校验问题");
    expect(validationAlert).toHaveTextContent("Wikilink target does not exist");
    expect(screen.queryByTestId("wiki-edit-status")).not.toBeInTheDocument();

    await user.click(screen.getByTestId("wiki-save"));
    const conflictAlert = await screen.findByTestId("wiki-edit-error");
    expect(conflictAlert).toHaveTextContent("冲突，409");
    expect(conflictAlert).toHaveTextContent("重新加载页面后再编辑");
    expect(saveWikiPage).toHaveBeenCalledTimes(3);
    // 第二次及第三次保存都携带上次保存返回的 content_sha256
    expect(saveWikiPage.mock.calls[1][0]).toMatchObject({
      pageId: detail.page_id,
      expectedSha256: "e".repeat(64),
    });

    // 之后再次保存成功，陈旧错误被清除
    await user.click(screen.getByTestId("wiki-save"));
    await waitFor(() => {
      expect(screen.getByTestId("wiki-edit-status")).toBeInTheDocument();
    });
    expect(screen.queryByTestId("wiki-edit-error")).not.toBeInTheDocument();
    expect(saveWikiPage.mock.calls[3][0]).toMatchObject({ expectedSha256: "e".repeat(64) });
  });

  it("422 正文校验失败明确提示只能修改生成区块之外的正文", async () => {
    const user = userEvent.setup();
    const saveWikiPage = vi.fn().mockRejectedValue(
      new ApiClientError("Generated blocks cannot be modified", {
        status: 422,
        code: "VALIDATION_FAILED",
        stage: "validation",
        field: "body",
      }),
    );
    await openDetailAndEdit(user, { overrides: { saveWikiPage } });
    await user.type(screen.getByTestId("wiki-edit-body"), "\n\n篡改生成区块");
    await user.click(screen.getByTestId("wiki-save"));
    const alert = await screen.findByTestId("wiki-edit-error");
    expect(alert).toHaveTextContent("Markdown 正文校验失败");
    expect(alert).toHaveTextContent("Generated blocks cannot be modified");
  });

  it("后端没有编辑/同步路由或没有活动索引时显示中文错误", async () => {
    const user = userEvent.setup();
    const saveWikiPage = vi
      .fn()
      .mockRejectedValueOnce(new ApiClientError("Not Found", { status: 404, code: "HTTP_404" }))
      .mockRejectedValueOnce(
        new ApiClientError("No active index", { status: 404, code: "NO_ACTIVE_INDEX" }),
      );
    const syncWikiPage = vi.fn().mockRejectedValue(
      new ApiClientError("Not Found", { status: 404, code: "HTTP_404" }),
    );
    await openDetailAndEdit(user, {
      overrides: { saveWikiPage, syncWikiPage },
    });

    await user.click(screen.getByTestId("wiki-save"));
    let alert = await screen.findByTestId("wiki-edit-error");
    expect(alert).toHaveTextContent("后端未提供 Wiki 页面编辑接口（404）");
    expect(alert).toHaveTextContent("PUT /api/wiki/page");

    await user.click(screen.getByTestId("wiki-save"));
    alert = await screen.findByTestId("wiki-edit-error");
    expect(alert).toHaveTextContent("当前没有可用的活动索引");
    expect(alert).toHaveTextContent("无法保存 Wiki 页面");

    // 先保存成功，再让同步接口返回 404 路由缺失
    saveWikiPage.mockResolvedValueOnce(makeEditResponse({ status: "saved", changed: true }));
    await user.click(screen.getByTestId("wiki-save"));
    await screen.findByTestId("wiki-publish");
    await user.click(screen.getByTestId("wiki-publish"));
    alert = await screen.findByTestId("wiki-edit-error");
    expect(alert).toHaveTextContent("后端未提供 Wiki 页面同步接口（404）");
    expect(alert).toHaveTextContent("POST /api/wiki/page/sync");
  });

  it("请求进行中禁用操作，避免并发保存覆盖", async () => {
    const user = userEvent.setup();
    const resolveHolder: { fn: ((value: WikiEditResponse) => void) | null } = { fn: null };
    const saveWikiPage = vi.fn().mockImplementation(
      () =>
        new Promise<WikiEditResponse>((resolve) => {
          resolveHolder.fn = resolve;
        }),
    );
    await openDetailAndEdit(user, { overrides: { saveWikiPage } });
    await user.type(screen.getByTestId("wiki-edit-body"), "\n\n并发测试");

    const saveButton = screen.getByTestId("wiki-save");
    await user.click(saveButton);
    await waitFor(() => {
      expect(saveWikiPage).toHaveBeenCalledTimes(1);
    });
    expect(screen.getByTestId("wiki-save")).toBeDisabled();
    expect(screen.getByTestId("wiki-save-and-sync")).toBeDisabled();
    expect(screen.getByTestId("wiki-edit-body")).toBeDisabled();

    await user.click(screen.getByTestId("wiki-save-and-sync"));
    expect(saveWikiPage).toHaveBeenCalledTimes(1);

    resolveHolder.fn?.(makeEditResponse({ status: "saved", changed: true }));
    await screen.findByTestId("wiki-edit-status");
    expect(screen.getByTestId("wiki-save")).toBeEnabled();
    expect(screen.getByTestId("wiki-edit-body")).toBeEnabled();
  });
});

describe("WikiPanel 辅助函数", () => {
  it("safeExternalUrl 仅允许 http/https 绝对地址", () => {
    expect(safeExternalUrl("https://www.gov.cn/a?b=1")).toBe("https://www.gov.cn/a?b=1");
    expect(safeExternalUrl("http://localhost:8000/x")).toBe("http://localhost:8000/x");
    expect(safeExternalUrl("javascript:alert(1)")).toBeNull();
    expect(safeExternalUrl("data:text/html,<script>alert(1)</script>")).toBeNull();
    expect(safeExternalUrl("/relative/path.md")).toBeNull();
    expect(safeExternalUrl("")).toBeNull();
    expect(safeExternalUrl(null)).toBeNull();
  });

  it("buildWikiMetadata 规范化法规元数据并排除列表/声明等大字段", () => {
    const entries = buildWikiMetadata({
      id: "src_1",
      type: "source",
      title: "标题",
      regulation_title: "示例法规名称",
      issuing_authority: "示例机关",
      validity_status: "effective",
      effective_from: "2025-06-01",
      effective_to: "2030-01-01",
      official_url: "https://example.gov.cn/doc",
      claims: [{ id: "c1" }],
      provisions: [{ id: "p1" }],
      validity: { status: "effective", effective_from: "2025-06-01" },
      custom_note: "自定义字段",
    });
    const byKey = new Map(entries.map((entry) => [entry.key, entry]));
    expect(byKey.get("regulation_title")?.label).toBe("法规名称");
    expect(byKey.get("regulation_title")?.value).toBe("示例法规名称");
    expect(byKey.get("validity_status")?.value).toBe("现行有效");
    expect(byKey.get("effective_from")?.value).toBe("2025-06-01");
    expect(byKey.get("effective_to")?.value).toBe("2030-01-01");
    expect(byKey.get("official_url")?.isUrl).toBe(true);
    expect(byKey.has("id")).toBe(false);
    expect(byKey.has("title")).toBe(false);
    expect(byKey.has("claims")).toBe(false);
    expect(byKey.has("provisions")).toBe(false);
    expect(byKey.has("validity")).toBe(false);
    expect(byKey.get("custom_note")?.value).toBe("自定义字段");
  });
});
