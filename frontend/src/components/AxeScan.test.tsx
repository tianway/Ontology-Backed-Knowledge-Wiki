import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "vitest-axe";
import { beforeEach, describe, expect, it } from "vitest";
import { App } from "../App";
import type { KnowledgeApi } from "../api";
import type { KbDetail, QueryResponse } from "../types";

// jsdom 不计算真实 CSS 颜色/层叠，且未实现 canvas getContext；
// color-contrast 与 label-content-name-mismatch 由真实浏览器 Playwright 计算样式核验覆盖。
const axeOptions = {
  rules: {
    "color-contrast": { enabled: false },
    "label-content-name-mismatch": { enabled: false },
  },
};

const detail: KbDetail = {
  id: "kb-1",
  name: "行政许可知识库",
  revision: 42,
  active: "rel-2",
  state: "published",
  role: "owner",
  draft: {
    ontology: {
      name: "业务知识结构",
      types: [
        { id: "legal_document", name: "法律法规", properties: [{ id: "title", name: "标题", kind: "string", required: true }] },
        { id: "legal_provision", name: "法律条文", properties: [] },
      ],
      relations: [
        { id: "contains_provision", name: "包含条文", source: "legal_document", target: "legal_provision", cardinality: "one-many" },
      ],
    },
    ontology_version: "onto-1",
    documents: [{ id: "doc-1", title: "行政许可手册", filename: "handbook.md", status: "ok", version: "v1" }],
    pages: [{ id: "page-1", title: "行政许可概览", body: "# 行政许可概览\n\n正文。", evidence: [] }],
    graph: { entities: [], relations: [], claims: [] },
  },
  jobs: [],
  versions: [
    { id: "rel-2", version: "rel-2", digest: "abcdef0123456789", created: "2026-12-20T10:00:00Z", active: true, ontology_version: "onto-1" },
    { id: "rel-1", version: "rel-1", digest: "1122334455667788", created: "2026-12-18T10:00:00Z", active: false },
  ],
};

const queryResult: QueryResponse = {
  version: "rel-2",
  answer: "依据资料，行政许可由法定机关审查。",
  status: "answered",
  evidence: [
    { id: "ev-1", documentId: "doc-1", documentTitle: "行政许可手册", version: "v1", quote: "证据原文摘录。" },
  ],
  blocks: [
    {
      type: "table",
      title: "资料要点",
      columns: ["条目", "内容", "证据"],
      rows: [{ cells: ["办理依据", "行政许可法", "ev-1"], evidence_ids: ["ev-1"] }],
      evidence_ids: ["ev-1"],
    },
  ],
  notices: [],
};

function makeApi(token = "test-token"): KnowledgeApi {
  return {
    getToken: () => token,
    setToken: () => undefined,
    getStatus: async () => ({
      state: "published",
      libraries: [{ id: "kb-1", name: "行政许可知识库", state: "published", active: "rel-2", role: "owner" }],
    }),
    getKb: async () => detail,
    getQuerySuggestions: async () => ["行政许可的办理依据是什么？"],
    query: async () => queryResult,
    listCandidates: async () => [
      {
        id: "cand-1",
        kind: "entity",
        name: "行政许可事项",
        type: "administrative_procedure",
        status: "pending",
        properties: { 适用范围: "省级" },
        evidence: [],
      },
    ],
    getPages: async () => ({ pages: detail.draft.pages, revision: detail.revision }),
    listReleases: async () => detail.versions,
    listOntologyVersions: async () => [],
    listOntologyCandidates: async () => [],
  } as unknown as KnowledgeApi;
}

async function expectNoAxeViolations(container: HTMLElement): Promise<void> {
  const results = await axe(container, axeOptions);
  expect(results).toHaveNoViolations();
}

describe("自动化 axe 无障碍扫描", () => {
  beforeEach(() => {
    window.history.replaceState(null, "", "/");
    window.sessionStorage.clear();
  });

  it("登录页无 axe 违规", async () => {
    const { container } = render(<App apiClient={makeApi("")} />);
    await screen.findByRole("heading", { name: "登录" });
    await expectNoAxeViolations(container);
  });

  it("概览页无 axe 违规", async () => {
    const { container } = render(<App apiClient={makeApi()} />);
    await screen.findByText("知识库状态");
    await expectNoAxeViolations(container);
  });

  it("本体结构图页无 axe 违规", async () => {
    const user = userEvent.setup();
    const { container } = render(<App apiClient={makeApi()} />);
    await screen.findByText("知识库状态");
    await user.click(screen.getByRole("link", { name: "本体" }));
    await screen.findByRole("img", { name: "实体类型关系图" });
    await expectNoAxeViolations(container);
  });

  it("问答结果表格页无 axe 违规", async () => {
    const user = userEvent.setup();
    const { container } = render(<App apiClient={makeApi()} />);
    await screen.findByText("知识库状态");
    await user.click(screen.getByRole("link", { name: "问答" }));
    await user.type(await screen.findByLabelText("问题"), "行政许可的办理依据是什么？");
    await user.click(screen.getByRole("button", { name: "提问" }));
    await screen.findByRole("region", { name: "资料要点数据表" });
    await expectNoAxeViolations(container);
  });

  it("候选审核页与原生确认对话框无 axe 违规", async () => {
    const user = userEvent.setup();
    const { container } = render(<App apiClient={makeApi()} />);
    await screen.findByText("知识库状态");
    await user.click(screen.getByRole("link", { name: "候选审核" }));
    await screen.findByText("行政许可事项");
    await expectNoAxeViolations(container);

    await user.click(screen.getByRole("button", { name: "删除知识库" }));
    await waitFor(() => expect(document.querySelector("dialog[open]")).toBeInTheDocument());
    await expectNoAxeViolations(container);
  });
});
