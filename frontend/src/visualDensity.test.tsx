import { render, screen, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";
import type { KnowledgeApi } from "./api";
import { CandidatesPanel } from "./components/CandidatesPanel";
import { OntologyStructureView } from "./components/OntologyStructureView";
import { WikiPanel } from "./components/WikiPanel";
import type { KbDetail, StatusResponse } from "./types";

import cssRaw from "./styles.css?raw";

const css = cssRaw.replace(/\r\n/g, "\n").replace(/\/\*[\s\S]*?\*\//g, "");

function ruleBody(selector: string): string {
  const bodies: string[] = [];
  for (const match of css.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    const selectorPart = match[1].slice(match[1].lastIndexOf("}") + 1);
    const selectors = selectorPart.split(",").map((part: string) => part.trim()).filter(Boolean);
    const target = selector.replace(/\s+/g, " ");
    if (selectors.includes(target) || selectors.join(", ") === target) bodies.push(match[2]);
  }
  return bodies.join("\n");
}

function detailFixture(): KbDetail {
  return {
    id: "kb-1",
    name: "收敛知识库",
    revision: 42,
    active: "rel-1",
    state: "published",
    role: "owner",
    draft: {
      ontology: { name: "本体", types: [{ id: "doc", name: "资料", properties: [] }], relations: [] },
      ontology_version: "onto-1",
      documents: [],
      pages: [],
      graph: {
        entities: [{ id: "e-1", type: "doc" }],
        relations: [],
        claims: [{ id: "c-1", subject: "e-1" }],
      },
    },
    jobs: [],
    versions: [],
  };
}

function fakeApi(detail: KbDetail): KnowledgeApi {
  const status: StatusResponse = {
    state: "published",
    libraries: [{ id: detail.id, name: detail.name, state: detail.state, active: detail.active, role: detail.role }],
  };
  return {
    getToken: () => "test-token",
    setToken: () => undefined,
    getStatus: async () => status,
    getKb: async () => detail,
    getQuerySuggestions: async () => [],
    listCandidates: async () => [],
    getPages: async () => ({ pages: detail.draft.pages, revision: detail.revision }),
    listReleases: async () => [],
    listOntologyVersions: async () => [],
    listOntologyCandidates: async () => [],
    getJob: async () => ({ id: "j", state: "completed", attempts: 1 }),
  } as unknown as KnowledgeApi;
}

describe("阶段三任务 3.2：去卡片嵌套、减徽章与移动端布局收敛", () => {
  beforeEach(() => {
    window.history.replaceState(null, "", "/");
    window.sessionStorage.clear();
  });

  it("列表卡片改为行分隔线，去掉 .editor-side / .wiki-list / .answer-card 外框，定位卡保留左侧强调条", () => {
    const itemCard = ruleBody(".card-list > .item-card");
    expect(itemCard).toContain("border: 0");
    expect(itemCard).toContain("border-bottom: 1px solid var(--border)");
    expect(itemCard).toContain("border-radius: 0");
    expect(itemCard).toContain("background: transparent");
    expect(ruleBody(".card-list")).toContain("gap: 0");
    expect(ruleBody(".editor-side")).not.toMatch(/border: 1px solid/);
    expect(ruleBody(".wiki-list")).not.toMatch(/border: 1px solid/);
    expect(ruleBody(".answer-card")).not.toMatch(/border: 1px solid/);
    expect(ruleBody(".locator-card")).toContain("border-left: 3px solid var(--accent)");
  });

  it("概览统计收敛为 4 核心指标，版本状态卡与 revision 辅助文本整合", async () => {
    const detail = detailFixture();
    render(<App apiClient={fakeApi(detail)} />);
    expect(await screen.findByRole("heading", { name: "收敛知识库" })).toBeInTheDocument();

    const stats = document.querySelectorAll(".stat-grid > .stat-card");
    expect(stats).toHaveLength(4);
    expect(document.querySelector(".overview-next .version-summary")).not.toBeNull();
    const header = document.querySelector(".kb-header") as HTMLElement;
    expect(header.querySelectorAll(".status-chips .badge")).toHaveLength(2);
    expect(header.textContent).toContain("草稿修订：42");
    expect(header.querySelector(".status-chips .badge")).not.toBeNull();
    expect(ruleBody(".kb-header .badge")).toContain("rgba(255, 255, 255, 0.85)");
    expect(ruleBody(".kb-header .badge")).toContain("border: 1px solid var(--border-strong)");
    expect(document.querySelector(".app-header .badge")).toBeNull();
  });

  it("候选类型标签、结构计数与 Wiki 顶部计数脱离徽章样式，保留三格摘要统计", async () => {
    const api = fakeApi(detailFixture());
    api.listCandidates = async () => [
      { id: "cand-1", kind: "entity", name: "条目甲", status: "pending" },
    ];
    render(
      <CandidatesPanel
        apiClient={api}
        kbId="kb-1"
        role="owner"
        revision={42}
        ontologyVersion="onto-1"
        jobs={[]}
        onChanged={vi.fn()}
      />,
    );
    expect(await screen.findByText("实体候选")).not.toHaveClass("badge");
    expect(screen.queryByText("关系候选")).toBeNull();

    const struct = render(
      <OntologyStructureView
        schema={{ name: "业务知识结构", types: [{ id: "doc", name: "资料", properties: [] }], relations: [] }}
      />,
    );
    const countText = struct.getByText("1 种实体类型 · 0 种关系");
    expect(countText.tagName).toBe("P");
    expect(countText).toHaveClass("muted");
    struct.unmount();

    const wiki = render(
      <WikiPanel
        apiClient={fakeApi(detailFixture())}
        kbId="kb-1"
        revision={42}
        readOnly={false}
        graph={detailFixture().draft.graph}
        documents={[]}
        onChanged={vi.fn()}
      />,
    );
    const summary = wiki.getByRole("region", { name: "已确认知识摘要" });
    const topCount = within(summary).getByText(/个实体 ·/);
    expect(topCount.tagName).toBe("P");
    expect(topCount).toHaveClass("muted");
    expect(topCount).not.toHaveClass("badge");
    expect(within(summary).getByText("实体")).toBeInTheDocument();
    expect(within(summary).getByText("关系")).toBeInTheDocument();
    expect(within(summary).getByText("断言")).toBeInTheDocument();
  });

  it("Tab 下划线去重并兼容 forced-colors；移动端无横向溢出与 100dvh 增强", () => {
    const afterRules = Array.from(css.matchAll(/\.tab\.active::after\s*\{/g));
    expect(afterRules).toHaveLength(1);
    expect(css).toMatch(/@media \(forced-colors: active\)\s*\{\s*\.tab\.active\s*\{[^}]*outline:\s*2px solid Highlight/);
    expect(ruleBody(".app-shell")).toMatch(/min-height:\s*100vh;\s*min-height:\s*100dvh/);
    expect(ruleBody(".auth-shell")).toMatch(/min-height:\s*100vh;\s*min-height:\s*100dvh/);
    expect(ruleBody(".stat-grid")).toContain("repeat(auto-fit, minmax(150px, 1fr))");
    expect(css).not.toMatch(/\.sidebar \.nav-list li\s*\{\s*min-width:\s*(150|175)px/);
    expect(css).toMatch(/\.tab-bar\s*\{\s*position:\s*static/);
  });
});
