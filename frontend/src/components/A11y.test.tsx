import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import type { KnowledgeApi } from "../api";
import css from "../styles.css?raw";
import type { QueryResponse } from "../types";
import { OntologyStructureView } from "./OntologyStructureView";
import { QueryPanel } from "./QueryPanel";

const queryResult: QueryResponse = {
  version: "rel-1",
  answer: "兼容回答",
  status: "answered",
  evidence: [
    { id: "ev-1", documentId: "doc-1", documentTitle: "团队手册", version: "v1", quote: "证据原文摘录。" },
  ],
  blocks: [
    {
      type: "table",
      title: "资料要点",
      columns: ["条目", "内容", "证据"],
      rows: [{ cells: ["要点 1", "列表内容", "ev-1"], evidence_ids: ["ev-1"] }],
      evidence_ids: ["ev-1"],
    },
    {
      type: "comparison",
      title: "对比要点",
      columns: ["对比项", "内容", "证据"],
      rows: [{ cells: ["团队手册", "对比内容", "ev-1"], evidence_ids: ["ev-1"] }],
      evidence_ids: ["ev-1"],
    },
  ],
  notices: [],
};

function fakeApi(): KnowledgeApi {
  return {
    getQuerySuggestions: async () => [],
    query: async () => queryResult,
  } as unknown as KnowledgeApi;
}

describe("阶段三任务 3.3：可访问性补齐", () => {
  it("问答表格具备列作用域、隐藏 caption 与唯一可访问名称的横向滚动 region", async () => {
    const user = userEvent.setup();
    const api = fakeApi();
    render(<QueryPanel apiClient={api} kbId="kb-1" />);
    await user.type(screen.getByLabelText("问题"), "对比并列出要点");
    await user.click(screen.getByRole("button", { name: "提问" }));

    const tables = await screen.findAllByRole("table");
    const table = tables[0] as HTMLTableElement;
    expect(table).not.toBeNull();
    const caption = table.querySelector("caption");
    expect(caption).not.toBeNull();
    expect(caption).toHaveClass("visually-hidden");
    expect(caption?.textContent).toBe("资料要点");
    expect(Array.from(table.querySelectorAll("thead th")).every((th) => th.getAttribute("scope") === "col")).toBe(true);

    const scroll = screen.getByRole("region", { name: "资料要点数据表" });
    expect(scroll).toHaveAttribute("tabindex", "0");
    expect(scroll).toHaveClass("table-scroll");
    expect(scroll.contains(table)).toBe(true);
    const answerBlock = screen.getByLabelText("资料要点");
    expect(answerBlock).toHaveClass("answer-block");
    expect(answerBlock).not.toBe(scroll);
    expect(screen.getByLabelText("资料要点数据表")).toBe(scroll);
    expect(screen.getByLabelText("对比要点数据表")).toBeInTheDocument();

    // 契约红线：末列仍渲染为证据按钮而非普通文本单元格
    const cells = table.querySelectorAll("tbody tr td");
    const lastCell = cells[cells.length - 1] as HTMLElement;
    expect(within(lastCell).getByRole("button", { name: "ev-1" })).toBeInTheDocument();
    expect(lastCell.textContent?.trim()).toBe("ev-1");

    expect(css).toMatch(/\.visually-hidden\s*\{[^}]*clip:\s*rect\(0,\s*0,\s*0,\s*0\)/);
    expect(css).toMatch(/\.table-scroll\s*\{[^}]*overflow-x:\s*auto/);
  });

  it("SVG 关系图 marker 使用 useId 生成唯一 id，且保留箭头样式类", () => {
    const schema = {
      name: "图谱",
      types: [
        { id: "doc", name: "资料", properties: [] },
        { id: "topic", name: "主题", properties: [] },
      ],
      relations: [{ id: "rel", name: "归类到", source: "doc", target: "topic", cardinality: "many-one" }],
    };
    render(
      <>
        <OntologyStructureView schema={schema} />
        <OntologyStructureView schema={schema} />
      </>,
    );
    const svgs = screen.getAllByRole("img", { name: "实体类型关系图" });
    expect(svgs).toHaveLength(2);
    const markers = svgs.map((svg) => svg.querySelector("marker")!);
    expect(markers[0].id).not.toBe(markers[1].id);
    expect(markers[0].id).not.toContain(":");
    expect(markers[0]).toHaveClass("ontology-graph-arrow");
    expect(markers[1]).toHaveClass("ontology-graph-arrow");
    svgs.forEach((svg, index) => {
      const path = svg.querySelector(".ontology-graph-edge path")!;
      expect(path.getAttribute("marker-end")).toBe(`url(#${markers[index].id})`);
    });
    expect(css).toContain(".ontology-graph-arrow");
  });
});
