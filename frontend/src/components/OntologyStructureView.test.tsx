import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { OntologyStructureView } from "./OntologyStructureView";

describe("OntologyStructureView", () => {
  it("展示实体属性、属性约束和实体关系", () => {
    render(
      <OntologyStructureView
        schema={{
          name: "业务知识结构",
          types: [
            {
              id: "document",
              name: "资料",
              properties: [
                { id: "title", name: "标题", kind: "string", required: true, unique: true },
                { id: "state", name: "状态", kind: "enum", values: ["草稿", "发布"] },
              ],
            },
            { id: "topic", name: "主题", properties: [{ id: "weight", kind: "number", minimum: 0, maximum: 10, default: 1 }] },
          ],
          relations: [{ id: "classifies", name: "归类到", source: "document", target: "topic", cardinality: "many-one" }],
        }}
      />,
    );

    expect(screen.getByRole("heading", { name: "业务知识结构" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "实体类型与属性" })).toBeInTheDocument();
    expect(screen.getByText("标题")).toBeInTheDocument();
    expect(screen.getByText("必填")).toBeInTheDocument();
    expect(screen.getByText("状态")).toBeInTheDocument();
    expect(screen.getByText(/选项：草稿、发布/)).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "关系图" })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "实体类型关系图" })).toBeInTheDocument();
    expect(screen.getByText(/归类到 · 多对一/)).toBeInTheDocument();
  });

  it("没有本体时给出清晰的空状态", () => {
    render(<OntologyStructureView schema={null} />);
    expect(screen.getByText("保存本体草稿后，这里会展示实体属性和关系。")).toBeInTheDocument();
  });

  it("长类型名和长关系名会换行并保持在画布范围内", () => {
    const longTypeName = "这是一个非常非常长的实体类型名称用于验证节点自动换行";
    const longRelationName = "这是一个非常非常长的关系名称用于验证标签自动换行";
    render(
      <OntologyStructureView
        schema={{
          name: "长文本本体",
          types: [
            { id: "long_type_identifier_for_wrapping", name: longTypeName },
            { id: "target", name: "目标类型" },
          ],
          relations: [
            {
              id: "long-relation",
              name: longRelationName,
              source: "long_type_identifier_for_wrapping",
              target: "target",
              cardinality: "many-many",
            },
          ],
        }}
      />,
    );

    const svg = screen.getByRole("img", { name: "实体类型关系图" });
    const viewBox = svg.getAttribute("viewBox")!.split(" ").map(Number);
    const labelGroup = svg.querySelector(".ontology-graph-edge-label")!;
    const labelLines = Array.from(labelGroup.querySelectorAll("text tspan")).map((node) => node.textContent ?? "");
    expect(labelLines.length).toBeGreaterThan(1);
    expect(labelLines.join("")).toContain(longRelationName);
    expect(labelLines.join("")).toContain("多对多");

    const labelRect = labelGroup.querySelector("rect")!;
    const labelX = Number(labelRect.getAttribute("x"));
    const labelY = Number(labelRect.getAttribute("y"));
    const labelWidth = Number(labelRect.getAttribute("width"));
    const labelHeight = Number(labelRect.getAttribute("height"));
    expect(labelX).toBeGreaterThanOrEqual(0);
    expect(labelY).toBeGreaterThanOrEqual(0);
    expect(labelX + labelWidth).toBeLessThanOrEqual(viewBox[2]);
    expect(labelY + labelHeight).toBeLessThanOrEqual(viewBox[3]);

    const nodeGroups = Array.from(svg.querySelectorAll(".ontology-graph-node"));
    const longNode = nodeGroups.find((group) => group.textContent?.includes(longTypeName.slice(0, 4)))!;
    expect(longNode.querySelectorAll("text tspan").length).toBeGreaterThan(2);
    const nodeRect = longNode.querySelector("rect")!;
    expect(Number(nodeRect.getAttribute("width"))).toBeGreaterThanOrEqual(112);
  });

  it("同一对实体之间的多条关系拥有可区分的路径与不重叠标签", () => {
    render(
      <OntologyStructureView
        schema={{
          name: "并行关系",
          types: [
            { id: "document", name: "资料" },
            { id: "topic", name: "主题" },
          ],
          relations: [
            { id: "classifies", name: "归类到", source: "document", target: "topic", cardinality: "many-one" },
            { id: "mentions", name: "提及", source: "document", target: "topic", cardinality: "many-many" },
            { id: "references", name: "引用", source: "topic", target: "document", cardinality: "one-many" },
          ],
        }}
      />,
    );

    const svg = screen.getByRole("img", { name: "实体类型关系图" });
    const edges = Array.from(svg.querySelectorAll(".ontology-graph-edge"));
    expect(edges).toHaveLength(3);
    const paths = edges.map((edge) => edge.querySelector("path")!.getAttribute("d"));
    expect(new Set(paths).size).toBe(3);

    const boxes = edges.map((edge) => {
      const rect = edge.querySelector(".ontology-graph-edge-label rect")!;
      return {
        x: Number(rect.getAttribute("x")),
        y: Number(rect.getAttribute("y")),
        width: Number(rect.getAttribute("width")),
        height: Number(rect.getAttribute("height")),
      };
    });
    for (let i = 0; i < boxes.length; i += 1) {
      for (let j = i + 1; j < boxes.length; j += 1) {
        const a = boxes[i];
        const b = boxes[j];
        const overlaps =
          a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height;
        expect(overlaps).toBe(false);
      }
    }
  });

  it("四类法律实体与关系组合的关系图保持在画布内且标签不重叠", () => {
    render(
      <OntologyStructureView
        schema={{
          name: "法律知识结构",
          types: [
            { id: "legal_document", name: "法律法规" },
            { id: "legal_provision", name: "法律条文" },
            { id: "administrative_procedure", name: "行政程序" },
            { id: "administrative_authority", name: "行政机关" },
          ],
          relations: [
            {
              id: "contains_provision",
              name: "包含条文",
              source: "legal_document",
              target: "legal_provision",
              cardinality: "one-many",
            },
            {
              id: "procedure_basis",
              name: "程序依据",
              source: "administrative_procedure",
              target: "legal_provision",
              cardinality: "many-many",
            },
            {
              id: "procedure_authority",
              name: "实施机关",
              source: "administrative_procedure",
              target: "administrative_authority",
              cardinality: "many-one",
            },
            {
              id: "provision_reference",
              name: "条文引用",
              source: "legal_provision",
              target: "legal_provision",
              cardinality: "many-many",
            },
          ],
        }}
      />,
    );

    const svg = screen.getByRole("img", { name: "实体类型关系图" });
    const viewBox = svg.getAttribute("viewBox")!.split(" ").map(Number);
    const canvasWidth = viewBox[2];
    const canvasHeight = viewBox[3];

    const labelBoxes = Array.from(svg.querySelectorAll(".ontology-graph-edge-label rect")).map((rect) => ({
      x: Number(rect.getAttribute("x")),
      y: Number(rect.getAttribute("y")),
      width: Number(rect.getAttribute("width")),
      height: Number(rect.getAttribute("height")),
    }));
    expect(labelBoxes).toHaveLength(4);

    const nodeBoxes = Array.from(svg.querySelectorAll(".ontology-graph-node")).map((group) => {
      const rect = group.querySelector("rect")!;
      const translate = group.getAttribute("transform")!.match(/translate\(([-\d.]+) ([-\d.]+)\)/)!;
      return {
        x: Number(translate[1]),
        y: Number(translate[2]),
        width: Number(rect.getAttribute("width")),
        height: Number(rect.getAttribute("height")),
      };
    });
    expect(nodeBoxes).toHaveLength(4);

    const overlaps = (a: (typeof labelBoxes)[number], b: (typeof labelBoxes)[number]) =>
      a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height;

    for (const box of [...labelBoxes, ...nodeBoxes]) {
      expect(box.x).toBeGreaterThanOrEqual(0);
      expect(box.y).toBeGreaterThanOrEqual(0);
      expect(box.x + box.width).toBeLessThanOrEqual(canvasWidth);
      expect(box.y + box.height).toBeLessThanOrEqual(canvasHeight);
    }
    for (let i = 0; i < labelBoxes.length; i += 1) {
      for (let j = i + 1; j < labelBoxes.length; j += 1) {
        expect(overlaps(labelBoxes[i], labelBoxes[j])).toBe(false);
      }
      for (const nodeBox of nodeBoxes) {
        expect(overlaps(labelBoxes[i], nodeBox)).toBe(false);
      }
    }
  });

  it("自环关系渲染为环状路径且标签位于节点外", () => {
    render(
      <OntologyStructureView
        schema={{
          name: "自环关系",
          types: [{ id: "category", name: "分类" }],
          relations: [
            { id: "parent", name: "父分类", source: "category", target: "category", cardinality: "one-many" },
          ],
        }}
      />,
    );

    const svg = screen.getByRole("img", { name: "实体类型关系图" });
    const edge = svg.querySelector(".ontology-graph-edge")!;
    const path = edge.querySelector("path")!.getAttribute("d")!;
    expect(path).toMatch(/^M .* C /);
    expect(screen.getByText(/父分类 · 一对多/)).toBeInTheDocument();

    const nodeGroup = svg.querySelector(".ontology-graph-node")!;
    const nodeRect = nodeGroup.querySelector("rect")!;
    const translate = nodeGroup.getAttribute("transform")!.match(/translate\(([-\d.]+) ([-\d.]+)\)/)!;
    const nodeRight = Number(translate[1]) + Number(nodeRect.getAttribute("width"));
    const labelRect = edge.querySelector(".ontology-graph-edge-label rect")!;
    const labelX = Number(labelRect.getAttribute("x"));
    expect(labelX).toBeGreaterThan(nodeRight);
  });
});
