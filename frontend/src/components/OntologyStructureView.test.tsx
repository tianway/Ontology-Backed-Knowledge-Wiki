import { render, screen, within } from "@testing-library/react";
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
    expect(within(screen.getByRole("list", { name: "实体类型关系图" })).getByText("归类到")).toBeInTheDocument();
    expect(within(screen.getByRole("list", { name: "实体类型关系图" })).getByText("资料")).toBeInTheDocument();
    expect(within(screen.getByRole("list", { name: "实体类型关系图" })).getByText("主题")).toBeInTheDocument();
    expect(screen.getByText("多对一")).toBeInTheDocument();
  });

  it("没有本体时给出清晰的空状态", () => {
    render(<OntologyStructureView schema={null} />);
    expect(screen.getByText("保存本体草稿后，这里会展示实体属性和关系。")).toBeInTheDocument();
  });
});
