import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { OntologyRelationMap } from "./OntologyRelationMap";

describe("本体有向关系图", () => {
  it("整体展示实体网络，并可选中关系查看方向与说明", () => {
    render(
      <OntologyRelationMap
        coreRelations={[
          {
            name: "DOCUMENTS",
            subject_type: "Source",
            object_type: "Regulation",
            description: "来源文档包含法规。",
          },
          {
            name: "AMENDS",
            subject_type: "Regulation",
            object_type: "Regulation",
            description: "法规可以修订其他法规。",
          },
        ]}
        relations={[
          {
            name: "SUBMITS",
            label: "提交",
            subject_type: "Applicant",
            object_type: "Application",
            description: "申请人提交申请记录。",
          },
        ]}
        entityTypes={[
          { name: "Applicant", label: "申请人", description: "", properties: [] },
          { name: "Application", label: "申请", description: "", properties: [] },
        ]}
      />,
    );

    const graph = screen.getByRole("group", { name: "核心关系有向关系图" });
    expect(graph).toBeInTheDocument();
    expect(within(graph).getByText("来源")).toBeInTheDocument();
    expect(within(graph).getByText("法规")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /来源 指向 法规/ }));
    expect(screen.getAllByText("包含法规").length).toBeGreaterThan(0);
    expect(screen.getByText("来源文档包含法规。")).toBeInTheDocument();
    expect(within(graph).getAllByRole("button")).toHaveLength(1);
    fireEvent.click(screen.getByRole("button", { name: /全部关系/ }));
    expect(within(graph).getAllByRole("button")).toHaveLength(2);
    fireEvent.click(screen.getByRole("button", { name: /法规 指向 法规/ }));
    expect(screen.getByText("法规可以修订其他法规。")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /场景关系/ }));
    expect(screen.getByRole("group", { name: "场景关系有向关系图" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /申请人 指向 申请/ }));
    expect(screen.getAllByText("提交").length).toBeGreaterThan(0);
    expect(screen.getByText("申请人提交申请记录。")).toBeInTheDocument();
  });
});
