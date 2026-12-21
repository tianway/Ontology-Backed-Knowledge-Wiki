import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { EvaluationReportPanel } from "./EvaluationReportPanel";

describe("40 题正式评测报告", () => {
  it("展示两种方案的作答总览和中文评分维度", () => {
    render(<EvaluationReportPanel />);

    expect(screen.getByRole("heading", { name: "40 题完整评测报告" })).toBeInTheDocument();
    expect(screen.getByText("双方案共 80 条结果")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "评分维度对比" })).toBeInTheDocument();
    expect(screen.getAllByText("事实正确性").length).toBeGreaterThan(1);
    expect(screen.getAllByText("跨文件覆盖").length).toBeGreaterThan(1);
    expect(screen.queryByText("factual_correctness")).not.toBeInTheDocument();
  });

  it("支持按题目关键词筛选并查看两种方案的结果", () => {
    render(<EvaluationReportPanel />);

    const search = screen.getByRole("textbox", { name: "搜索题目" });
    fireEvent.change(search, { target: { value: "eval-001" } });

    expect(screen.getByText("显示 1 / 40 题")).toBeInTheDocument();
    const question = screen.getByText("eval-001").closest("details");
    expect(question).not.toBeNull();
    if (!question) return;

    fireEvent.click(within(question).getByText(/行政许可申请被受理后/));
    expect(within(question).getByText("知识 Wiki")).toBeInTheDocument();
    expect(within(question).getByText("向量检索基线")).toBeInTheDocument();
    expect(within(question).getByText(/受理不等于取得许可/)).toBeInTheDocument();
  });
});
