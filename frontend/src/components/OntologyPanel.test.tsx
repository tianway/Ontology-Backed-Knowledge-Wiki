import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { KnowledgeApi } from "../api";
import type { KbDetail } from "../types";
import { OntologyPanel } from "./OntologyPanel";

function makeDetail(role = "owner"): KbDetail {
  return {
    id: "kb-1",
    name: "本体测试库",
    revision: 4,
    active: null,
    state: "uninitialized",
    role,
    draft: {
      ontology: {
        name: "已保存本体",
        types: [{ id: "saved-type", name: "已存类型", properties: [] }],
        relations: [],
      },
      ontology_version: "onto-1",
      documents: [{ id: "doc-1", title: "资料一" }],
      pages: [],
      graph: { entities: [], relations: [], claims: [] },
    },
    jobs: [],
    versions: [],
  };
}

function renderPanel(role = "owner", overrides: Record<string, unknown> = {}) {
  const detail = makeDetail(role);
  const apiClient = {
    listOntologyVersions: vi.fn(async () => []),
    listOntologyCandidates: vi.fn(async () => []),
    saveOntology: vi.fn(async (_kb: string, revision: number, ontology: unknown) => ({
      revision: revision + 1,
      ontology,
      affected: { entities: [], relations: [], pages: [] },
    })),
    ...overrides,
  } as unknown as KnowledgeApi;
  const onChanged = vi.fn(async () => {});
  render(<OntologyPanel apiClient={apiClient} kbId="kb-1" detail={detail} onChanged={onChanged} />);
  return { apiClient, onChanged };
}

describe("OntologyPanel 任务 2.5 编辑体验", () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it("5 个原按钮按主流程与次级工具两行分层摆放，保留角色可见性", async () => {
    renderPanel("owner");
    await act(async () => {});
    const mainButtons = ["校验本体", "保存草稿", "审核通过并生成版本"].map((name) =>
      screen.getByRole("button", { name }),
    );
    const secondRowButtons = ["从资料生成本体候选", "填入空白模板"].map((name) =>
      screen.getByRole("button", { name }),
    );

    const mainRow = mainButtons[0].closest(".button-row");
    expect(mainRow).not.toBeNull();
    mainButtons.forEach((button) => expect(button.closest(".button-row")).toBe(mainRow));
    const secondaryRow = secondRowButtons[0].closest(".button-row");
    expect(secondaryRow).not.toBeNull();
    expect(secondaryRow).not.toBe(mainRow);
    secondRowButtons.forEach((button) => expect(button.closest(".button-row")).toBe(secondaryRow));
    expect(screen.getByRole("button", { name: "格式化 JSON" })).toBeInTheDocument();
    await act(async () => {});
  });

  it("支持已保存结构与预览当前编辑切换，预览 300ms 防抖解析并在语法错误时提示", async () => {
    vi.useFakeTimers();
    renderPanel("owner");

    // 默认展示已保存结构
    expect(screen.getByRole("heading", { name: "已保存本体" })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "预览当前编辑" }));
    act(() => {
      vi.advanceTimersByTime(300);
    });
    expect(screen.getByRole("heading", { name: "已保存本体" })).toBeInTheDocument();

    const editor = screen.getByLabelText("本体 JSON");
    fireEvent.change(editor, { target: { value: "{invalid-json" } });
    act(() => {
      vi.advanceTimersByTime(299);
    });
    expect(screen.queryByText("JSON 语法有误，修正后展示预览")).not.toBeInTheDocument();
    act(() => {
      vi.advanceTimersByTime(1);
    });
    expect(screen.getByText("JSON 语法有误，修正后展示预览")).toBeInTheDocument();

    fireEvent.change(editor, {
      target: { value: '{"name":"正在编辑的新本体","types":[{"id":"t1","name":"新类型"}],"relations":[]}' },
    });
    act(() => {
      vi.advanceTimersByTime(300);
    });
    expect(screen.getByRole("heading", { name: "正在编辑的新本体" })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "已保存结构" }));
    expect(screen.getByRole("heading", { name: "已保存本体" })).toBeInTheDocument();
    await act(async () => {});
  });

  it("格式化 JSON 美化排版，语法错误时走错误提示", async () => {
    renderPanel("owner");
    const editor = screen.getByLabelText("本体 JSON") as HTMLTextAreaElement;
    fireEvent.change(editor, { target: { value: '{"name":"紧凑","types":[],"relations":[]}' } });
    fireEvent.click(screen.getByRole("button", { name: "格式化 JSON" }));
    expect(editor.value).toBe('{\n  "name": "紧凑",\n  "types": [],\n  "relations": []\n}');

    fireEvent.change(editor, { target: { value: "{bad" } });
    fireEvent.click(screen.getByRole("button", { name: "格式化 JSON" }));
    expect((await screen.findAllByRole("alert"))[0]).toHaveTextContent(/JSON 解析失败/);
  });

  it("Ctrl+S 在 dirty 时拦截浏览器默认保存并触发保存草稿", async () => {
    const { apiClient } = renderPanel("owner");
    const editor = screen.getByLabelText("本体 JSON");

    // 未修改 dirty=false 时不重复保存
    fireEvent.keyDown(editor, { key: "s", ctrlKey: true });
    expect(apiClient.saveOntology).not.toHaveBeenCalled();

    fireEvent.change(editor, { target: { value: '{"name":"快捷键保存","types":[],"relations":[]}' } });
    const prevented = fireEvent.keyDown(editor, { key: "s", ctrlKey: true });
    expect(prevented).toBe(false); // defaultPrevented 被拦截
    await vi.waitFor(() => expect(apiClient.saveOntology).toHaveBeenCalledTimes(1));
    expect(await screen.findByText(/本体草稿已保存/)).toBeInTheDocument();
  });
});
