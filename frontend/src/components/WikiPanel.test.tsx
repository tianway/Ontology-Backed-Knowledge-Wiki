import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ApiClientError, type KnowledgeApi } from "../api";
import type { WikiPage } from "../types";
import { WikiPanel } from "./WikiPanel";

const p1: WikiPage = { id: "page-1", title: "第一页", body: "第一页正文", evidence: [] };
const p2: WikiPage = { id: "page-2", title: "第二页", body: "第二页正文", evidence: [] };

function setup(overrides: Partial<{ readOnly: boolean; revision: number }> = {}) {
  let serverRevision = overrides.revision ?? 5;
  let serverPages = [p1, p2].map((page) => ({ ...page, evidence: [...page.evidence] }));
  const getPages = vi.fn(async () => ({
    pages: serverPages.map((page) => ({ ...page, evidence: [...page.evidence] })),
    revision: serverRevision,
  }));
  const savePages = vi.fn(async (_kb: string, _rev: number, pages: WikiPage[]) => {
    serverPages = pages.map((page) => ({ ...page, evidence: [...page.evidence] }));
    serverRevision += 1;
    return {
      pages: serverPages.map((page) => ({ ...page, evidence: [...page.evidence] })),
      revision: serverRevision,
    };
  });
  const apiClient = { getPages, savePages } as unknown as KnowledgeApi;
  const onChanged = vi.fn(async () => {});
  const view = render(
    <WikiPanel
      apiClient={apiClient}
      kbId="kb-1"
      revision={serverRevision}
      readOnly={overrides.readOnly ?? false}
      onChanged={onChanged}
    />,
  );
  return {
    ...view,
    getPages,
    savePages,
    onChanged,
    apiClient,
    getServerRevision: () => serverRevision,
    setServerPages: (pages: WikiPage[], rev: number) => {
      serverPages = pages;
      serverRevision = rev;
    },
  };
}

describe("WikiPanel P0 状态与版本控制", () => {
  it("保存非首页页面后不跳回第一页，并保留选中页与标题", async () => {
    const ctx = setup();
    fireEvent.click(await screen.findByRole("button", { name: /第二页/ }));
    const titleInput = screen.getByLabelText("页面标题");
    fireEvent.change(titleInput, { target: { value: "第二页修改后标题" } });
    fireEvent.click(screen.getByRole("button", { name: "保存页面草稿" }));

    expect(await screen.findByText("页面草稿已保存。")).toBeInTheDocument();
    expect(screen.getByLabelText("页面标题")).toHaveValue("第二页修改后标题");
    // 模拟 onChanged 拉取新 detail 后 revision 变化
    ctx.rerender(
      <WikiPanel
        apiClient={ctx.apiClient}
        kbId="kb-1"
        revision={ctx.getServerRevision()}
        readOnly={false}
        onChanged={ctx.onChanged}
      />,
    );
    await new Promise((resolve) => setTimeout(resolve, 30));
    expect(screen.getByLabelText("页面标题")).toHaveValue("第二页修改后标题");
    expect(screen.getByRole("button", { name: /第二页修改后标题/ })).toHaveClass("active");
  });

  it("本地有未保存修改时 revision 变化不覆盖表单并给出提示", async () => {
    const ctx = setup();
    fireEvent.click(await screen.findByRole("button", { name: /第二页/ }));
    fireEvent.change(screen.getByLabelText("页面标题"), { target: { value: "未保存的本地标题" } });

    ctx.setServerPages([p1, { ...p2, title: "服务端标题" }], 8);
    ctx.rerender(
      <WikiPanel
        apiClient={ctx.apiClient}
        kbId="kb-1"
        revision={8}
        readOnly={false}
        onChanged={ctx.onChanged}
      />,
    );

    expect(await screen.findByText(/知识库基准修订已更新（当前表单有未保存修改）/)).toBeInTheDocument();
    expect(screen.getByLabelText("页面标题")).toHaveValue("未保存的本地标题");
  });

  it("保存遇 409 冲突提示草稿已更新并提供手动重新加载最新草稿", async () => {
    const ctx = setup();
    await screen.findByLabelText("页面标题");
    ctx.savePages.mockRejectedValueOnce(
      new ApiClientError("并发冲突", { status: 409, currentRevision: 12 }),
    );
    fireEvent.change(screen.getByLabelText("页面标题"), { target: { value: "冲突修改" } });
    fireEvent.click(screen.getByRole("button", { name: "保存页面草稿" }));

    expect(await screen.findByRole("alert")).toHaveTextContent(/草稿已被其他操作更新/);
    const reloadButton = screen.getByRole("button", { name: "重新加载最新草稿" });

    ctx.setServerPages([{ ...p1, title: "他人最新标题" }, p2], 12);
    fireEvent.click(reloadButton);

    await waitFor(() => expect(screen.getByLabelText("页面标题")).toHaveValue("他人最新标题"));
    expect(ctx.getPages.mock.calls.length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText(/当前基准修订：12/)).toBeInTheDocument();
  });

  it("只读角色无法编辑或保存 Wiki 页面", async () => {
    setup({ readOnly: true });
    const titleInput = await screen.findByLabelText("页面标题");
    expect(titleInput).toHaveAttribute("readonly");
    expect(screen.getByLabelText("页面正文")).toHaveAttribute("readonly");
    expect(screen.queryByRole("button", { name: "保存页面草稿" })).not.toBeInTheDocument();
  });
});


describe("WikiPanel 任务 2.5 证据候选与阅读视图", () => {
  it("证据文档标识保留输入框并提供 datalist 关联已导入文档", async () => {
    const apiClient = {
      getPages: vi.fn(async () => ({ pages: [p1], revision: 5 })),
    } as unknown as KnowledgeApi;
    render(
      <WikiPanel
        apiClient={apiClient}
        kbId="kb-1"
        revision={5}
        documents={[{ id: "doc-1", title: "团队手册", filename: "guide.md" }, { id: "doc-2", title: "制度汇编" }]}
        onChanged={vi.fn()}
      />,
    );
    const input = await screen.findByLabelText("证据文档标识");
    const listId = input.getAttribute("list");
    expect(listId).toBeTruthy();
    const datalist = document.getElementById(listId!);
    expect(datalist?.tagName).toBe("DATALIST");
    expect(datalist?.querySelector('option[value="doc-1"]')).not.toBeNull();
    expect(datalist?.querySelector('option[value="doc-2"]')).not.toBeNull();
  });

  it("只读模式支持切换零依赖阅读视图并保留默认只读源码 textarea", async () => {
    const pagesClient = {
      getPages: vi.fn(async () => ({ pages: [{ ...p1, body: "## 标题\n\n正文段落" }], revision: 5 })),
    } as unknown as KnowledgeApi;
    render(
      <WikiPanel
        apiClient={pagesClient}
        kbId="kb-1"
        revision={5}
        readOnly
        onChanged={vi.fn()}
      />,
    );
    expect(await screen.findByLabelText("页面正文")).toHaveAttribute("readonly");
    fireEvent.click(screen.getByRole("button", { name: "阅读视图" }));
    const reader = screen.getByLabelText("页面阅读视图");
    expect(reader).toHaveTextContent("正文段落");
    expect(screen.queryByLabelText("页面正文")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "正文源码" }));
    expect(screen.getByLabelText("页面正文")).toHaveAttribute("readonly");
  });
});
