import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { KnowledgeApi } from "../api";
import type { KbDetail } from "../types";
import { PublishPanel } from "./PublishPanel";

function makeDetail(overrides: Partial<KbDetail> = {}): KbDetail {
  return {
    id: "kb-1",
    name: "测试库",
    revision: 3,
    active: "rel-1",
    state: "published",
    role: "owner",
    draft: {
      ontology: { name: "本体", types: [{ id: "t", name: "类型" }] },
      ontology_version: "onto-1",
      documents: [],
      pages: [],
      graph: { entities: [], relations: [], claims: [] },
    },
    jobs: [],
    versions: [],
    ...overrides,
  };
}

describe("PublishPanel P0 修复", () => {
  it("统计标题只计算 publish 类型任务数量", async () => {
    const apiClient = { listReleases: vi.fn(async () => []) } as unknown as KnowledgeApi;
    const detail = makeDetail({
      jobs: [
        { id: "parse-1", kind: "parse", state: "failed" },
        { id: "parse-2", kind: "parse", state: "queued" },
        { id: "pub-1", kind: "publish", state: "failed" },
      ],
    });
    render(<PublishPanel apiClient={apiClient} kbId="kb-1" detail={detail} onChanged={vi.fn()} />);

    expect(screen.getByRole("heading", { name: "发布任务（1）" })).toBeInTheDocument();
    expect(await screen.findByText("pub-1")).toBeInTheDocument();
    expect(screen.queryByText("parse-1")).not.toBeInTheDocument();
  });

  it("发布任务状态回流为 cancelled 时停止轮询并提示已取消", async () => {
    const getJob = vi.fn(async () => ({ id: "pub-9", state: "cancelled" }));
    const apiClient = {
      listReleases: vi.fn(async () => []),
      publish: vi.fn(async () => ({ id: "pub-9", state: "queued" })),
      getJob,
    } as unknown as KnowledgeApi;
    render(
      <PublishPanel
        apiClient={apiClient}
        kbId="kb-1"
        detail={makeDetail()}
        onChanged={vi.fn()}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "发布当前草稿" }));
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent(/已取消/), { timeout: 2500 });
    expect(screen.queryByText(/发布完成/)).not.toBeInTheDocument();
    const callsAfterCancel = getJob.mock.calls.length;
    await new Promise((resolve) => setTimeout(resolve, 500));
    expect(getJob.mock.calls.length).toBe(callsAfterCancel);
  });

  it("editor 角色不显示发布与回滚按钮，也不显示重试发布任务", async () => {
    const detail = makeDetail({
      role: "editor",
      jobs: [{ id: "pub-fail", kind: "publish", state: "failed" }],
      versions: [{ id: "rel-0", version: "rel-0", active: false }],
    });
    const apiClient = { listReleases: vi.fn(async () => detail.versions) } as unknown as KnowledgeApi;
    render(<PublishPanel apiClient={apiClient} kbId="kb-1" detail={detail} onChanged={vi.fn()} />);

    expect(screen.queryByRole("button", { name: "发布当前草稿" })).not.toBeInTheDocument();
    await screen.findByText("rel-0");
    expect(screen.queryByRole("button", { name: "重试发布任务" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "回滚到此版本" })).not.toBeInTheDocument();
  });


  it("回滚需二次确认：Esc 取消不发请求，确认失败保留弹窗并显示 alert，成功才关闭", async () => {
    const rollback = vi.fn()
      .mockRejectedValueOnce(new Error("回滚版本不存在"))
      .mockResolvedValueOnce({ active: "rel-0", version: "rel-0", state: "published", epoch: 2 });
    const detail = makeDetail({
      active: "rel-1",
      versions: [
        { id: "rel-1", version: "rel-1", active: true },
        { id: "rel-0", version: "rel-0", active: false },
      ],
    });
    const apiClient = {
      listReleases: vi.fn(async () => detail.versions),
      rollback,
    } as unknown as KnowledgeApi;
    render(<PublishPanel apiClient={apiClient} kbId="kb-1" detail={detail} onChanged={vi.fn()} />);

    await screen.findByText("rel-0");
    const trigger = screen.getByRole("button", { name: "回滚到此版本" });
    trigger.focus();
    fireEvent.click(trigger);

    let dialog = screen.getByRole("heading", { name: "回滚到版本 rel-0" }).closest("dialog") as HTMLDialogElement;
    expect(dialog.open).toBe(true);
    expect(screen.getByText(/不会删除其他历史版本/)).toBeInTheDocument();
    expect(rollback).not.toHaveBeenCalled();

    fireEvent(dialog, new Event("cancel", { cancelable: true }));
    expect(dialog.open).toBe(false);
    expect(rollback).not.toHaveBeenCalled();
    expect(document.activeElement).toBe(trigger);

    fireEvent.click(trigger);
    dialog = screen.getByRole("heading", { name: "回滚到版本 rel-0" }).closest("dialog") as HTMLDialogElement;
    fireEvent.click(screen.getByRole("button", { name: "确认回滚" }));
    await waitFor(() => expect(rollback).toHaveBeenCalledTimes(1));
    expect(await screen.findByRole("alert")).toHaveTextContent("回滚版本不存在");
    expect(dialog.open).toBe(true);

    fireEvent.click(screen.getByRole("button", { name: "确认回滚" }));
    await waitFor(() => expect(dialog.open).toBe(false));
    expect(rollback).toHaveBeenCalledTimes(2);
    expect(rollback).toHaveBeenLastCalledWith("kb-1", "rel-0");
    expect(screen.getByRole("status")).toHaveTextContent("已回滚到版本 rel-0");
  });
});
