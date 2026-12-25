import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { CandidatesPanel } from "./CandidatesPanel";
import type { KnowledgeApi } from "../api";
import type { CandidateRecord, JobRecord } from "../types";

function renderPanel(
  candidates: CandidateRecord[],
  confirmCandidate: ReturnType<typeof vi.fn>,
  jobs: JobRecord[] = [],
) {
  const apiClient = {
    listCandidates: vi.fn(async () => candidates.map((item) => ({ ...item }))),
    confirmCandidate,
  } as unknown as KnowledgeApi;
  return render(
    <CandidatesPanel
      apiClient={apiClient}
      kbId="kb-1"
      revision={4}
      ontologyVersion="onto-1"
      jobs={jobs}
      role="editor"
      onChanged={vi.fn()}
    />,
  );
}

function candidate(id: string, label = id): CandidateRecord {
  return { id, label, status: "pending", kind: "entity", type: "record" };
}

describe("CandidatesPanel bulk approval", () => {
  it("keeps an earlier extraction task visible after the panel is mounted again", async () => {
    const job = { id: "extract-1", kind: "extract", filename: "法规资料.docx", state: "completed", progress: 100 };
    const confirmCandidate = vi.fn();
    const { unmount } = renderPanel([], confirmCandidate, [job]);

    expect(await screen.findByText("法规资料.docx")).toBeInTheDocument();
    expect(screen.getByText("已完成")).toBeInTheDocument();
    unmount();
    renderPanel([], confirmCandidate, [job]);
    expect(await screen.findByText("法规资料.docx")).toBeInTheDocument();
  });

  it("confirms only the selected candidates", async () => {
    const records = [candidate("cand-1", "甲"), candidate("cand-2", "乙"), candidate("cand-3", "丙")];
    const confirmCandidate = vi.fn(async (_kb: string, id: string, revision?: number) => {
      const item = records.find((record) => record.id === id);
      if (item) item.status = "confirmed";
      return { revision: (revision ?? 0) + 1 };
    });
    renderPanel(records, confirmCandidate);

    await screen.findByText("甲");
    fireEvent.click(screen.getByRole("checkbox", { name: "选择候选 甲" }));
    fireEvent.click(screen.getByRole("button", { name: "通过选中项" }));

    await waitFor(() => expect(confirmCandidate).toHaveBeenCalledTimes(1));
    expect(confirmCandidate).toHaveBeenCalledWith("kb-1", "cand-1", 4);
    expect(await screen.findByRole("status")).toHaveTextContent("已通过 1 条候选");
  });

  it("passes all pending candidates and keeps a failed item with its error", async () => {
    const records = [candidate("cand-1", "甲"), candidate("cand-2", "乙")];
    const confirmCandidate = vi.fn(async (_kb: string, id: string) => {
      if (id === "cand-2") throw new Error("校验失败");
      const item = records.find((record) => record.id === id);
      if (item) item.status = "confirmed";
      return { revision: 5 };
    });
    renderPanel(records, confirmCandidate);

    await screen.findByText("甲");
    fireEvent.click(screen.getByRole("button", { name: "全部通过" }));

    await waitFor(() => expect(confirmCandidate).toHaveBeenCalledTimes(2));
    expect(await screen.findByText(/批量通过失败：校验失败/)).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("已通过 1 条候选，1 条失败");
    expect(screen.getByRole("checkbox", { name: "选择候选 乙" })).toBeChecked();
  });
});

describe("CandidatesPanel 轮询生命周期与角色权限", () => {
  it("组件卸载后停止候选抽取任务轮询", async () => {
    vi.useFakeTimers();
    try {
      let getJobCount = 0;
      const apiClient = {
        listCandidates: vi.fn(async () => []),
        extractCandidates: vi.fn(async () => ({
          jobs: [{ id: "extract-9", kind: "extract", state: "queued" }],
          candidates: [],
          count: 0,
        })),
        getJob: vi.fn(async () => {
          getJobCount += 1;
          return { id: "extract-9", kind: "extract", state: "building", progress: 20 };
        }),
      } as unknown as KnowledgeApi;
      const { unmount } = render(
        <CandidatesPanel
          apiClient={apiClient}
          kbId="kb-1"
          revision={4}
          ontologyVersion="onto-1"
          jobs={[]}
          role="editor"
          onChanged={vi.fn()}
        />,
      );

      await act(async () => {
        await vi.advanceTimersByTimeAsync(50);
      });
      await act(async () => {
        fireEvent.click(screen.getByRole("button", { name: "为现有资料生成候选" }));
      });
      await act(async () => {
        await vi.advanceTimersByTimeAsync(1700);
      });
      expect(getJobCount).toBeGreaterThan(0);

      unmount();
      const countAtUnmount = getJobCount;
      await act(async () => {
        await vi.advanceTimersByTimeAsync(5000);
      });
      expect(getJobCount).toBe(countAtUnmount);
    } finally {
      vi.useRealTimers();
    }
  });

  it("reviewer 仅查看候选内容，不显示生成、确认、批量、取消或重试入口", async () => {
    const records = [candidate("cand-1", "甲")];
    const apiClient = {
      listCandidates: vi.fn(async () => records.map((item) => ({ ...item }))),
      confirmCandidate: vi.fn(),
      cancelJob: vi.fn(),
      retryJob: vi.fn(),
    } as unknown as KnowledgeApi;
    render(
      <CandidatesPanel
        apiClient={apiClient}
        kbId="kb-1"
        revision={4}
        ontologyVersion="onto-1"
        jobs={[
          { id: "ext-run", kind: "extract", state: "building" },
          { id: "ext-fail", kind: "extract", state: "failed" },
        ]}
        role="reviewer"
        onChanged={vi.fn()}
      />,
    );

    expect(await screen.findByText("甲")).toBeInTheDocument();
    expect(screen.getByText(/当前角色仅可查看候选/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "为现有资料生成候选" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "确认加入草稿" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "取消任务" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "重试抽取" })).not.toBeInTheDocument();
    expect(screen.queryByLabelText("批量候选审核")).not.toBeInTheDocument();
    expect(screen.queryByRole("checkbox", { name: "选择候选 甲" })).not.toBeInTheDocument();
  });
});


describe("CandidatesPanel 任务 2.4 拒绝闭环与可读性", () => {
  function setupReject(role = "editor") {
    const records = [
      { ...candidate("cand-1", "甲"), properties: { code: "A-1", nested: { level: 2 } } },
      candidate("cand-2", "乙"),
    ];
    const rejectCandidate = vi.fn(async (_kb: string, id: string, revision: number) => {
      const target = records.find((item) => item.id === id);
      if (target) target.status = "rejected";
      return { revision: revision + 1 };
    });
    const onChanged = vi.fn(async () => {});
    const apiClient = {
      listCandidates: vi.fn(async () => records.map((item) => ({ ...item }))),
      confirmCandidate: vi.fn(),
      rejectCandidate,
    } as unknown as KnowledgeApi;
    render(
      <CandidatesPanel
        apiClient={apiClient}
        kbId="kb-1"
        revision={12}
        ontologyVersion="onto-1"
        jobs={[]}
        role={role}
        onChanged={onChanged}
      />,
    );
    return { records, rejectCandidate, onChanged };
  }

  it("全选 checkbox 部分选中时设置 indeterminate，属性改为 dl.meta-grid 展示", async () => {
    setupReject();
    await screen.findByText("甲");

    const selectAll = screen.getByRole("checkbox", { name: "全选待审核候选" }) as HTMLInputElement;
    expect(selectAll.indeterminate).toBe(false);

    fireEvent.click(screen.getByRole("checkbox", { name: "选择候选 甲" }));
    expect(selectAll.indeterminate).toBe(true);
    expect(selectAll.checked).toBe(false);

    fireEvent.click(screen.getByRole("checkbox", { name: "选择候选 乙" }));
    expect(selectAll.indeterminate).toBe(false);
    expect(selectAll.checked).toBe(true);

    expect(screen.getByText("code")).toBeInTheDocument();
    expect(screen.getByText("A-1")).toBeInTheDocument();
    expect(screen.getByText('{"level":2}')).toBeInTheDocument();
  });

  it("editor 对 pending 候选打开确认拒绝弹窗，携带整数 revision 与可选理由，成功后刷新并显示已拒绝", async () => {
    const { rejectCandidate, onChanged } = setupReject();
    await screen.findByText("甲");

    fireEvent.click(screen.getAllByRole("button", { name: "拒绝" })[0]);
    expect(screen.getByRole("heading", { name: /拒绝候选/ })).toBeInTheDocument();
    const dialog = document.querySelector("dialog.confirm-dialog") as HTMLDialogElement;
    expect(dialog.open).toBe(true);
    expect(rejectCandidate).not.toHaveBeenCalled();

    fireEvent.change(screen.getByLabelText("拒绝原因"), { target: { value: "不属于目标本体" } });
    fireEvent.click(screen.getByRole("button", { name: "确认拒绝" }));

    await waitFor(() => expect(dialog.open).toBe(false));
    expect(rejectCandidate).toHaveBeenCalledWith("kb-1", "cand-1", 12, "不属于目标本体");
    await waitFor(() => expect(onChanged).toHaveBeenCalled());
    expect(await screen.findAllByText("已拒绝")).not.toHaveLength(0);
  });

  it("reviewer 不显示拒绝按钮，非 pending 候选不显示拒绝操作", async () => {
    setupReject("reviewer");
    await screen.findByText("甲");
    expect(screen.queryByRole("button", { name: "拒绝" })).toBeNull();

    const confirmed: CandidateRecord = { ...candidate("cand-ok", "已确认项"), status: "confirmed" };
    const apiClient = {
      listCandidates: vi.fn(async () => [confirmed]),
    } as unknown as KnowledgeApi;
    render(
      <CandidatesPanel
        apiClient={apiClient}
        kbId="kb-1"
        revision={4}
        ontologyVersion="onto-1"
        jobs={[]}
        role="editor"
        onChanged={vi.fn()}
      />,
    );
    expect(await screen.findByText("已确认项")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "拒绝" })).toBeNull();
  });
});
