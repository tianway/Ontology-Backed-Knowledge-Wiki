import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { DocumentsPanel } from "./DocumentsPanel";
import type { KnowledgeApi } from "../api";
import type { DocumentRecord } from "../types";

const document: DocumentRecord = { id: "source-1", title: "行政复议资料", filename: "review.pdf" };

function renderPanel(deleteDocument: ReturnType<typeof vi.fn>, onChanged = vi.fn(), role = "editor") {
  const apiClient = { deleteDocument } as unknown as KnowledgeApi;
  render(
    <DocumentsPanel
      apiClient={apiClient}
      kbId="kb-1"
      revision={17}
      role={role}
      documents={[document]}
      jobs={[]}
      onChanged={onChanged}
    />,
  );
  return { onChanged };
}

describe("DocumentsPanel document removal", () => {
  it("asks for confirmation and allows cancellation", () => {
    const deleteDocument = vi.fn();
    renderPanel(deleteDocument);

    fireEvent.click(screen.getByRole("button", { name: "移除资料" }));
    expect(screen.getByText(/仅从当前草稿移除/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "取消" }));

    expect(screen.queryByRole("button", { name: "确认移除" })).toBeNull();
    expect(deleteDocument).not.toHaveBeenCalled();
  });

  it("deletes the source, refreshes the panel and shows success", async () => {
    const deleteDocument = vi.fn().mockResolvedValue(undefined);
    const { onChanged } = renderPanel(deleteDocument);

    fireEvent.click(screen.getByRole("button", { name: "移除资料" }));
    fireEvent.click(screen.getByRole("button", { name: "确认移除" }));

    await waitFor(() => expect(deleteDocument).toHaveBeenCalledWith("kb-1", "source-1", 17));
    await waitFor(() => expect(onChanged).toHaveBeenCalledTimes(1));
    expect(await screen.findByRole("status")).toHaveTextContent("已移除资料：行政复议资料");
  });

  it("shows API errors and leaves the confirmation available for retry", async () => {
    const deleteDocument = vi.fn().mockRejectedValue(new Error("资料删除失败"));
    renderPanel(deleteDocument);

    fireEvent.click(screen.getByRole("button", { name: "移除资料" }));
    fireEvent.click(screen.getByRole("button", { name: "确认移除" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("资料删除失败");
    expect(screen.getByRole("button", { name: "确认移除" })).toBeTruthy();
  });

  it("does not show removal controls for reviewers or readers", () => {
    renderPanel(vi.fn(), vi.fn(), "reviewer");
    expect(screen.queryByRole("button", { name: "移除资料" })).toBeNull();
  });
});
