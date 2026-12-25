import { fireEvent, render, screen } from "@testing-library/react";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import { ConfirmDialog } from "./ConfirmDialog";

function Harness({ onConfirm = vi.fn(), busy = false }: { onConfirm?: () => void; busy?: boolean }) {
  const [open, setOpen] = useState(false);
  const [cancelCount, setCancelCount] = useState(0);
  return (
    <div>
      <button type="button" onClick={() => setOpen(true)}>打开对话框</button>
      <p>取消次数：{cancelCount}</p>
      <ConfirmDialog
        open={open}
        title="测试确认标题"
        confirmLabel="确认执行"
        danger
        busy={busy}
        onConfirm={onConfirm}
        onCancel={() => {
          setCancelCount((n) => n + 1);
          setOpen(false);
        }}
      >
        <p>确认执行该操作？</p>
      </ConfirmDialog>
    </div>
  );
}

describe("ConfirmDialog 原生对话框兼容与幂等", () => {
  it("打开后取消按钮获得焦点，点击取消仅回调一次并关闭归还焦点", () => {
    render(<Harness />);
    const trigger = screen.getByRole("button", { name: "打开对话框" });
    fireEvent.click(trigger);
    trigger.focus();
    fireEvent.click(trigger);

    const dialog = screen.getByRole("heading", { name: "测试确认标题" }).closest("dialog")!;
    expect(dialog.open).toBe(true);

    fireEvent.click(screen.getByRole("button", { name: "取消" }));
    expect(screen.getByText("取消次数：1")).toBeInTheDocument();
    expect(dialog.open).toBe(false);
    expect(dialog.hasAttribute("open")).toBe(false);
    expect(screen.queryByRole("button", { name: "确认执行" })).toBeNull();
    expect(document.activeElement).toBe(trigger);
  });

  it("Esc 触发的 cancel 事件只触发一次取消，不依赖额外 close 回调", () => {
    render(<Harness />);
    fireEvent.click(screen.getByRole("button", { name: "打开对话框" }));
    const dialog = screen.getByRole("heading", { name: "测试确认标题" }).closest("dialog") as HTMLDialogElement;

    // jsdom 无原生模态关闭，显式模拟 cancel + 原生 close 后续事件也不会重复回调
    fireEvent(dialog, new Event("cancel", { cancelable: true }));
    fireEvent(dialog, new Event("close"));

    expect(screen.getByText("取消次数：1")).toBeInTheDocument();
    expect(dialog.open).toBe(false);
  });

  it("busy 时禁用确认与取消按钮，忽略 Esc 取消", () => {
    render(<Harness busy />);
    fireEvent.click(screen.getByRole("button", { name: "打开对话框" }));
    const dialog = screen.getByRole("heading", { name: "测试确认标题" }).closest("dialog") as HTMLDialogElement;
    expect(screen.getByRole("button", { name: "确认执行" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "取消" })).toBeDisabled();

    fireEvent(dialog, new Event("cancel", { cancelable: true }));
    expect(screen.getByText("取消次数：0")).toBeInTheDocument();
    expect(dialog.open).toBe(true);
  });
});
