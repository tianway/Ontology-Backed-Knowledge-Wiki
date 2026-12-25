import { useEffect, useId, useRef, type ReactNode } from "react";

interface ConfirmDialogProps {
  open: boolean;
  title: string;
  children: ReactNode;
  confirmLabel: string;
  cancelLabel?: string;
  danger?: boolean;
  busy?: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}

function safeShowModal(dialog: HTMLDialogElement) {
  if (dialog.open) return;
  if (typeof dialog.showModal === "function") {
    dialog.showModal();
  } else {
    // jsdom 26 回退：无 showModal 时通过 open 属性让对话框可见
    dialog.setAttribute("open", "");
  }
}

function safeClose(dialog: HTMLDialogElement) {
  if (!dialog.open) return;
  if (typeof dialog.close === "function") {
    dialog.close();
  } else {
    dialog.removeAttribute("open");
  }
}

export function ConfirmDialog({
  open,
  title,
  children,
  confirmLabel,
  cancelLabel = "取消",
  danger = false,
  busy = false,
  onConfirm,
  onCancel,
}: ConfirmDialogProps) {
  const ref = useRef<HTMLDialogElement | null>(null);
  const cancelRef = useRef<HTMLButtonElement | null>(null);
  const returnFocusRef = useRef<HTMLElement | null>(null);
  const wasOpenRef = useRef(false);
  const titleId = useId();

  // 由 open prop 单向驱动原生对话框开关，所有回调只由用户交互显式触发一次
  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (open) {
      if (!wasOpenRef.current) {
        returnFocusRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
      }
      safeShowModal(dialog);
      wasOpenRef.current = true;
      // 原生 autoFocus 在持久挂载后 open 由 false->true 时不会再次触发，显式聚焦安全按钮
      cancelRef.current?.focus();
    } else if (wasOpenRef.current) {
      safeClose(dialog);
      wasOpenRef.current = false;
      const target = returnFocusRef.current;
      returnFocusRef.current = null;
      if (target && document.contains(target)) {
        target.focus();
      }
    }
  }, [open]);

  useEffect(() => {
    return () => {
      if (ref.current && wasOpenRef.current) {
        safeClose(ref.current);
        wasOpenRef.current = false;
      }
    };
  }, []);

  return (
    <dialog
      ref={ref}
      className={`confirm-dialog${danger ? " confirm-dialog-danger" : ""}`}
      aria-labelledby={titleId}
      onCancel={(event) => {
        // 拦截原生 Esc 自动关闭，统一由父组件把 open 置 false 驱动关闭
        event.preventDefault();
        if (!busy) onCancel();
      }}
    >
      <div className="confirm-dialog-inner">
        <h2 id={titleId}>{title}</h2>
        <div className="confirm-dialog-body">{children}</div>
        <div className="button-row confirm-dialog-actions">
          <button ref={cancelRef} type="button" disabled={busy} onClick={onCancel}>
            {cancelLabel}
          </button>
          <button
            type="button"
            className={danger ? "danger-action" : "primary"}
            disabled={busy}
            onClick={onConfirm}
          >
            {confirmLabel}
          </button>
        </div>
      </div>
    </dialog>
  );
}
