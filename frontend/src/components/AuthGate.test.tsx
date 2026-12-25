import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { AuthGate } from "./AuthGate";

describe("AuthGate 表单校验与原生无障碍", () => {
  it("noValidate 自定义空值校验，账号密码关联错误提示，显隐按钮暴露 aria-pressed", async () => {
    const user = userEvent.setup();
    const onAuthenticated = vi.fn(async () => {});
    render(<AuthGate onAuthenticated={onAuthenticated} />);

    const form = screen.getByRole("button", { name: "登录工作台" }).closest("form") as HTMLFormElement;
    expect(form.noValidate).toBe(true);

    const account = screen.getByLabelText("账户");
    const password = screen.getByLabelText("密码");
    expect(account).toHaveAttribute("required");
    expect(password).toHaveAttribute("required");
    expect(account).toHaveAttribute("autocapitalize", "none");
    expect(account).toHaveAttribute("autocorrect", "off");
    expect(account).toHaveAttribute("spellcheck", "false");
    expect(account).toHaveAttribute("autocomplete", "username");

    const toggle = screen.getByRole("button", { name: "显示密码" });
    expect(toggle).toHaveAttribute("aria-pressed", "false");
    await user.click(toggle);
    expect(screen.getByRole("button", { name: "隐藏密码" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByLabelText("密码")).toHaveAttribute("type", "text");

    await user.click(screen.getByRole("button", { name: "登录工作台" }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("请输入账户和密码");
    expect(onAuthenticated).not.toHaveBeenCalled();

    expect(account).toHaveAttribute("aria-invalid", "true");
    expect(password).toHaveAttribute("aria-invalid", "true");
    const describedBy = account.getAttribute("aria-describedby");
    expect(describedBy).toBeTruthy();
    expect(document.getElementById(describedBy!)).toBe(alert);
  });
});
