import { useId, useState, type FormEvent } from "react";
import { errorMessage } from "../api";

interface AuthGateProps {
  onAuthenticated: (account: string, password: string) => Promise<void>;
}

export function AuthGate({ onAuthenticated }: AuthGateProps) {
  const [account, setAccount] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const errorId = useId();

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    const trimmedAccount = account.trim();
    if (!trimmedAccount || !password) {
      setError("请输入账户和密码。");
      return;
    }
    setError(null);
    setSubmitting(true);
    try {
      await onAuthenticated(trimmedAccount, password);
    } catch (cause) {
      setError(errorMessage(cause));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <main className="auth-shell">
      <form className="auth-card" noValidate onSubmit={handleSubmit}>
        <section className="auth-brand-panel" aria-label="知识工作台">
          <div className="auth-brand">
            <span className="auth-brand-mark" aria-hidden="true">
              <svg viewBox="0 0 24 24" width="26" height="26" focusable="false">
                <path d="M12 2.5c.7 5.4 3.1 8.8 8.5 9.5-5.4.7-7.8 4.1-8.5 9.5-.7-5.4-3.1-8.8-8.5-9.5 5.4-.7 7.8-4.1 8.5-9.5Z" fill="currentColor" />
              </svg>
            </span>
            <span>知识工作台</span>
          </div>
          <div className="auth-brand-copy">
            <h1>让每一条知识<br />都能回到原文。</h1>
            <p>从导入资料、定义本体、审核候选，到发布可回滚的知识版本。回答有据可查，引用直达精确位置。</p>
            <span className="auth-brand-line" aria-hidden="true" />
          </div>
          <p className="auth-brand-foot">独立知识库授权 · 草稿与发布版本隔离 · 每次回答保留证据</p>
        </section>
        <section className="auth-form-panel">
          <div className="auth-heading">
            <h2>登录</h2>
            <p>欢迎回来，登录以继续管理你的知识库</p>
          </div>
          <div className="field">
            <label htmlFor="auth-account">账户</label>
            <input
              id="auth-account"
              name="account"
              autoComplete="username"
              autoCapitalize="none"
              autoCorrect="off"
              spellCheck={false}
              required
              aria-invalid={error ? true : undefined}
              aria-describedby={error ? errorId : undefined}
              autoFocus
              value={account}
              onChange={(event) => setAccount(event.target.value)}
              placeholder="输入账户"
            />
          </div>
          <div className="field">
            <label htmlFor="auth-password">密码</label>
            <span className="auth-password-field">
              <input
                id="auth-password"
                name="password"
                type={showPassword ? "text" : "password"}
                autoComplete="current-password"
                required
                aria-invalid={error ? true : undefined}
                aria-describedby={error ? errorId : undefined}
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                placeholder="输入密码"
              />
              <button
                type="button"
                className="auth-password-toggle"
                onClick={() => setShowPassword((visible) => !visible)}
                aria-label={showPassword ? "隐藏密码" : "显示密码"}
                aria-pressed={showPassword}
              >
                {showPassword ? "隐藏" : "显示"}
              </button>
            </span>
          </div>
          {error ? <p id={errorId} className="error-text" role="alert">{error}</p> : null}
          <button className="primary auth-submit" type="submit" disabled={submitting}>
            {submitting ? "登录中…" : "登录工作台"}
          </button>
          <p className="auth-footnote">访问权限由知识库成员角色决定。</p>
        </section>
      </form>
    </main>
  );
}
