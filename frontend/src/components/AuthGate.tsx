import { useState, type FormEvent } from "react";

interface AuthGateProps {
  onAuthenticated: (token: string) => void;
}

export function AuthGate({ onAuthenticated }: AuthGateProps) {
  const [value, setValue] = useState("");
  const [error, setError] = useState<string | null>(null);

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    const trimmed = value.trim();
    if (!trimmed) {
      setError("请输入访问令牌。");
      return;
    }
    setError(null);
    onAuthenticated(trimmed);
  }

  return (
    <div className="auth-shell">
      <form className="auth-card" onSubmit={handleSubmit}>
        <h1>知识工作台</h1>
        <p className="muted">请输入管理员提供的访问令牌以继续。</p>
        <label className="field">
          <span>访问令牌</span>
          <input
            aria-label="访问令牌"
            type="password"
            autoComplete="off"
            value={value}
            onChange={(event) => setValue(event.target.value)}
            placeholder="Bearer token"
          />
        </label>
        {error ? <p className="error-text" role="alert">{error}</p> : null}
        <button className="primary" type="submit">进入工作台</button>
      </form>
    </div>
  );
}
