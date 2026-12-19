import { FormEvent, useState } from "react";
import type { AnswerResponse, QueryMode, QuerySubmission, UserRole } from "../types";
import { USER_ROLE_OPTIONS } from "../types";
import { ApiClientError } from "../api";
import { AnswerView } from "./AnswerView";

export const EXAMPLE_QUESTIONS = [
  "窗口收到的许可申请少了材料，最晚什么时候要一次性通知补正？没按时通知的话，受理日怎么算？",
  "路检吹气读数是 0.45 mg/L，换算后对应什么血液酒精含量？下一步要核对什么？",
  "司机说驾照忘带了，未带证和无证驾驶在处理上有什么区别？各自什么情况下可以扣车？",
  "当事人收到听证告知书几天后才来申请听证，该怎样核对申请期限和排期？",
  "因事故取证扣了货车，车上的货物能不能一起扣？什么时候通知领车？",
  "行政机关委托公司运维电子政务系统、需要处理政务数据，要先完成哪些审批和监督要求？",
] as const;

interface QuestionPanelProps {
  onSubmit: (submission: QuerySubmission) => Promise<AnswerResponse>;
  backendReachable: boolean;
}

export function QuestionPanel({ onSubmit, backendReachable }: QuestionPanelProps) {
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<QueryMode>("wiki_ssot");
  const [userRole, setUserRole] = useState<UserRole | "">("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [answer, setAnswer] = useState<AnswerResponse | null>(null);

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    const trimmed = question.trim();
    if (!trimmed) {
      setError("请先输入法律或办事程序问题后再提交。");
      return;
    }

    setError(null);
    setSubmitting(true);
    try {
      const result = await onSubmit({
        question: trimmed,
        mode,
        userRole: userRole || undefined,
      });
      setAnswer(result);
    } catch (err) {
      if (err instanceof ApiClientError) {
        const prefix = err.stage ? `[${err.stage}] ` : "";
        setError(`${prefix}${err.message}`);
      } else {
        setError(err instanceof Error ? err.message : "提交问题失败，请稍后重试。");
      }
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="panel-stack">
      <section className="card">
        <div className="section-heading">
          <h2>向知识 Wiki 提问</h2>
          <p className="muted-note">默认按现行有效版本作答。</p>
        </div>

        <form onSubmit={handleSubmit} className="query-form">
          <label className="field">
            <span className="field-label">问题或虚拟案例情境</span>
            <textarea
              name="question"
              rows={4}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="请输入跨文件的法律或办事程序问题，比较法规版本，或描述一个虚拟案例情境…"
              disabled={submitting}
            />
          </label>

          <div
            className="example-questions"
            role="group"
            aria-labelledby="example-questions-heading"
            data-testid="example-questions"
          >
            <p className="example-questions-heading" id="example-questions-heading">
              试试这些问题
            </p>
            <div className="example-questions-list">
              {EXAMPLE_QUESTIONS.map((example) => (
                <button
                  key={example}
                  type="button"
                  className="example-question-btn"
                  onClick={() => setQuestion(example)}
                  disabled={submitting}
                >
                  {example}
                </button>
              ))}
            </div>
          </div>

          <div className="query-controls">
            <label className="field">
              <span className="field-label">检索模式</span>
              <select
                name="mode"
                value={mode}
                onChange={(e) => setMode(e.target.value as QueryMode)}
                disabled={submitting}
              >
                <option value="wiki_ssot">Wiki 单一事实来源（概念 + 图谱 + 混合检索）</option>
                <option value="vector_rag">向量 RAG 基线（原始文本分块）</option>
                <option value="compare">对比：Wiki 与向量基线</option>
              </select>
            </label>

            <label className="field">
              <span className="field-label">回答岗位侧重点（可选）</span>
              <select
                name="userRole"
                value={userRole}
                onChange={(e) => setUserRole(e.target.value as UserRole | "")}
                disabled={submitting}
              >
                <option value="">不指定</option>
                {USER_ROLE_OPTIONS.map((option) => (
                  <option key={option.value} value={option.value}>
                    {option.label}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <p className="muted-note" data-testid="user-role-hint">
            仅用于可选地调整回答的岗位侧重点：只影响回答的组织方式，不会改变权限、检索范围、证据或法律依据。
          </p>

          <div className="form-actions">
            <button type="submit" className="btn btn-primary" disabled={submitting}>
              {submitting ? "正在查询活动索引…" : "提交问题"}
            </button>
            {!backendReachable && (
              <span className="inline-warning">
                后端状态为离线——提交时仍会尝试调用已配置的 API 端点。
              </span>
            )}
          </div>
        </form>

        {error && (
          <div className="alert alert-error" role="alert">
            <strong>查询失败：</strong>{error}
          </div>
        )}
      </section>

      {answer && (
        <div className={answer.baseline_comparison ? "comparison-grid" : ""}>
          <AnswerView
            answer={answer}
            title={
              answer.baseline_comparison
                ? answer.approach === "vector_rag" || answer.approach === "vector_baseline"
                  ? "向量 RAG 基线回答"
                  : "Wiki 单一事实来源回答"
                : undefined
            }
          />
          {answer.baseline_comparison && (
            <AnswerView
              answer={answer.baseline_comparison}
              title="向量 RAG 基线回答"
            />
          )}
        </div>
      )}
    </div>
  );
}
