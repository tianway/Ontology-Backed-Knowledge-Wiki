import { FormEvent, useState } from "react";
import type { AnswerResponse, QueryMode, QuerySubmission, UserRole } from "../types";
import { USER_ROLE_OPTIONS } from "../types";
import { ApiClientError } from "../api";
import { AnswerView } from "./AnswerView";
import { CompareOverview } from "./CompareOverview";

export interface ExampleQuestion {
  tag: string;
  question: string;
  focus: string;
}

export const EXAMPLE_QUESTIONS: readonly ExampleQuestion[] = [
  {
    tag: "版本对比",
    question:
      "整理培训材料时翻出一张旧告知书，上面印着“3日内提出听证”；新样张改成了“5日”。现在该按哪版讲，新旧规定有什么不同？这个“5日”要不要注明怎么算？",
    focus:
      "本次复测中，Wiki 串起现行五日、旧版三日及版本变化；向量基线虽提到五日，结果仍为证据不足。",
  },
  {
    tag: "跨文件综合",
    question:
      "有人申请公开一整本行政执法案卷，机关准备统一答复“内部资料”。如果案卷里既有执法过程中形成的材料，也有可能可以公开的部分，能否整本都拒绝？如果内容可以区分处理，答复时应如何处理，诉讼中又要提交什么证据？",
    focus:
      "本次复测中，Wiki 覆盖可区分处理和诉讼举证；向量基线返回证据不足，未找到可区分处理规则。",
  },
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
                <div key={example.question} className="example-question-card">
                  <button
                    type="button"
                    className="example-question-btn"
                    data-testid="example-question-btn"
                    onClick={() => setQuestion(example.question)}
                    disabled={submitting}
                  >
                    <span className="example-question-tag">{example.tag}</span>
                    <span className="example-question-text">{example.question}</span>
                  </button>
                  <button
                    type="button"
                    className="example-question-compare-btn"
                    data-testid="example-compare-btn"
                    onClick={() => {
                      setQuestion(example.question);
                      setMode("compare");
                    }}
                    disabled={submitting}
                    title="填入题目并把检索模式切到「对比：Wiki 与向量基线」"
                  >
                    对比提问
                  </button>
                  <span className="example-question-focus">
                    本次实测差异：{example.focus}
                  </span>
                </div>
              ))}
            </div>
            <p className="example-questions-hint" data-testid="example-questions-hint">
              点击“对比提问”会用同一道题并排运行 Wiki 与向量基线。卡片显示最近一次本地复测差异，结果会随活动索引与模型变化，请以当前对比总览和两侧证据为准。
            </p>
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
        <>
          {answer.baseline_comparison && (
            <CompareOverview wiki={answer} baseline={answer.baseline_comparison} />
          )}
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
        </>
      )}
    </div>
  );
}
