import { useMemo, useState } from "react";
import evaluationData from "../data/evaluation-40.json";

type Question = (typeof evaluationData.questions)[number];
type Outcome = Question["wiki"];
type MetricKey = keyof Outcome["scores"];

const METRICS: Array<{ key: MetricKey; label: string; note?: string }> = [
  { key: "factual_correctness", label: "事实正确性" },
  { key: "cross_document_coverage", label: "跨文件覆盖" },
  { key: "evidence_support", label: "证据支撑" },
  { key: "citation_location", label: "引用位置" },
  { key: "uncertainty_handling", label: "不确定性处理" },
  { key: "procedure_coverage", label: "程序要求覆盖", note: "仅统计 8 道案例题" },
  { key: "scenario_fit", label: "案例情境适配", note: "仅统计 8 道案例题" },
];

const STATUS_ORDER = ["有依据作答", "附条件作答", "证据不足", "证据存在冲突"] as const;
const STATUS_CLASS: Record<string, string> = {
  有依据作答: "evaluation-status-good",
  附条件作答: "evaluation-status-caveat",
  证据不足: "evaluation-status-limited",
  证据存在冲突: "evaluation-status-conflict",
  运行异常: "evaluation-status-limited",
};

function percentage(value: number | null | undefined) {
  return value == null ? "—" : `${Math.round(value * 100)}%`;
}

function countsFor(outcomes: Outcome[]) {
  return STATUS_ORDER.map((status) => ({
    status,
    count: outcomes.filter((outcome) => outcome.status === status).length,
  }));
}

function ResultCell({ outcome, title }: { outcome: Outcome; title: string }) {
  return (
    <section className="evaluation-result-cell" aria-label={title}>
      <div className="evaluation-result-heading">
        <strong>{title}</strong>
        <span className={`evaluation-status ${STATUS_CLASS[outcome.status] ?? ""}`}>
          {outcome.status}
        </span>
      </div>
      <p className="evaluation-error-label">{outcome.error}</p>
      {outcome.reason && <p className="evaluation-result-reason">{outcome.reason}</p>}
      <p className="evaluation-answer-summary">{outcome.summary || "本题未生成可展示的回答摘要。"}</p>
      <dl className="evaluation-score-list">
        {METRICS.map((metric) => {
          const score = outcome.scores[metric.key];
          if (score == null) return null;
          return (
            <div key={metric.key}>
              <dt>{metric.label}</dt>
              <dd>{percentage(score)}</dd>
            </div>
          );
        })}
      </dl>
    </section>
  );
}

export function EvaluationReportPanel() {
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState("全部类别");
  const [status, setStatus] = useState("全部结果");
  const wikiResults = evaluationData.questions.map((question) => question.wiki);
  const vectorResults = evaluationData.questions.map((question) => question.vector);
  const wikiCounts = countsFor(wikiResults);
  const vectorCounts = countsFor(vectorResults);
  const categories = [...new Set(evaluationData.questions.map((question) => question.category))];

  const filteredQuestions = useMemo(() => {
    const normalizedQuery = query.trim().toLocaleLowerCase();
    return evaluationData.questions.filter((question) => {
      const matchesText =
        !normalizedQuery ||
        `${question.id} ${question.question}`.toLocaleLowerCase().includes(normalizedQuery);
      const matchesCategory = category === "全部类别" || question.category === category;
      const matchesStatus =
        status === "全部结果" ||
        question.wiki.status === status ||
        question.vector.status === status;
      return matchesText && matchesCategory && matchesStatus;
    });
  }, [category, query, status]);

  return (
    <div className="panel-stack evaluation-report">
      <section className="evaluation-hero">
        <div>
          <p className="evaluation-kicker">正式评测 · 2026 年 12 月 19 日</p>
          <h1>40 题完整评测报告</h1>
          <p className="evaluation-intro">
            同一题库、同一索引与同一评分规则下，对比知识 Wiki 与向量检索基线。
          </p>
        </div>
        <div className="evaluation-total">
          <strong>{evaluationData.questionCount}</strong>
          <span>正式题目</span>
          <small>双方案共 80 条结果</small>
        </div>
      </section>

      <section className="card evaluation-overview" aria-labelledby="evaluation-overview-title">
        <div className="evaluation-section-heading">
          <div>
            <h2 id="evaluation-overview-title">作答情况</h2>
            <p className="muted-note">每个方案均完成 40 道题，统计结果如下。</p>
          </div>
        </div>
        <div className="evaluation-outcome-columns">
          {[
            { title: "知识 Wiki", counts: wikiCounts },
            { title: "向量检索基线", counts: vectorCounts },
          ].map((approach) => (
            <div className="evaluation-outcome-group" key={approach.title}>
              <h3>{approach.title}</h3>
              <div className="evaluation-outcome-list">
                {approach.counts.map(({ status: outcomeStatus, count }) => (
                  <div className="evaluation-outcome-row" key={outcomeStatus}>
                    <span className={`evaluation-status ${STATUS_CLASS[outcomeStatus]}`}>
                      {outcomeStatus}
                    </span>
                    <strong>{count}</strong>
                    <span className="evaluation-outcome-unit">题</span>
                    <div className="evaluation-outcome-track" aria-hidden="true">
                      <span style={{ width: `${(count / evaluationData.questionCount) * 100}%` }} />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
      </section>

      <section className="card" aria-labelledby="evaluation-metrics-title">
        <div className="evaluation-section-heading">
          <div>
            <h2 id="evaluation-metrics-title">评分维度对比</h2>
            <p className="muted-note">分数范围为 0% 至 100%，数值越高代表该项得分越高。</p>
          </div>
          <div className="evaluation-legend"><span className="wiki-dot" />知识 Wiki <span className="vector-dot" />向量检索基线</div>
        </div>
        <div className="evaluation-metric-list">
          {METRICS.map((metric) => {
            const wikiScore = evaluationData.summaries.wiki.average_scores[metric.key];
            const vectorScore = evaluationData.summaries.vector.average_scores[metric.key];
            return (
              <div className="evaluation-metric-row" key={metric.key}>
                <div className="evaluation-metric-label">
                  <strong>{metric.label}</strong>
                  {metric.note && <span>{metric.note}</span>}
                </div>
                <div className="evaluation-metric-bars">
                  <div className="evaluation-metric-value wiki-value">
                    <span style={{ width: `${(wikiScore ?? 0) * 100}%` }} />
                    <strong>{percentage(wikiScore)}</strong>
                  </div>
                  <div className="evaluation-metric-value vector-value">
                    <span style={{ width: `${(vectorScore ?? 0) * 100}%` }} />
                    <strong>{percentage(vectorScore)}</strong>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      <section className="card evaluation-question-section" aria-labelledby="evaluation-questions-title">
        <div className="evaluation-section-heading evaluation-questions-heading">
          <div>
            <h2 id="evaluation-questions-title">逐题结果</h2>
            <p className="muted-note">展开题目可查看两种方案的回答摘要、错误归类与各项得分。</p>
          </div>
          <span className="evaluation-filter-count">显示 {filteredQuestions.length} / 40 题</span>
        </div>
        <div className="evaluation-filters">
          <label className="field evaluation-search">
            <span className="field-label">搜索题目</span>
            <input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="输入题号或关键词" />
          </label>
          <label className="field">
            <span className="field-label">题目类别</span>
            <select value={category} onChange={(event) => setCategory(event.target.value)}>
              <option>全部类别</option>
              {categories.map((item) => <option key={item}>{item}</option>)}
            </select>
          </label>
          <label className="field">
            <span className="field-label">作答结果</span>
            <select value={status} onChange={(event) => setStatus(event.target.value)}>
              <option>全部结果</option>
              {STATUS_ORDER.map((item) => <option key={item}>{item}</option>)}
            </select>
          </label>
        </div>
        <div className="evaluation-question-list">
          {filteredQuestions.map((question) => (
            <details className="evaluation-question" key={question.id}>
              <summary>
                <span className="evaluation-question-id">{question.id}</span>
                <span className="evaluation-question-category">{question.category}</span>
                <span className="evaluation-question-text">{question.question}</span>
                <span className="evaluation-question-statuses">
                  <span className={`evaluation-status ${STATUS_CLASS[question.wiki.status]}`}>{question.wiki.status}</span>
                  <span className={`evaluation-status ${STATUS_CLASS[question.vector.status]}`}>{question.vector.status}</span>
                </span>
              </summary>
              <div className="evaluation-result-grid">
                <ResultCell outcome={question.wiki} title="知识 Wiki" />
                <ResultCell outcome={question.vector} title="向量检索基线" />
              </div>
            </details>
          ))}
          {filteredQuestions.length === 0 && <p className="evaluation-empty">没有符合条件的题目。</p>}
        </div>
      </section>
      <p className="evaluation-footnote">
        评分由确定性词面匹配规则计算，用于工程对比参考，不等同于语义蕴含判断或法律专业质量审核。
        正式运行编号：{evaluationData.runId}
      </p>
    </div>
  );
}
