import { FormEvent, useState } from "react";
import type { AnswerResponse, QueryMode, QuerySubmission } from "../types";
import { ApiClientError } from "../api";
import { AnswerView } from "./AnswerView";

interface QuestionPanelProps {
  onSubmit: (submission: QuerySubmission) => Promise<AnswerResponse>;
  backendReachable: boolean;
}

export function QuestionPanel({ onSubmit, backendReachable }: QuestionPanelProps) {
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<QueryMode>("wiki_ssot");
  const [queryDate, setQueryDate] = useState("");
  const [isFictionalCase, setIsFictionalCase] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [answer, setAnswer] = useState<AnswerResponse | null>(null);

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    const trimmed = question.trim();
    if (!trimmed) {
      setError("Enter a legal or procedural question before submitting.");
      return;
    }

    setError(null);
    setSubmitting(true);
    try {
      const result = await onSubmit({
        question: trimmed,
        mode,
        queryDate: queryDate || undefined,
        isFictionalCase,
      });
      setAnswer(result);
    } catch (err) {
      if (err instanceof ApiClientError) {
        const prefix = err.stage ? `[${err.stage}] ` : "";
        setError(`${prefix}${err.message}`);
      } else {
        setError(err instanceof Error ? err.message : "Failed to submit question.");
      }
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="panel-stack">
      <section className="card">
        <div className="section-heading">
          <h2>Ask the Knowledge Wiki</h2>
          <p className="muted-note">
            Defaults to currently effective legal versions. Specify a historical date to query past
            effective provisions. Wiki content edits stay in Git Markdown pull requests.
          </p>
        </div>

        <form onSubmit={handleSubmit} className="query-form">
          <label className="field">
            <span className="field-label">Question or fictional scenario</span>
            <textarea
              name="question"
              rows={4}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask a cross-document legal or procedural question, compare regulation versions, or describe a fictional case scenario…"
              disabled={submitting}
            />
          </label>

          <div className="query-controls">
            <label className="field">
              <span className="field-label">Retrieval mode</span>
              <select
                name="mode"
                value={mode}
                onChange={(e) => setMode(e.target.value as QueryMode)}
                disabled={submitting}
              >
                <option value="wiki_ssot">Wiki-as-SSOT (concept + graph + hybrid)</option>
                <option value="vector_rag">Vector RAG Baseline (raw source chunks)</option>
                <option value="compare">Compare Wiki vs. Vector Baseline</option>
              </select>
            </label>

            <label className="field">
              <span className="field-label">Historical date (optional)</span>
              <input
                type="date"
                name="queryDate"
                value={queryDate}
                onChange={(e) => setQueryDate(e.target.value)}
                disabled={submitting}
              />
            </label>

            <label className="checkbox-field">
              <input
                type="checkbox"
                checked={isFictionalCase}
                onChange={(e) => setIsFictionalCase(e.target.checked)}
                disabled={submitting}
              />
              <span>Fictional case analysis format</span>
            </label>
          </div>

          <div className="form-actions">
            <button type="submit" className="btn btn-primary" disabled={submitting}>
              {submitting ? "Querying active index…" : "Ask Question"}
            </button>
            {queryDate && (
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => setQueryDate("")}
                disabled={submitting}
              >
                Reset to current effective date
              </button>
            )}
            {!backendReachable && (
              <span className="inline-warning">
                Backend status is offline — submission will still attempt the configured API endpoint.
              </span>
            )}
          </div>
        </form>

        {error && (
          <div className="alert alert-error" role="alert">
            <strong>Query failed:</strong> {error}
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
                  ? "Vector RAG Baseline Answer"
                  : "Wiki-as-SSOT Answer"
                : undefined
            }
          />
          {answer.baseline_comparison && (
            <AnswerView
              answer={answer.baseline_comparison}
              title="Vector RAG Baseline Answer"
            />
          )}
        </div>
      )}
    </div>
  );
}
