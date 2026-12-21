import type { AnswerClaim, AnswerResponse, EvidenceItem } from "../types";
import { statusBadge, versionBadge } from "./AnswerView";

interface CompareOverviewProps {
  wiki: AnswerResponse;
  baseline: AnswerResponse;
}

function supportedClaims(answer: AnswerResponse): AnswerClaim[] {
  return answer.claims.filter((claim) => claim.supported && claim.evidence.length > 0);
}

function isExplicitQuestionPremise(answer: AnswerResponse, claim: AnswerClaim): boolean {
  if (claim.section === "key_facts" && claim.evidence.length === 0) return true;
  if (claim.section !== "facts_to_verify") return false;

  const normalizeText = (text: string) => text.replace(/[\s，。！？、；：,.!?;:”““”‘’]/gu, "");
  const claimText = normalizeText(claim.text);
  const conditions = [...answer.question.matchAll(/(?:如果|假如|假设)(.*?)(?=[？?]|$)/gu)];
  const conditionText = normalizeText(conditions.map(([, condition]) => condition).join(""));
  const sharedPhrases = new Set<string>();
  for (let index = 0; index < conditionText.length - 1; index += 1) {
    const phrase = conditionText.slice(index, index + 2);
    if (claimText.includes(phrase)) sharedPhrases.add(phrase);
  }
  return sharedPhrases.size >= 3;
}

function scenarioPremises(answer: AnswerResponse): AnswerClaim[] {
  return answer.claims.filter((claim) => isExplicitQuestionPremise(answer, claim));
}

function unsupportedClaims(answer: AnswerResponse): AnswerClaim[] {
  const premises = new Set(scenarioPremises(answer));
  return answer.claims.filter(
    (claim) =>
      !premises.has(claim) &&
      !claim.requires_verification &&
      !(claim.supported && claim.evidence.length > 0),
  );
}

function verificationClaims(answer: AnswerResponse): AnswerClaim[] {
  const premises = new Set(scenarioPremises(answer));
  return answer.claims.filter((claim) => claim.requires_verification && !premises.has(claim));
}

function uniqueCitations(answer: AnswerResponse): string[] {
  const evidence: EvidenceItem[] = [
    ...answer.citations,
    ...answer.claims.flatMap((claim) => claim.evidence),
  ];
  const seen = new Set<string>();
  const labels: string[] = [];
  for (const ev of evidence) {
    const regulation = ev.regulation_name?.trim();
    const provision = ev.provision_number?.trim();
    if (!regulation && !provision) continue;
    const cleanRegulation = regulation?.replace(/^《/, "").replace(/》$/, "");
    const label =
      cleanRegulation && provision
        ? `《${cleanRegulation}》${provision}`
        : cleanRegulation
          ? `《${cleanRegulation}》`
          : (provision as string);
    if (seen.has(label)) continue;
    seen.add(label);
    labels.push(label);
  }
  return labels;
}

function classifyWikiPages(pages: string[]): { structured: string[]; sources: string[] } {
  const structured: string[] = [];
  const sources: string[] = [];
  for (const page of pages) {
    if (/^(concepts|procedures|scenarios)\//.test(page)) {
      structured.push(page);
    } else if (page.startsWith("sources/")) {
      sources.push(page);
    }
  }
  return { structured, sources };
}

function channelsLabel(answer: AnswerResponse): string {
  if (answer.retrieval.channels_used.length > 0) {
    return answer.retrieval.channels_used.join(" → ");
  }
  if (answer.retrieval.channels_attempted.length > 0) {
    return answer.retrieval.channels_attempted.join(" → ");
  }
  return "未记录";
}

function claimCountSummary(answer: AnswerResponse): string {
  const supported = supportedClaims(answer).length;
  const premises = scenarioPremises(answer).length;
  const verification = verificationClaims(answer).length;
  const unsupported = unsupportedClaims(answer).length;
  const premiseSummary = premises > 0 ? `，题设前提 ${premises}` : "";
  const verificationSummary = verification > 0 ? `，需核实 ${verification}` : "";
  const unsupportedSummary = unsupported > 0 ? `，未受支持 ${unsupported}` : "";
  return `受支持 ${supported} / 共 ${answer.claims.length} 条${premiseSummary}${verificationSummary}${unsupportedSummary}`;
}

function buildDifferences(wiki: AnswerResponse, baseline: AnswerResponse): string[] {
  const diffs: string[] = [];

  const wikiStatus = statusBadge(wiki.status).label;
  const baselineStatus = statusBadge(baseline.status).label;
  if (wiki.status !== baseline.status) {
    diffs.push(`结果状态不同：Wiki 为「${wikiStatus}」，向量基线为「${baselineStatus}」。`);
  }

  const wikiUnsupported = unsupportedClaims(wiki).length;
  const baselineUnsupported = unsupportedClaims(baseline).length;
  const wikiVerification = verificationClaims(wiki).length;
  const baselineVerification = verificationClaims(baseline).length;
  const wikiPremises = scenarioPremises(wiki).length;
  const baselinePremises = scenarioPremises(baseline).length;
  if (
    wiki.claims.length !== baseline.claims.length ||
    wikiUnsupported !== baselineUnsupported ||
    wikiVerification !== baselineVerification ||
    wikiPremises !== baselinePremises
  ) {
    diffs.push(
      `结构化结论：Wiki ${claimCountSummary(wiki)}；向量基线 ${claimCountSummary(baseline)}。`,
    );
  }

  const wikiCitations = uniqueCitations(wiki);
  const baselineCitations = uniqueCitations(baseline);
  if (wikiCitations.join("|") !== baselineCitations.join("|")) {
    diffs.push(
      `引用法规不同：Wiki ${wikiCitations.length > 0 ? wikiCitations.join("、") : "未记录"}；向量基线 ${baselineCitations.length > 0 ? baselineCitations.join("、") : "未记录"}。`,
    );
  }

  const wikiPages = classifyWikiPages(wiki.retrieval.wiki_pages_used ?? []);
  const baselinePages = classifyWikiPages(baseline.retrieval.wiki_pages_used ?? []);
  const wikiPageTotal = wikiPages.structured.length + wikiPages.sources.length;
  const baselinePageTotal = baselinePages.structured.length + baselinePages.sources.length;
  if (
    wikiPages.structured.length !== baselinePages.structured.length ||
    wikiPageTotal !== baselinePageTotal
  ) {
    diffs.push(
      `命中页面不同：Wiki 命中 ${wikiPageTotal} 个页面（其中结构化 Wiki 页 ${wikiPages.structured.length} 个${wikiPages.structured.length > 0 ? `：${wikiPages.structured.join("、")}` : ""}）；向量基线命中 ${baselinePageTotal} 个页面（其中结构化 Wiki 页 ${baselinePages.structured.length} 个）。`,
    );
  }

  if (wiki.notices.length !== baseline.notices.length) {
    diffs.push(
      `不确定性提示：Wiki ${wiki.notices.length} 条；向量基线 ${baseline.notices.length} 条。`,
    );
  }

  return diffs;
}

function KeyPoints({ answer }: { answer: AnswerResponse }) {
  if (answer.claims.length === 0) {
    return <p className="muted-note">未返回结构化结论。</p>;
  }
  const visible = answer.claims.slice(0, 4);
  return (
    <>
      <ul className="compare-points">
        {visible.map((claim, idx) => {
          const supported = claim.supported && claim.evidence.length > 0;
          const scenarioPremise = isExplicitQuestionPremise(answer, claim);
          return (
            <li
              key={claim.claim_id || idx}
              data-testid="compare-key-point"
              className={!supported && !scenarioPremise ? "compare-point-unsupported" : ""}
            >
              {scenarioPremise ? (
                <span className="chip chip-neutral">题设前提</span>
              ) : claim.requires_verification ? (
                <span className="chip chip-warn">需核实</span>
              ) : !supported ? (
                <span className="chip chip-warn">未受支持</span>
              ) : null}{" "}
              {claim.text}
            </li>
          );
        })}
      </ul>
      {answer.claims.length > visible.length && (
        <p className="muted-note">另有 {answer.claims.length - visible.length} 条结论，见下方完整回答。</p>
      )}
    </>
  );
}

function Citations({ answer }: { answer: AnswerResponse }) {
  const citations = uniqueCitations(answer);
  if (citations.length === 0) {
    return <p className="muted-note">未记录法规条文引用。</p>;
  }
  return (
    <ul className="compare-citations">
      {citations.map((label) => (
        <li key={label}>{label}</li>
      ))}
    </ul>
  );
}

function RetrievalPath({ answer }: { answer: AnswerResponse }) {
  const pages = answer.retrieval.wiki_pages_used ?? [];
  return (
    <div className="compare-retrieval">
      <p>
        <strong>通道：</strong>
        {channelsLabel(answer)}
      </p>
      <p>
        <strong>命中：</strong>概念 {answer.retrieval.concept_hits} · 图谱{" "}
        {answer.retrieval.graph_hits} · 混合 {answer.retrieval.hybrid_hits} · 向量{" "}
        {answer.retrieval.vector_hits}
      </p>
      <p>
        <strong>命中页面：</strong>
        {pages.length > 0 ? pages.join("、") : "未记录"}
      </p>
      <p>
        <strong>结论：</strong>
        {claimCountSummary(answer)}
      </p>
      <p>
        <strong>提示：</strong>
        {answer.notices.length > 0
          ? answer.notices.map((notice) => notice.kind).join("、")
          : "无"}
      </p>
    </div>
  );
}

function CompareCell({
  answer,
  testId,
}: {
  answer: AnswerResponse;
  testId: string;
}) {
  const badge = statusBadge(answer.status);
  const version = versionBadge(answer);
  return (
    <div className="compare-cell" data-testid={testId}>
      <div className="compare-cell-badges">
        <span className={badge.className}>{badge.label}</span>
        <span className={version.className}>{version.label}</span>
      </div>
      <p className="compare-summary">{answer.summary || "未返回摘要内容。"}</p>
    </div>
  );
}

export function CompareOverview({ wiki, baseline }: CompareOverviewProps) {
  const differences = buildDifferences(wiki, baseline);
  return (
    <section
      className="card compare-overview"
      data-testid="compare-overview"
      aria-label="Wiki 与向量基线对比总览"
    >
      <div className="section-heading">
        <h2>对比总览</h2>
        <p className="muted-note">
          同一问题、同一索引与模型下，两侧的结果状态、核心结论、依据来源与检索路径并排对照；差异要点均由返回数据直接生成。
        </p>
      </div>

      <div className="compare-table">
        <div className="compare-row compare-row-head">
          <div className="compare-label">对比维度</div>
          <div className="compare-head-cell" data-testid="compare-col-wiki">
            <span className="chip chip-primary">Wiki 单一事实来源</span>
          </div>
          <div className="compare-head-cell" data-testid="compare-col-baseline">
            <span className="chip chip-primary">向量 RAG 基线</span>
          </div>
        </div>

        <div className="compare-row">
          <div className="compare-label">结果状态与核心结论</div>
          <CompareCell answer={wiki} testId="compare-conclusion-wiki" />
          <CompareCell answer={baseline} testId="compare-conclusion-baseline" />
        </div>

        <div className="compare-row">
          <div className="compare-label">关键要点</div>
          <div className="compare-cell" data-testid="compare-points-wiki">
            <KeyPoints answer={wiki} />
          </div>
          <div className="compare-cell" data-testid="compare-points-baseline">
            <KeyPoints answer={baseline} />
          </div>
        </div>

        <div className="compare-row">
          <div className="compare-label">依据与来源</div>
          <div className="compare-cell" data-testid="compare-citations-wiki">
            <Citations answer={wiki} />
          </div>
          <div className="compare-cell" data-testid="compare-citations-baseline">
            <Citations answer={baseline} />
          </div>
        </div>

        <div className="compare-row">
          <div className="compare-label">检索路径</div>
          <div className="compare-cell" data-testid="compare-retrieval-wiki">
            <RetrievalPath answer={wiki} />
          </div>
          <div className="compare-cell" data-testid="compare-retrieval-baseline">
            <RetrievalPath answer={baseline} />
          </div>
        </div>
      </div>

      <div className="compare-differences" data-testid="compare-differences">
        <h3>差异要点</h3>
        {differences.length > 0 ? (
          <ul>
            {differences.map((diff) => (
              <li key={diff} data-testid="compare-diff-item">
                {diff}
              </li>
            ))}
          </ul>
        ) : (
          <p className="muted-note">两侧在状态、结论、依据与检索路径上未检测到结构化差异。</p>
        )}
      </div>
    </section>
  );
}
