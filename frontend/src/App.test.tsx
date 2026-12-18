import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { App } from "./App";
import { WikiApiClient, normalizeAnswerResponse } from "./api";
import { AnswerView } from "./components/AnswerView";
import { StatusBar } from "./components/StatusBar";
import type { AnswerResponse, ImportJobRecord, SystemStatus } from "./types";

function makeMockClient(overrides: Partial<WikiApiClient> = {}): WikiApiClient {
  const defaultStatus: SystemStatus = {
    service_status: "ok",
    reachable: true,
    active_index: {
      index_version: "idx-2026-01",
      wiki_revision: "f3ffb4d999",
      ontology_version: "0.1.0",
      built_at: "2026-04-17T08:00:00Z",
      graph_store: "ladybugdb",
      vector_store: "lancedb",
      document_count: 3,
      wiki_page_count: 5,
    },
    sync: {
      status: "succeeded",
      target_revision: "f3ffb4d999",
      active_revision: "f3ffb4d999",
      started_at: "2026-04-17T07:59:00Z",
      finished_at: "2026-04-17T08:00:00Z",
    },
    sync_history: [
      {
        run_id: "run-1",
        target_revision: "f3ffb4d999",
        status: "succeeded",
        started_at: "2026-04-17T07:59:00Z",
        finished_at: "2026-04-17T08:00:00Z",
      },
    ],
    config_warnings: [],
  };

  const client = {
    getStatus: vi.fn().mockResolvedValue(defaultStatus),
    askQuestion: vi.fn(),
    listImports: vi.fn().mockResolvedValue([]),
    uploadFile: vi.fn(),
    retryImport: vi.fn(),
    retrySync: vi.fn().mockResolvedValue(defaultStatus),
    runSync: vi.fn().mockResolvedValue(defaultStatus),
    ...overrides,
  } as unknown as WikiApiClient;

  return client;
}

describe("Ontology-Backed Knowledge Wiki UI", () => {
  it("renders active index version, wiki revision, and claim-level evidence for questions", async () => {
    const mockAnswer: AnswerResponse = {
      question: "What are the filing requirements for administrative licensing?",
      approach: "wiki_ssot",
      status: "answered_with_caveats",
      summary: "Applications require complete statutory materials; missing items must be notified once.",
      query_date: "2024-01-01",
      historical_query: true,
      legal_version_mode: "historical",
      index_metadata: {
        index_version: "idx-2026-01",
        wiki_revision: "f3ffb4d999",
        ontology_version: "0.1.0",
      },
      model: {
        provider: "openai_compatible",
        model: "test-model",
      },
      notices: [
        {
          kind: "conflict",
          message: "Provincial guidance lists an additional electronic portal step.",
        },
      ],
      claims: [
        {
          claim_id: "clm-1",
          text: "Authority must notify applicant of all missing materials in a single notice within 5 days.",
          supported: true,
          requires_verification: false,
          evidence: [
            {
              evidence_id: "ev-1",
              source_id: "src-nat-001",
              regulation_name: "Administrative Licensing Law",
              provision_number: "Article 32",
              official_url: "https://www.gov.cn/example",
              location_text: "Chapter IV, Article 32",
              excerpt: "Where application materials are incomplete, the organ shall inform the applicant once within five days.",
              wiki_page: "wiki/sources/src-nat-001.md",
              validity: { status: "effective", determination: "in_force" },
            },
          ],
        },
      ],
      citations: [],
      retrieval: {
        channels_attempted: ["concept_page", "graph"],
        channels_used: ["concept_page", "graph"],
        concept_hits: 1,
        graph_hits: 1,
        hybrid_hits: 0,
        vector_hits: 0,
        latency_ms: 420,
      },
    };

    const client = makeMockClient({
      askQuestion: vi.fn().mockResolvedValue(mockAnswer),
    });

    const user = userEvent.setup();
    render(<App apiClient={client} />);

    await waitFor(() => {
      expect(screen.getByText("idx-2026-01")).toBeInTheDocument();
    });
    expect(screen.getByText("f3ffb4d999")).toBeInTheDocument();

    const textarea = screen.getByLabelText(/Question or fictional scenario/i);
    await user.type(textarea, "What are the filing requirements for administrative licensing?");
    await user.click(screen.getByRole("button", { name: /Ask Question/i }));

    await waitFor(() => {
      expect(screen.getByText(/Applications require complete statutory materials/i)).toBeInTheDocument();
    });

    expect(screen.getByText("Administrative Licensing Law")).toBeInTheDocument();
    expect(screen.getByText("Article 32")).toBeInTheDocument();
    expect(screen.getByText(/inform the applicant once within five days/i)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Official source/i })).toHaveAttribute(
      "href",
      "https://www.gov.cn/example",
    );
    expect(screen.getByText(/Provincial guidance lists an additional electronic portal step/i)).toBeInTheDocument();
    expect(screen.getByTestId("answer-index-provenance")).toHaveTextContent("idx-2026-01");
    expect(screen.getByTestId("answer-index-provenance")).toHaveTextContent("f3ffb4d999");
  });

  it("surfaces upload parse/index failures and allows retrying failed import jobs", async () => {
    const failedJob: ImportJobRecord = {
      job_id: "imp-fail-1",
      filename: "scanned-policy.pdf",
      status: "failed",
      parse_status: "failed",
      ocr_status: "error",
      index_status: "skipped",
      error_stage: "ocr",
      error: "OCR failed on page 2: unreadable scan",
      can_retry: true,
    };

    const retriedJob: ImportJobRecord = {
      ...failedJob,
      status: "indexed",
      parse_status: "ok",
      ocr_status: "ok",
      index_status: "succeeded",
      chunk_count: 9,
      wiki_page: "wiki/sources/scanned-policy.md",
      error: null,
      error_stage: null,
      can_retry: false,
    };

    const client = makeMockClient({
      listImports: vi.fn().mockResolvedValue([]),
      uploadFile: vi.fn().mockResolvedValue(failedJob),
      retryImport: vi.fn().mockResolvedValue(retriedJob),
    });

    const user = userEvent.setup();
    render(<App apiClient={client} />);

    await user.click(screen.getByRole("button", { name: /Local File Import/i }));

    const fileInput = screen.getByLabelText(/Source document/i);
    const pdfFile = new File(["%PDF-1.4"], "scanned-policy.pdf", { type: "application/pdf" });
    await user.upload(fileInput, pdfFile);
    await user.click(screen.getByRole("button", { name: /Import File/i }));

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent("OCR failed on page 2: unreadable scan");
    });

    await user.click(screen.getByRole("button", { name: /^Retry$/i }));

    await waitFor(() => {
      expect(screen.getAllByText(/wiki\/sources\/scanned-policy\.md/i).length).toBeGreaterThanOrEqual(1);
    });
  });

  it("displays sync failures while keeping previous index visible and triggers retry", async () => {
    const failedStatus: SystemStatus = {
      service_status: "degraded",
      reachable: true,
      active_index: {
        index_version: "idx-2026-01",
        wiki_revision: "prev111",
        graph_store: "ladybugdb",
        vector_store: "lancedb",
      },
      sync: {
        status: "failed",
        target_revision: "next222",
        active_revision: "prev111",
        error_summary: "Vector projection write timed out",
        previous_index_preserved: true,
        can_retry: true,
      },
      sync_history: [],
      config_warnings: [],
    };

    const recoveredStatus: SystemStatus = {
      ...failedStatus,
      service_status: "ok",
      active_index: { ...failedStatus.active_index, index_version: "idx-2026-02", wiki_revision: "next222" },
      sync: {
        status: "succeeded",
        target_revision: "next222",
        active_revision: "next222",
      },
    };

    const retrySync = vi.fn().mockResolvedValue(recoveredStatus);
    const client = makeMockClient({
      getStatus: vi.fn().mockResolvedValue(failedStatus),
      retrySync,
    });

    const user = userEvent.setup();
    render(<App apiClient={client} />);

    await waitFor(() => {
      expect(screen.getByText(/Sync failed \(previous index active\)/i)).toBeInTheDocument();
    });

    await user.click(screen.getByText(/Sync failed \(previous index active\)/i));
    expect(screen.getByTestId("sync-failure-alert")).toHaveTextContent(
      "Vector projection write timed out",
    );

    await user.click(screen.getByRole("button", { name: /Retry Failed Sync/i }));
    await waitFor(() => {
      expect(retrySync).toHaveBeenCalledTimes(1);
      expect(screen.getAllByText("idx-2026-02").length).toBeGreaterThanOrEqual(1);
    });
  });

  it("renders vector_baseline historical insufficient_evidence repro accurately without Wiki, Current effective, or Evidenced (0)", () => {
    const answer = normalizeAnswerResponse({
      mode: "vector_baseline",
      as_of_date: "2020-06-01",
      status: "insufficient_evidence",
      case_analysis: {
        facts_to_verify: ["Check date"],
        concrete_steps: ["No support"],
      },
      claims: [
        {
          section: "concrete_steps",
          statement: "No support",
          confidence: "insufficient_evidence",
          evidence: [],
        },
      ],
    });

    render(<AnswerView answer={answer} />);

    expect(screen.getByText("Vector RAG Baseline")).toBeInTheDocument();
    expect(screen.queryByText("Wiki-as-SSOT")).not.toBeInTheDocument();
    expect(screen.getByText("Insufficient evidence")).toBeInTheDocument();
    expect(screen.getByText("Historical as of 2020-06-01")).toBeInTheDocument();
    expect(screen.queryByText(/Current effective/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Evidenced \(0\)/i)).not.toBeInTheDocument();

    expect(screen.getByText("Requires verification")).toBeInTheDocument();
    expect(screen.getByText("No evidence")).toBeInTheDocument();
    expect(screen.getAllByText("Unsupported / gap").length).toBeGreaterThanOrEqual(1);
  });

  it("does not show Current effective for error or insufficient_evidence, and surfaces conflict/unknown_validity claims", () => {
    const errorAnswer = normalizeAnswerResponse({
      mode: "wiki",
      status: "error",
      answer: "Generation failed",
      error: "LLM timeout",
      claims: [],
    });
    const { rerender } = render(<AnswerView answer={errorAnswer} />);
    expect(screen.getByText("Error")).toBeInTheDocument();
    expect(screen.getByText("Validity unavailable")).toBeInTheDocument();
    expect(screen.queryByText(/Current effective/i)).not.toBeInTheDocument();

    const insufficientAnswer = normalizeAnswerResponse({
      mode: "wiki",
      status: "insufficient_evidence",
      validity_notice: "insufficient_evidence",
      answer: "No matching provisions found.",
      claims: [],
    });
    rerender(<AnswerView answer={insufficientAnswer} />);
    expect(screen.getByText("Validity unverified")).toBeInTheDocument();
    expect(screen.queryByText(/Current effective/i)).not.toBeInTheDocument();

    const conflictAnswer = normalizeAnswerResponse({
      mode: "wiki",
      status: "conflict",
      validity_notice: "conflict",
      answer: "Two regulations specify different timelines.",
      conflicts: [
        {
          topic: "Filing timeline",
          description: "Different deadlines across rules.",
          positions: [
            {
              statement: "5 days",
              regulation_name: "Rule A",
              provision_number: "Art 1",
              effective_date: "2020-01-01",
            },
            {
              statement: "10 days",
              regulation_name: "Rule B",
              provision_number: "Art 2",
              effective_date: "2021-01-01",
            },
          ],
        },
      ],
      claims: [
        {
          claim_id: "C1",
          statement: "Deadline is disputed.",
          confidence: "conflict",
          validity_status: "effective",
          evidence: [
            {
              source_id: "src-a",
              regulation_name: "Rule A",
              provision_number: "Art 1",
              excerpt: "5 days",
              validity_status: "effective",
            },
          ],
        },
        {
          claim_id: "C2",
          statement: "Validity of provincial notice is unrecorded.",
          confidence: "unknown_validity",
          validity_status: "unknown",
          evidence: [
            {
              source_id: "src-c",
              regulation_name: "Provincial Notice",
              excerpt: "Applies locally.",
              validity_status: "unknown",
            },
          ],
        },
      ],
    });
    rerender(<AnswerView answer={conflictAnswer} />);
    expect(screen.getByText("Source conflict detected")).toBeInTheDocument();
    expect(screen.getByText("Conflicting legal basis")).toBeInTheDocument();
    expect(screen.queryByText(/Current effective/i)).not.toBeInTheDocument();
    expect(screen.getByText("Conflict (1)")).toBeInTheDocument();
    expect(screen.getByText("Validity: effective")).toBeInTheDocument();
    expect(screen.getByText("Unknown validity (1)")).toBeInTheDocument();
    expect(screen.getByTestId("answer-conflicts")).toHaveTextContent("Rule A");
    expect(screen.getByTestId("answer-conflicts")).toHaveTextContent("Rule B");
  });

  it("renders unknown, uninitialized, and first-time failed sync states accurately in StatusBar and SyncPanel", async () => {
    const uninitStatus: SystemStatus = {
      service_status: "ok",
      reachable: true,
      active_index: {},
      sync: { status: "uninitialized" },
      sync_history: [],
      config_warnings: [],
    };
    const { rerender } = render(
      <StatusBar status={uninitStatus} loading={false} onRefresh={vi.fn()} onOpenSyncTab={vi.fn()} />,
    );
    const uninitBadge = screen.getByRole("button", { name: /Index uninitialized/i });
    expect(uninitBadge).toHaveClass("badge-warn");
    expect(screen.queryByText(/Index ready/i)).not.toBeInTheDocument();

    const unknownStatus: SystemStatus = {
      service_status: "ok",
      reachable: true,
      active_index: {},
      sync: { status: "unknown" },
      sync_history: [],
      config_warnings: [],
    };
    rerender(
      <StatusBar status={unknownStatus} loading={false} onRefresh={vi.fn()} onOpenSyncTab={vi.fn()} />,
    );
    const unknownBadge = screen.getByRole("button", { name: /Index status unknown/i });
    expect(unknownBadge).toHaveClass("badge-warn");
    expect(screen.queryByText(/Index ready/i)).not.toBeInTheDocument();

    const firstFailStatus: SystemStatus = {
      service_status: "degraded",
      reachable: true,
      active_index: {},
      sync: {
        status: "failed",
        target_revision: "init-rev-1",
        error_summary: "Initial projection build failed",
        previous_index_preserved: false,
        can_retry: true,
      },
      sync_history: [],
      config_warnings: [],
    };
    const client = makeMockClient({
      getStatus: vi.fn().mockResolvedValue(firstFailStatus),
    });
    const user = userEvent.setup();
    render(<App apiClient={client} />);

    await waitFor(() => {
      expect(screen.getByText(/Sync failed \(no active index\)/i)).toBeInTheDocument();
    });
    expect(screen.queryByText(/previous index active/i)).not.toBeInTheDocument();
    const failBtn = screen.getByRole("button", { name: /Sync failed \(no active index\)/i });
    expect(failBtn).toHaveClass("badge-error");

    await user.click(failBtn);
    expect(screen.getByTestId("sync-failure-alert")).toHaveTextContent(
      "Initial projection build failed",
    );
    expect(screen.getByTestId("sync-failure-alert")).toHaveTextContent(
      "No previous active index is available",
    );
    expect(screen.getByTestId("sync-failure-alert")).not.toHaveTextContent(
      "remains active for queries",
    );
  });

  it("renders side-by-side Wiki-as-SSOT and Vector RAG Baseline panels in compare mode", async () => {
    const compareAnswer = normalizeAnswerResponse({
      question: "Compare deadlines",
      mode: "wiki",
      status: "answered",
      answer: "Wiki found 15 working days.",
      claims: [
        {
          claim_id: "C1",
          statement: "15 working days",
          confidence: "supported",
          validity_status: "effective",
          evidence: [
            {
              source_id: "src-1",
              regulation_name: "Sample Law",
              provision_number: "Art 10",
              excerpt: "15 working days",
              validity_status: "effective",
            },
          ],
        },
      ],
      baseline_comparison: {
        question: "Compare deadlines",
        mode: "vector_baseline",
        status: "insufficient_evidence",
        answer: "Insufficient evidence in raw chunks.",
        claims: [],
      },
    });

    const askQuestion = vi.fn().mockResolvedValue(compareAnswer);
    const client = makeMockClient({ askQuestion });
    const user = userEvent.setup();
    render(<App apiClient={client} />);

    await user.selectOptions(screen.getByLabelText(/Retrieval mode/i), "compare");
    await user.type(screen.getByLabelText(/Question or fictional scenario/i), "Compare deadlines");
    await user.click(screen.getByRole("button", { name: /Ask Question/i }));

    await waitFor(() => {
      expect(screen.getByText("Wiki-as-SSOT Answer")).toBeInTheDocument();
      expect(screen.getByText("Vector RAG Baseline Answer")).toBeInTheDocument();
    });
    expect(screen.getByText("Wiki-as-SSOT")).toBeInTheDocument();
    expect(screen.getByText("Vector RAG Baseline")).toBeInTheDocument();
    expect(screen.getByText("Insufficient evidence")).toBeInTheDocument();
    expect(screen.getByText("Validity unverified")).toBeInTheDocument();
  });

  it("defaults import validity to unknown, resets after upload, and surfaces pending-index warnings", async () => {
    const pendingJob: ImportJobRecord = {
      job_id: "imp-pending-1",
      source_id: "src_pending1",
      filename: "local-rule.txt",
      status: "parsed",
      parse_status: "ok",
      ocr_status: "not_needed",
      index_status: "pending",
      chunk_count: 4,
      wiki_page: "wiki/sources/src_pending1.md",
      warnings: [
        "Auto-commit/auto-sync skipped because pre-existing uncommitted edits touch generated paths.",
      ],
      can_retry: false,
    };

    const uploadFile = vi.fn().mockResolvedValue(pendingJob);
    const client = makeMockClient({
      listImports: vi.fn().mockResolvedValue([]),
      uploadFile,
    });

    const user = userEvent.setup();
    render(<App apiClient={client} />);

    await user.click(screen.getByRole("button", { name: /Local File Import/i }));

    const validitySelect = screen.getByLabelText(/Validity status/i) as HTMLSelectElement;
    expect(validitySelect.value).toBe("unknown");

    await user.selectOptions(validitySelect, "effective");
    expect(validitySelect.value).toBe("effective");

    const fileInput = screen.getByLabelText(/Source document/i);
    const txtFile = new File(["Article 1 text"], "local-rule.txt", { type: "text/plain" });
    await user.upload(fileInput, txtFile);
    await user.click(screen.getByRole("button", { name: /Import File/i }));

    await waitFor(() => {
      expect(screen.getByTestId("import-result")).toBeInTheDocument();
    });

    // After upload succeeds, validity status resets to unknown (never stays "effective")
    expect(validitySelect.value).toBe("unknown");

    // Pending-index import must render warning banner and preserve backend warnings
    const resultBanner = screen.getByTestId("import-result");
    expect(resultBanner).toHaveClass("alert-warn");
    expect(resultBanner).toHaveTextContent("Imported local-rule.txt (index pending):");
    expect(screen.getByTestId("import-warnings")).toHaveTextContent(
      "Auto-commit/auto-sync skipped because pre-existing uncommitted edits touch generated paths.",
    );
  });

  it("renders historical version and repealed/zero-evidence claim badges accurately", () => {
    const answer = normalizeAnswerResponse({
      question: "What was the rule on 2020-06-01?",
      mode: "wiki",
      as_of_date: "2020-06-01",
      validity_notice: "historical_as_of_2020-06-01",
      status: "answered_with_caveats",
      answer: "Historical provision applied on 2020-06-01; one claim lacks evidence.",
      claims: [
        {
          claim_id: "C1",
          statement: "Provision was not in force on 2020-06-01.",
          confidence: "supported",
          validity_status: "repealed",
          evidence: [
            {
              source_id: "src-old",
              regulation_name: "Old Regulation",
              provision_number: "Article 1",
              excerpt: "Original text.",
              validity: {
                status: "repealed",
                determination: "not_in_force",
                effective_from: "2015-01-01",
                effective_to: "2019-01-01",
              },
            },
          ],
        },
        {
          claim_id: "C2",
          statement: "Unbacked extra assertion.",
          supported: true,
          confidence: "supported",
          validity_status: "effective",
          evidence: [],
        },
      ],
    });

    render(<AnswerView answer={answer} />);

    expect(screen.getByText("Historical as of 2020-06-01")).toHaveClass("chip-warn");
    expect(screen.queryByText(/Current effective/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Evidenced \(0\)/i)).not.toBeInTheDocument();

    const claimCards = screen.getAllByTestId("answer-claim");
    expect(claimCards).toHaveLength(2);

    const firstClaim = within(claimCards[0]);
    expect(firstClaim.getByText("Not in force (1)")).toHaveClass("chip-danger");
    expect(firstClaim.getByText("Validity: repealed")).toHaveClass("chip-danger");
    expect(firstClaim.getByText("Determination: not_in_force")).toHaveClass("chip-danger");
    expect(firstClaim.getByText("Status: repealed")).toHaveClass("chip-danger");

    const secondClaim = within(claimCards[1]);
    expect(secondClaim.getByText("Unsupported / gap")).toHaveClass("chip-danger");
    expect(secondClaim.queryByText(/Validity:/i)).not.toBeInTheDocument();
  });

  it("preserves upload warnings across manifest reload, warns on cold-loaded pending/in-progress jobs, and clears stale banner on error", async () => {
    const uploadedPendingJob: ImportJobRecord = {
      job_id: "imp-20261218014316-2e5dcb",
      source_id: "src_50eca83b0352",
      filename: "reg1.txt",
      status: "parsed",
      parse_status: "ok",
      ocr_status: "not_needed",
      index_status: "pending",
      chunk_count: 4,
      wiki_page: "wiki/sources/src_50eca83b0352.md",
      warnings: [
        "Auto-commit/auto-sync skipped because pre-existing uncommitted edits touch generated paths: data/manifests/imports.json",
      ],
      can_retry: false,
    };

    // Matches real GET /api/imports payload where persisted ImportJob omits ephemeral warnings
    const coldManifestJobs: ImportJobRecord[] = [
      {
        job_id: "imp-20261218014316-2e5dcb",
        source_id: "src_50eca83b0352",
        filename: "reg1.txt",
        status: "parsed",
        parse_status: "ok",
        ocr_status: "not_needed",
        index_status: "pending",
        chunk_count: 4,
        wiki_page: "wiki/sources/src_50eca83b0352.md",
        warnings: [],
        can_retry: false,
      },
      {
        job_id: "imp-in-progress-1",
        source_id: "src_busy",
        filename: "compiling-doc.docx",
        status: "compiling",
        parse_status: "ok",
        ocr_status: "not_needed",
        index_status: "pending",
        chunk_count: 10,
        warnings: [],
        can_retry: false,
      },
    ];

    const listImports = vi
      .fn()
      .mockResolvedValueOnce([coldManifestJobs[1]])
      .mockResolvedValueOnce(coldManifestJobs);
    const uploadFile = vi
      .fn()
      .mockResolvedValueOnce(uploadedPendingJob)
      .mockRejectedValueOnce(new Error("HTTP 500 internal error"));

    const client = makeMockClient({ listImports, uploadFile });
    const user = userEvent.setup();
    render(<App apiClient={client} />);

    await user.click(screen.getByRole("button", { name: /Local File Import/i }));
    await waitFor(() => {
      expect(screen.getByText("compiling-doc.docx")).toBeInTheDocument();
    });
    // Cold-loaded in-progress job must surface an explicit warning in the manifest table
    expect(screen.getByText(/Import is still in progress/i)).toBeInTheDocument();

    const fileInput = screen.getByLabelText(/Source document/i);
    const f1 = new File(["Article 1 text"], "reg1.txt", { type: "text/plain" });
    await user.upload(fileInput, f1);
    await user.click(screen.getByRole("button", { name: /Import File/i }));

    await waitFor(() => {
      expect(screen.getByTestId("import-warnings")).toHaveTextContent(
        "pre-existing uncommitted edits touch generated paths",
      );
    });

    // Reloading manifest via GET /api/imports (which omits warnings) must preserve session warning
    await user.click(screen.getByRole("button", { name: /Reload manifest/i }));
    await waitFor(() => {
      expect(listImports).toHaveBeenCalledTimes(2);
    });
    expect(screen.getAllByText(/pre-existing uncommitted edits touch generated paths/i).length).toBeGreaterThanOrEqual(2);

    // A subsequent upload that throws must clear the stale previous import-result banner
    const f2 = new File(["Article 2 text"], "reg2.txt", { type: "text/plain" });
    await user.upload(fileInput, f2);
    await user.click(screen.getByRole("button", { name: /Import File/i }));
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent("HTTP 500 internal error");
    });
    expect(screen.queryByTestId("import-result")).not.toBeInTheDocument();
  });

  it("renders real api_adapter historical unknown_validity, historical error, and non-substantive evidence payloads without mislabeling", () => {
    // 1. Real api_adapter payload: historical query with unknown_validity
    const histUnknown = normalizeAnswerResponse({
      question: "示例地方通知在2020-06-01是否有效？",
      mode: "wiki",
      as_of_date: "2020-06-01",
      answer: "未记录生效日期，无法确认2020-06-01效力。",
      status: "answered_with_caveats",
      validity_notice: "unknown_validity",
      uncertainty_flags: ["historical_query", "unknown_validity"],
      notices: [
        {
          kind: "historical_query",
          message: "Validity was evaluated as of 2020-06-01 (historical date requested).",
          evidence_ids: [],
          claim_ids: [],
        },
        {
          kind: "unknown_validity",
          message: "Validity of 地方补充通知 could not be confirmed for 2020-06-01.",
          evidence_ids: [],
          claim_ids: [],
        },
      ],
      claims: [
        {
          claim_id: "C1",
          statement: "地方通知要求补充电子申报表。",
          confidence: "unknown_validity",
          validity_status: "unknown",
          evidence: [
            {
              source_id: "src-unk",
              regulation_name: "地方补充通知",
              provision_number: "第一条",
              excerpt: "第一条 申请人需补充电子申报表。",
              validity_status: "unknown",
            },
          ],
          section: "general",
          requires_verification: false,
        },
      ],
    });
    const { rerender } = render(<AnswerView answer={histUnknown} />);
    expect(screen.getByText("Historical as of 2020-06-01")).toHaveClass("chip-warn");
    expect(screen.getByText("Validity unknown")).toHaveClass("chip-warn");
    expect(screen.getByText("Unknown validity (1)")).toHaveClass("chip-warn");
    expect(screen.queryByText(/Current effective/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/^Supported$/i)).not.toBeInTheDocument();

    // 2. Real api_adapter payload: non-substantive wiki-context evidence (confidence=insufficient_evidence)
    const nonSubstantive = normalizeAnswerResponse({
      question: "审批时限是多少？",
      mode: "wiki",
      as_of_date: null,
      answer: "Insufficient evidence was retrieved from the active index; no certain legal conclusion can be provided.",
      status: "insufficient_evidence",
      validity_notice: "insufficient_evidence",
      uncertainty_flags: ["unsupported_claim", "insufficient_evidence"],
      notices: [
        {
          kind: "unsupported_claim",
          message: "C1 is backed only by non-substantive context.",
          evidence_ids: [],
          claim_ids: ["C1"],
        },
      ],
      claims: [
        {
          claim_id: "C1",
          statement: "无直接法条位置的百科概述声明。",
          confidence: "insufficient_evidence",
          validity_status: "effective",
          evidence: [
            {
              source_id: null,
              regulation_name: "概念页概述",
              provision_number: null,
              official_url: null,
              wiki_page: "wiki/concepts/licensing.md",
              location: "wiki/concepts/licensing.md",
              excerpt: "概括性说明，无具体条文定位。",
              validity_status: "effective",
            },
          ],
          section: "general",
          requires_verification: false,
        },
      ],
    });
    rerender(<AnswerView answer={nonSubstantive} />);
    expect(screen.getByText("Insufficient evidence")).toHaveClass("chip-warn");
    expect(screen.getByText("Validity unverified")).toHaveClass("chip-warn");
    expect(screen.getByText("Unsupported / gap")).toHaveClass("chip-danger");
    expect(screen.queryByText(/Current effective/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Validity: effective/i)).not.toBeInTheDocument();
    expect(screen.getByText(/do not provide traceable primary-source support/i)).toBeInTheDocument();

    // 3. Real api_adapter payload: historical query whose model call failed
    const histError = normalizeAnswerResponse({
      question: "示例申请期限是多久？",
      mode: "wiki",
      as_of_date: "2020-06-01",
      answer: "The answer could not be generated because the model call or output failed.",
      status: "error",
      validity_notice: "historical_as_of_2020-06-01",
      uncertainty_flags: ["historical_query"],
      notices: [
        {
          kind: "historical_query",
          message: "Validity was evaluated as of 2020-06-01 (historical date requested).",
          evidence_ids: [],
          claim_ids: [],
        },
      ],
      claims: [],
      error: "LLM endpoint timed out",
    });
    rerender(<AnswerView answer={histError} />);
    expect(screen.getByText("Error")).toHaveClass("chip-danger");
    expect(screen.getByText("Historical as of 2020-06-01")).toHaveClass("chip-danger");
    expect(screen.queryByText(/Current effective/i)).not.toBeInTheDocument();

    // 4. Current query citing a repealed regulation must never show Current effective or Supported
    const currentRepealed = normalizeAnswerResponse({
      question: "现行规定期限是多少？",
      mode: "wiki",
      as_of_date: null,
      status: "answered",
      validity_notice: "current_effective",
      answer: "旧条例规定十五日。",
      claims: [
        {
          claim_id: "C1",
          statement: "旧条例第一条规定十五日。",
          confidence: "supported",
          validity_status: "repealed",
          evidence: [
            {
              source_id: "src-old",
              regulation_name: "已废止条例",
              provision_number: "第一条",
              excerpt: "第一条 应当在十五日内提出。",
              validity_status: "repealed",
            },
          ],
        },
      ],
    });
    rerender(<AnswerView answer={currentRepealed} />);
    expect(screen.getByText("Answered with caveats")).toHaveClass("chip-warn");
    expect(screen.getByText("Contains non-effective basis")).toHaveClass("chip-danger");
    expect(screen.getByText("Not in force (1)")).toHaveClass("chip-danger");
    expect(screen.queryByText(/Current effective/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/^Supported$/i)).not.toBeInTheDocument();
  });
});
