import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";
import type { KnowledgeApi } from "./api";
import type {
  CandidateRecord,
  ExtractCandidatesOptions,
  ExtractCandidatesResult,
  JobRecord,
  KbDetail,
  OntologyApproveResult,
  OntologyCandidate,
  OntologySaveResult,
  OntologySchema,
  OntologyValidationResult,
  OntologyVersionRecord,
  PagesResponse,
  PublishResult,
  QueryResponse,
  Release,
  RollbackResult,
  StatusResponse,
  WikiPage,
} from "./types";

function clone<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

function emptyDetail(id: string, name: string): KbDetail {
  return {
    id,
    name,
    revision: 0,
    active: null,
    state: "uninitialized",
    role: "owner",
    draft: {
      ontology: null,
      ontology_version: null,
      documents: [],
      pages: [],
      graph: { entities: [], relations: [], claims: [] },
    },
    jobs: [],
    versions: [],
  };
}

class FakeApi implements KnowledgeApi {
  token = "test-token";
  status: StatusResponse = { state: "uninitialized", libraries: [] };
  querySuggestions: string[] = [];
  detail: KbDetail | null = null;
  ontologyVersions: OntologyVersionRecord[] = [];
  ontologyCandidates: OntologyCandidate[] = [];
  candidates: CandidateRecord[] = [];

  createCalls: string[] = [];
  deleteKbCalls: Array<{ kb: string; revision?: number }> = [];
  deleteDocumentCalls: Array<{ kb: string; sourceId: string; revision?: number }> = [];
  loginCalls: Array<{ account: string; password: string }> = [];
  confirmCalls: string[] = [];
  rejectCalls: Array<{ candidateId: string; revision: number; reason?: string }> = [];
  publishCalls: Array<{ revision: number; key: string }> = [];
  rollbackCalls: string[] = [];
  queryCalls: string[] = [];
  extractCalls: ExtractCandidatesOptions[] = [];
  getJobCalls: string[] = [];
  extractProduces: CandidateRecord[] = [];
  queryResult: QueryResponse | null = null;
  failNextPublish: string | null = null;
  pendingJobs: Record<string, { version: string; step: number; fail: string | null }> = {};

  getToken(): string {
    return this.token;
  }

  setToken(token: string): void {
    this.token = token;
  }

  async login(account: string, password: string): Promise<string> {
    this.loginCalls.push({ account, password });
    if (account !== "owner" || password !== "correct horse") {
      throw new Error("账户或密码错误");
    }
    return "test-token";
  }

  async getStatus(): Promise<StatusResponse> {
    if (!this.detail) return clone(this.status);
    return {
      state: this.detail.state,
      libraries: [
        {
          id: this.detail.id,
          name: this.detail.name,
          state: this.detail.state,
          active: this.detail.active,
          role: this.detail.role,
        },
      ],
    };
  }

  async getQuerySuggestions(): Promise<string[]> {
    return this.querySuggestions;
  }

  async createKb(name: string): Promise<{ id: string }> {
    this.createCalls.push(name);
    this.detail = emptyDetail("kb-1", name);
    return { id: "kb-1" };
  }

  async getKb(kb: string): Promise<KbDetail> {
    if (!this.detail || this.detail.id !== kb) throw new Error("知识库不存在");
    return clone(this.detail);
  }

  async deleteKb(kb: string, revision?: number): Promise<{ id: string }> {
    this.deleteKbCalls.push({ kb, revision });
    if (this.detail?.id === kb) this.detail = null;
    return { id: kb };
  }

  async deleteDocument(kb: string, sourceId: string, revision?: number): Promise<{ revision: number; source_id: string }> {
    this.deleteDocumentCalls.push({ kb, sourceId, revision });
    if (!this.detail || this.detail.id !== kb) throw new Error("知识库不存在");
    this.detail.draft.documents = this.detail.draft.documents.filter((document) => document.id !== sourceId);
    this.detail.revision += 1;
    return { revision: this.detail.revision, source_id: sourceId };
  }

  async validateOntology(_kb: string, schema: OntologySchema): Promise<OntologyValidationResult> {
    const issues: string[] = [];
    if (!schema.name || !schema.name.trim()) issues.push("需要本体名称");
    if (!Array.isArray(schema.types) || schema.types.length === 0) {
      issues.push("至少定义一种实体类型");
    }
    return { valid: issues.length === 0, issues };
  }

  async saveOntology(
    _kb: string,
    revision: number,
    ontology: OntologySchema,
  ): Promise<OntologySaveResult> {
    if (!this.detail) throw new Error("缺少知识库");
    this.detail.revision = revision + 1;
    this.detail.draft.ontology = clone(ontology);
    return {
      revision: this.detail.revision,
      ontology: clone(ontology),
      affected: { entities: ["entity-1"], relations: [], pages: ["page-1"] },
    };
  }

  async approveOntology(_kb: string, revision: number): Promise<OntologyApproveResult> {
    if (!this.detail) throw new Error("缺少知识库");
    this.detail.revision = revision + 1;
    this.detail.draft.ontology_version = "onto-1";
    this.ontologyVersions = [
      {
        version: "onto-1",
        revision: this.detail.revision,
        actor: "owner",
        created: "2026-12-22T09:00:00Z",
        schema: clone(this.detail.draft.ontology ?? undefined),
      },
    ];
    return { revision: this.detail.revision, ontology_version: "onto-1" };
  }

  async listOntologyVersions(): Promise<OntologyVersionRecord[]> {
    return clone(this.ontologyVersions);
  }

  async listOntologyCandidates(): Promise<OntologyCandidate[]> {
    return clone(this.ontologyCandidates);
  }

  async generateOntologyCandidate(_kb: string): Promise<OntologyCandidate> {
    const candidate: OntologyCandidate = {
      id: "ontology-candidate-1",
      schema: { name: "Generated", types: [{ id: "record", name: "Record", properties: [] }], relations: [] },
      sourceIds: [],
      status: "pending",
    };
    this.ontologyCandidates.unshift(candidate);
    return clone(candidate);
  }

  async applyOntologyCandidate(_kb: string, candidateId: string, revision: number): Promise<OntologySaveResult> {
    const candidate = this.ontologyCandidates.find((record) => record.id === candidateId);
    if (!this.detail || !candidate) throw new Error("本体候选不存在");
    this.detail.revision = revision + 1;
    this.detail.draft.ontology = clone(candidate.schema);
    candidate.status = "accepted";
    return {
      revision: this.detail.revision,
      ontology: clone(candidate.schema),
      affected: { entities: [], relations: [], pages: [] },
    };
  }

  async rejectOntologyCandidate(_kb: string, candidateId: string): Promise<void> {
    const candidate = this.ontologyCandidates.find((record) => record.id === candidateId);
    if (candidate) candidate.status = "rejected";
  }

  async uploadDocument(_kb: string, file: File, title?: string): Promise<unknown> {
    if (!this.detail) throw new Error("缺少知识库");
    this.detail.draft.documents.push({
      id: "doc-1",
      title: title?.trim() || file.name,
      filename: file.name,
      status: "parsed",
      version: "v1",
    });
    return { id: "doc-1" };
  }

  async listCandidates(): Promise<CandidateRecord[]> {
    return clone(this.candidates);
  }

  async extractCandidates(
    _kb: string,
    options: ExtractCandidatesOptions = {},
  ): Promise<ExtractCandidatesResult> {
    if (!this.detail) throw new Error("缺少知识库");
    this.extractCalls.push(clone(options));
    const added = clone(this.extractProduces);
    this.candidates.push(...added);
    if (added.length > 0) {
      const base = typeof options.revision === "number" ? options.revision : this.detail.revision;
      this.detail.revision = base + 1;
    }
    return {
      revision: this.detail.revision,
      candidates: added,
      count: added.length,
    };
  }

  async confirmCandidate(_kb: string, candidateId: string, revision?: number): Promise<unknown> {
    if (!this.detail) throw new Error("缺少知识库");
    this.confirmCalls.push(candidateId);
    const candidate = this.candidates.find((record) => record.id === candidateId);
    if (candidate) candidate.status = "confirmed";
    this.detail.draft.graph.entities.push({ id: "entity-1", type: candidate?.type ?? "record" });
    if (typeof revision === "number") this.detail.revision = revision + 1;
    return {};
  }

  async rejectCandidate(_kb: string, candidateId: string, revision: number, reason?: string): Promise<unknown> {
    if (!this.detail) throw new Error("缺少知识库");
    this.rejectCalls.push({ candidateId, revision, ...(reason ? { reason } : {}) });
    const candidate = this.candidates.find((record) => record.id === candidateId);
    if (candidate) candidate.status = "rejected";
    this.detail.revision = revision + 1;
    return { revision: this.detail.revision };
  }

  async getPages(): Promise<PagesResponse> {
    if (!this.detail) throw new Error("缺少知识库");
    return { pages: clone(this.detail.draft.pages), revision: this.detail.revision };
  }

  async savePages(_kb: string, revision: number, pages: WikiPage[]): Promise<PagesResponse> {
    if (!this.detail) throw new Error("缺少知识库");
    this.detail.revision = revision + 1;
    this.detail.draft.pages = clone(pages);
    return { pages: clone(pages), revision: this.detail.revision };
  }

  async publish(_kb: string, revision: number, key: string): Promise<PublishResult> {
    if (!this.detail) throw new Error("缺少知识库");
    this.publishCalls.push({ revision, key });
    const index = this.publishCalls.length;
    const jobId = `job-${index}`;
    const version = `rel-${index}`;
    const fail = this.failNextPublish;
    this.failNextPublish = null;
    this.pendingJobs[jobId] = { version, step: 0, fail };
    const job: JobRecord = {
      id: jobId,
      state: "queued",
      attempts: 0,
      created: "2026-12-22T10:00:00Z",
    };
    this.detail.jobs = [job, ...this.detail.jobs.filter((record) => record.id !== jobId)];
    return {
      id: jobId,
      state: "queued",
      revision,
      ontology_version: this.detail.draft.ontology_version ?? undefined,
    };
  }

  async getJob(_kb: string, jobId: string): Promise<JobRecord> {
    if (!this.detail) throw new Error("缺少知识库");
    this.getJobCalls.push(jobId);
    const pending = this.pendingJobs[jobId];
    const job = this.detail.jobs.find((record) => record.id === jobId);
    if (!pending) {
      return { id: jobId, state: "failed", error: "发布任务不存在" };
    }
    if (pending.fail) {
      if (job) {
        job.state = "failed";
        job.error = pending.fail;
        job.attempts = 1;
      }
      return { id: jobId, state: "failed", error: pending.fail, attempts: 1 };
    }
    pending.step += 1;
    if (pending.step === 1) {
      if (job) {
        job.state = "building";
        job.attempts = 1;
      }
      return { id: jobId, state: "building", attempts: 1 };
    }
    const existing = this.detail.versions.map((record) => ({ ...record, active: false }));
    this.detail.versions = [
      {
        id: pending.version,
        version: pending.version,
        digest: "abcdef0123456789abcdef",
        created: "2026-12-22T10:00:00Z",
        active: true,
        ontology_version: this.detail.draft.ontology_version,
      },
      ...existing,
    ];
    this.detail.active = pending.version;
    this.detail.state = "published";
    if (job) {
      job.state = "published";
      job.attempts = 2;
    }
    return { id: jobId, state: "published", attempts: 2 };
  }

  async listReleases(): Promise<Release[]> {
    if (!this.detail) throw new Error("缺少知识库");
    return this.detail.versions.map((record) => ({
      ...clone(record),
      active: record.version === this.detail?.active,
    }));
  }

  async rollback(_kb: string, version: string): Promise<RollbackResult> {
    if (!this.detail) throw new Error("缺少知识库");
    this.rollbackCalls.push(version);
    this.detail.active = version;
    this.detail.state = "published";
    return { active: version, version, state: "published", epoch: 2 };
  }

  async cancelJob(): Promise<unknown> {
    return {};
  }

  async retryJob(): Promise<unknown> {
    return {};
  }

  async getPublishedSource(_kb: string, version: string, sourceId: string) {
    return { version, source_id: sourceId, sha256: "test", title: "Source", text: "source" };
  }

  async query(_kb: string, question: string): Promise<QueryResponse> {
    this.queryCalls.push(question);
    if (this.queryResult) return clone(this.queryResult);
    return {
      version: this.detail?.active ?? null,
      answer: "根据资料，这是通用回答。",
      status: "answered",
      evidence: [
        {
          id: "ev-1",
          documentId: "doc-1",
          documentTitle: "团队手册",
          version: "v1",
          page: 2,
          charStart: 10,
          charEnd: 42,
          location: "第2页 第1段",
          quote: "这是证据原文摘录。",
        },
      ],
      notices: ["回答仅基于当前发布版本。"],
    };
  }
}

describe("App 空库与主流程", () => {
  beforeEach(() => {
    window.history.replaceState(null, "", "/");
    window.sessionStorage.clear();
    document.title = "知识工作台";
  });

  it("删除知识库前要求确认并刷新到空库界面", async () => {
    const user = userEvent.setup();
    const api = new FakeApi();
    api.detail = emptyDetail("kb-1", "待删除知识库");
    api.detail.revision = 4;
    render(<App apiClient={api} />);

    expect(await screen.findByRole("heading", { name: "待删除知识库" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "删除知识库" }));
    expect(screen.getByText(/无法恢复/)).toBeInTheDocument();
    expect(api.deleteKbCalls).toEqual([]);
    await user.click(screen.getByRole("button", { name: "永久删除知识库" }));

    expect(await screen.findByRole("heading", { name: "还没有知识库" })).toBeInTheDocument();
    expect(api.deleteKbCalls).toEqual([{ kb: "kb-1", revision: 4 }]);
  });

  it("使用账户和密码登录工作台", async () => {
    const user = userEvent.setup();
    const api = new FakeApi();
    api.setToken("");
    render(<App apiClient={api} />);

    await user.type(screen.getByLabelText("账户"), "owner");
    await user.type(screen.getByLabelText("密码"), "correct horse");
    await user.click(screen.getByRole("button", { name: "登录工作台" }));

    expect(await screen.findByRole("heading", { name: "还没有知识库" })).toBeInTheDocument();
    expect(api.loginCalls).toEqual([{ account: "owner", password: "correct horse" }]);
    expect(api.getToken()).toBe("test-token");
  });

  it("空安装只显示创建知识库入口，并能创建新知识库", async () => {
    const user = userEvent.setup();
    const api = new FakeApi();
    render(<App apiClient={api} />);

    expect(await screen.findByText("还没有知识库")).toBeInTheDocument();
    expect(
      screen.queryByText(
        /\u5c97\u4f4d|\u6cd5\u89c4|\u516c\u5b89|\u4ea4\u901a|\u9655\u897f|\u8bc4\u6d4b|\u6f14\u793a/,
      ),
    ).not.toBeInTheDocument();

    await user.type(screen.getByLabelText("知识库名称"), "研发知识库");
    await user.click(screen.getByRole("button", { name: "创建知识库" }));

    await waitFor(() => expect(api.createCalls).toEqual(["研发知识库"]));
    expect(await screen.findAllByText("研发知识库")).not.toHaveLength(0);
    expect(screen.getByRole("link", { name: "资料" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "本体" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "候选审核" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Wiki" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "发布与回滚" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "问答" })).toBeInTheDocument();
  });

  it("完成上传、本体草稿审核、候选确认、Wiki、发布回滚、问答与证据定位主流程", async () => {
    const user = userEvent.setup();
    const api = new FakeApi();
    api.detail = emptyDetail("kb-1", "团队知识库");
    api.detail.versions = [
      {
        id: "rel-0",
        version: "rel-0",
        digest: "0000000000000000aaaa",
        created: "2026-12-21T08:00:00Z",
        active: false,
      },
    ];
    api.candidates = [
      {
        id: "cand-1",
        kind: "entity",
        name: "条目甲",
        type: "record",
        evidence: [
          {
            documentId: "doc-1",
            version: "v1",
            location: "第1页 字符 0-8",
            quote: "条目甲出现在资料开头。",
          },
        ],
      },
    ];

    render(<App apiClient={api} />);
    expect(await screen.findByRole("heading", { name: "团队知识库" })).toBeInTheDocument();

    // 资料上传
    await user.click(screen.getByRole("link", { name: "资料" }));
    const fileInput = await screen.findByLabelText("选择资料文件");
    const file = new File(["# 团队手册\n内容"], "guide.md", { type: "text/markdown" });
    await user.upload(fileInput, file);
    await user.type(screen.getByLabelText("资料标题"), "团队手册");
    await user.click(screen.getByRole("button", { name: "上传资料" }));
    expect(await screen.findByText("已上传资料：guide.md")).toBeInTheDocument();
    expect(await screen.findByText("已解析")).toBeInTheDocument();
    expect(api.detail.draft.documents).toHaveLength(1);

    // 本体草稿校验、保存与审核
    await user.click(screen.getByRole("link", { name: "本体" }));
    const editor = await screen.findByLabelText("本体 JSON");
    fireEvent.change(editor, { target: { value: '{"name":"","types":[]}' } });
    await user.click(screen.getByRole("button", { name: "校验本体" }));
    expect(await screen.findByText("校验未通过")).toBeInTheDocument();
    expect(await screen.findByText("至少定义一种实体类型")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "填入空白模板" }));
    await user.click(screen.getByRole("button", { name: "校验本体" }));
    expect(await screen.findByText("校验通过")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "保存草稿" }));
    expect(await screen.findByText(/本体草稿已保存/)).toBeInTheDocument();
    expect(await screen.findByText(/影响分析/)).toBeInTheDocument();
    await waitFor(() => expect(api.detail?.revision).toBe(1));

    await user.click(screen.getByRole("button", { name: "审核通过并生成版本" }));
    expect(await screen.findByText(/本体版本已审核：onto-1/)).toBeInTheDocument();
    await waitFor(() => expect(api.detail?.draft.ontology_version).toBe("onto-1"));
    expect(await screen.findByText("已审核版本：onto-1")).toBeInTheDocument();

    // 候选审核
    await user.click(screen.getByRole("link", { name: "候选审核" }));
    expect(await screen.findByText("条目甲")).toBeInTheDocument();
    expect(screen.getByText("条目甲出现在资料开头。")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "确认加入草稿" }));
    expect(await screen.findByText(/候选 cand-1 已确认加入草稿/)).toBeInTheDocument();
    expect(api.confirmCalls).toEqual(["cand-1"]);
    expect(api.detail.draft.graph.entities).toHaveLength(1);

    // Wiki 页面与来源引用
    await user.click(screen.getByRole("link", { name: "Wiki" }));
    expect(await screen.findByRole("heading", { name: "已确认知识摘要" })).toBeInTheDocument();
    const summary = screen.getByRole("region", { name: "已确认知识摘要" });
    expect(within(summary).getByText("实体")).toBeInTheDocument();
    expect(await screen.findByText(/尚无 Wiki 页面/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "新建页面" }));
    await user.type(screen.getByLabelText("页面标题"), "术语说明");
    await user.type(screen.getByLabelText("页面正文"), "这是页面正文内容。");
    await user.type(screen.getByLabelText("证据文档标识"), "doc-1");
    await user.type(screen.getByLabelText("证据位置"), "第1页");
    await user.type(screen.getByLabelText("证据摘录"), "原文摘录");
    await user.click(screen.getByRole("button", { name: "添加证据引用" }));
    await user.click(screen.getByRole("button", { name: "保存页面草稿" }));
    expect(await screen.findByText("页面草稿已保存。")).toBeInTheDocument();
    await waitFor(() => expect(api.detail?.draft.pages).toHaveLength(1));
    expect(api.detail?.draft.pages[0].evidence[0].document_id).toBe("doc-1");

    // 发布与回滚
    await user.click(screen.getByRole("link", { name: "发布与回滚" }));
    expect(await screen.findByText("rel-0")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "发布当前草稿" }));
    expect(await screen.findByText(/已创建发布任务/)).toBeInTheDocument();
    await waitFor(() => expect(api.detail?.active).toBe("rel-1"), { timeout: 4000 });
    expect(api.publishCalls).toHaveLength(1);
    expect(api.publishCalls[0].key.length).toBeGreaterThan(0);
    expect(await screen.findByText(/发布完成，活动版本：rel-1/)).toBeInTheDocument();
    expect(await screen.findByText("活动版本")).toBeInTheDocument();
    expect(api.getJobCalls).toEqual(["job-1", "job-1"]);

    const rollbackButtons = screen.getAllByRole("button", { name: "回滚到此版本" });
    expect(rollbackButtons).toHaveLength(1);
    await user.click(rollbackButtons[0]);
    expect(screen.getByRole("heading", { name: "回滚到版本 rel-0" })).toBeInTheDocument();
    expect(api.rollbackCalls).toEqual([]);
    await user.click(screen.getByRole("button", { name: "确认回滚" }));
    expect(await screen.findByText(/已回滚到版本 rel-0/)).toBeInTheDocument();
    expect(api.rollbackCalls).toEqual(["rel-0"]);
    await waitFor(() => expect(api.detail?.active).toBe("rel-0"));

    // 问答与证据定位
    await user.click(screen.getByRole("link", { name: "问答" }));
    await user.type(await screen.findByLabelText("问题"), "这个知识库说明了什么？");
    await user.click(screen.getByRole("button", { name: "提问" }));
    expect(await screen.findByText("根据资料，这是通用回答。")).toBeInTheDocument();
    expect(api.queryCalls).toEqual(["这个知识库说明了什么？"]);
    expect(await screen.findByText("绑定版本：rel-0")).toBeInTheDocument();
    expect(screen.getByText("回答仅基于当前发布版本。")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /团队手册/ }));
    expect(await screen.findByText("证据定位")).toBeInTheDocument();
    const locator = screen.getByLabelText("证据定位");
    expect(within(locator).getByText("10 - 42")).toBeInTheDocument();
    expect(within(locator).getByText("第2页 第1段")).toBeInTheDocument();
    expect(within(locator).getByText("这是证据原文摘录。")).toBeInTheDocument();
  });

  it("候选审核可为现有资料生成候选，并在待审与确认后展示原文引文与定位", async () => {
    const user = userEvent.setup();
    const api = new FakeApi();
    api.detail = emptyDetail("kb-1", "测试知识库");
    api.detail.revision = 2;
    api.detail.draft.ontology_version = "onto-1";
    api.extractProduces = [
      {
        id: "cand-extract-1",
        kind: "entity",
        name: "条目乙",
        type: "record",
        evidence: [
          {
            documentId: "doc-1",
            documentSha256: "abcdef0123456789abcdef",
            location: "第 2 页 · 第 1 段 · 字符 10-20",
            quote: "条目乙的原文引文。",
            charStart: 10,
            charEnd: 20,
          },
        ],
      },
    ];

    render(<App apiClient={api} />);
    expect(await screen.findByRole("heading", { name: "测试知识库" })).toBeInTheDocument();

    await user.click(screen.getByRole("link", { name: "候选审核" }));
    expect(await screen.findByText(/暂无待审核候选/)).toBeInTheDocument();
    const extractButton = await screen.findByRole("button", { name: "为现有资料生成候选" });
    expect(extractButton).toBeEnabled();
    await user.click(extractButton);

    expect(await screen.findByText("已为现有资料生成候选：新增 1 条。")).toBeInTheDocument();
    expect(api.extractCalls).toEqual([{ revision: 2, all: true }]);
    expect(await screen.findByText("条目乙的原文引文。")).toBeInTheDocument();
    expect(screen.getByText(/第 2 页 · 第 1 段 · 字符 10-20/)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "定位原文" }));
    const locator = screen.getByLabelText("候选证据定位");
    expect(within(locator).getByText("doc-1")).toBeInTheDocument();
    expect(within(locator).getByText("10 - 20")).toBeInTheDocument();
    expect(within(locator).getByText("条目乙的原文引文。")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "确认加入草稿" }));
    expect(await screen.findByText(/候选 cand-extract-1 已确认加入草稿/)).toBeInTheDocument();
    expect(await screen.findByRole("button", { name: "已确认" })).toBeDisabled();
    expect(screen.getAllByText("条目乙的原文引文。").length).toBeGreaterThan(0);
    expect(screen.getByRole("button", { name: "收起定位" })).toBeInTheDocument();
  });

  it("候选审核在缺少已审核本体版本时禁用生成候选按钮", async () => {
    const api = new FakeApi();
    api.detail = emptyDetail("kb-1", "测试知识库");
    render(<App apiClient={api} />);
    expect(await screen.findByRole("heading", { name: "测试知识库" })).toBeInTheDocument();
    await userEvent.setup().click(screen.getByRole("link", { name: "候选审核" }));
    expect(await screen.findByRole("button", { name: "为现有资料生成候选" })).toBeDisabled();
    expect(screen.getByText(/请先在“本体”中定义并审核通过本体版本/)).toBeInTheDocument();
  });

  it("资料列表将 parse_status 本地化为中文状态", async () => {
    const user = userEvent.setup();
    const api = new FakeApi();
    api.detail = emptyDetail("kb-1", "测试知识库");
    api.detail.draft.documents = [
      { id: "doc-ok", title: "成功资料", status: "ok" },
      { id: "doc-failed", title: "失败资料", status: "failed" },
      { id: "doc-pending", title: "等待资料", status: "pending" },
      { id: "doc-building", title: "构建资料", status: "building" },
    ];
    render(<App apiClient={api} />);
    expect(await screen.findByRole("heading", { name: "测试知识库" })).toBeInTheDocument();
    await user.click(screen.getByRole("link", { name: "资料" }));

    expect(await screen.findByText("已解析")).toBeInTheDocument();
    expect(screen.getByText("解析失败")).toBeInTheDocument();
    expect(screen.getByText("待解析")).toBeInTheDocument();
    expect(screen.getByText("解析中")).toBeInTheDocument();
    expect(screen.queryByText("ok")).not.toBeInTheDocument();
    expect(screen.queryByText("building")).not.toBeInTheDocument();
  });

  it("问答面板展示人类可读的证据位置与字符区间", async () => {
    const user = userEvent.setup();
    const api = new FakeApi();
    api.detail = emptyDetail("kb-1", "测试知识库");
    api.querySuggestions = ["问题示例一？", "问题示例二？"];
    api.queryResult = {
      version: "rel-1",
      answer: "根据资料，这是通用回答。",
      status: "answered",
      evidence: [
        {
          id: "ev-1",
          documentId: "doc-1",
          documentTitle: "团队手册",
          version: "v1",
          page: 2,
          paragraph: 1,
          charStart: 10,
          charEnd: 42,
          location: "第 2 页 · 标题：团队手册 · 第 1 段 · 字符 10-42",
          quote: "这是证据原文摘录。",
        },
      ],
      notices: [],
    };
    render(<App apiClient={api} />);
    expect(await screen.findByRole("heading", { name: "测试知识库" })).toBeInTheDocument();
    await user.click(screen.getByRole("link", { name: "问答" }));
    await user.click(await screen.findByRole("button", { name: "问题示例一？" }));
    expect(screen.getByLabelText("问题")).toHaveValue("问题示例一？");
    await user.clear(screen.getByLabelText("问题"));
    await user.type(screen.getByLabelText("问题"), "这个知识库说明了什么？");
    await user.click(screen.getByRole("button", { name: "提问" }));

    expect(await screen.findByText("根据资料，这是通用回答。")).toBeInTheDocument();
    const evidenceButton = screen.getByRole("button", { name: /团队手册/ });
    expect(within(evidenceButton).getByText("第 2 页 · 标题：团队手册 · 第 1 段 · 字符 10-42")).toBeInTheDocument();
    await user.click(evidenceButton);
    const locator = screen.getByLabelText("证据定位");
    expect(within(locator).getByText("第 2 页 · 标题：团队手册 · 第 1 段 · 字符 10-42")).toBeInTheDocument();
    expect(within(locator).getByText("10 - 42")).toBeInTheDocument();
    expect(within(locator).getByText("这是证据原文摘录。")).toBeInTheDocument();
    expect(screen.queryByText("未提供")).not.toBeInTheDocument();
  });

  it("问答面板渲染结构化 blocks 并保留证据定位能力", async () => {
    const user = userEvent.setup();
    const api = new FakeApi();
    api.detail = emptyDetail("kb-1", "测试知识库");
    api.queryResult = {
      version: "rel-1",
      answer: "兼容回答",
      status: "answered",
      evidence: [
        {
          id: "ev-1",
          sourceId: "doc-1",
          documentId: "doc-1",
          documentTitle: "团队手册",
          version: "v1",
          page: 2,
          paragraph: 1,
          charStart: 0,
          charEnd: 3,
          location: "第 2 页 · 标题：团队手册 · 第 1 段 · 字符 0-3",
          quote: "这是证据原文摘录。",
        },
        {
          id: "ev-2",
          sourceId: "doc-2",
          documentId: "doc-2",
          documentTitle: "补充资料",
          version: "v1",
          page: 1,
          charStart: 0,
          charEnd: 2,
          location: "第 1 页 · 标题：补充资料 · 字符 0-2",
          quote: "第二条证据。",
        },
      ],
      blocks: [
        { type: "summary", text: "结构化摘要", evidence_ids: ["ev-1"] },
        { type: "evidence", title: "关键证据", evidence_ids: ["ev-1", "ev-2"] },
        {
          type: "graph_path",
          scope: "neighborhood",
          note: "当前展示为有界关系邻域。",
          version: "rel-1",
          truncated: true,
          nodes: [
            { id: "e-1", name: "G-1", type: "group", depth: 0 },
            { id: "e-2", name: "R-1", type: "item", depth: 1 },
          ],
          edges: [
            {
              id: "rel-1",
              source: "e-1",
              target: "e-2",
              kind: "owns",
              evidence_ids: ["ev-1", "ev-2"],
            },
            {
              id: "rel-empty",
              source: "e-2",
              target: "e-3",
              kind: "orphan",
              evidence_ids: [],
            },
          ],
          evidence_ids: ["ev-1", "ev-2"],
        },
        { type: "future_widget", text: "未知块内容" },
      ],
      notices: [],
    };
    render(<App apiClient={api} />);
    expect(await screen.findByRole("heading", { name: "测试知识库" })).toBeInTheDocument();
    await user.click(screen.getByRole("link", { name: "问答" }));
    await user.type(await screen.findByLabelText("问题"), "G-1 和 R-1 是什么关系？");
    await user.click(screen.getByRole("button", { name: "提问" }));

    expect(await screen.findByText("结构化摘要")).toBeInTheDocument();
    expect(screen.queryByText("兼容回答")).not.toBeInTheDocument();
    expect(screen.queryByText("未知块内容")).not.toBeInTheDocument();
    const evidenceBlock = screen.getByLabelText("结构化证据引用");
    expect(within(evidenceBlock).getByText("关键证据")).toBeInTheDocument();
    const evidenceSection = screen
      .getByRole("heading", { name: /引用证据/ })
      .closest(".evidence-section") as HTMLElement;
    expect(within(evidenceSection).getByRole("button", { name: /团队手册/ })).toBeInTheDocument();
    const graphPath = screen.getByLabelText("关系邻域");
    expect(within(graphPath).getByText("G-1")).toBeInTheDocument();
    expect(within(graphPath).getByText("R-1")).toBeInTheDocument();
    expect(within(graphPath).getByText(/owns/)).toBeInTheDocument();
    expect(within(graphPath).getByText("当前展示为有界关系邻域。")).toBeInTheDocument();
    expect(within(graphPath).getByText("结果已截断")).toBeInTheDocument();
    expect(within(graphPath).queryByText("orphan")).not.toBeInTheDocument();
    await user.click(within(graphPath).getByRole("button", { name: "ev-1" }));
    const locator = screen.getByLabelText("证据定位");
    expect(within(locator).getByText("这是证据原文摘录。")).toBeInTheDocument();
    await user.click(within(locator).getByRole("button", { name: "打开发布版本原文" }));
    expect(await screen.findByLabelText("发布版本原文")).toBeInTheDocument();
    await user.click(within(graphPath).getByRole("button", { name: "ev-2" }));
    expect(screen.queryByLabelText("发布版本原文")).not.toBeInTheDocument();
    expect(within(screen.getByLabelText("证据定位")).getByText("第二条证据。")).toBeInTheDocument();
  });

  it("问答面板用统一表格渲染比较块与表格块", async () => {
    const user = userEvent.setup();
    const api = new FakeApi();
    api.detail = emptyDetail("kb-1", "测试知识库");
    api.queryResult = {
      version: "rel-1",
      answer: "兼容回答",
      status: "answered",
      evidence: [
        {
          id: "ev-1",
          documentId: "doc-1",
          documentTitle: "团队手册",
          version: "v1",
          quote: "证据原文摘录。",
        },
      ],
      blocks: [
        { type: "summary", text: "结构化摘要", evidence_ids: ["ev-1"] },
        {
          type: "comparison",
          title: "对比要点",
          columns: ["对比项", "内容", "证据"],
          rows: [{ cells: ["团队手册", "对比内容", "ev-1"], evidence_ids: ["ev-1"] }],
          evidence_ids: ["ev-1"],
        },
        {
          type: "table",
          title: "资料要点",
          columns: ["条目", "内容", "证据"],
          rows: [{ cells: ["要点 1", "列表内容", "ev-1"], evidence_ids: ["ev-1"] }],
          evidence_ids: ["ev-1"],
        },
      ],
      notices: [],
    };
    render(<App apiClient={api} />);
    expect(await screen.findByRole("heading", { name: "测试知识库" })).toBeInTheDocument();
    await user.click(screen.getByRole("link", { name: "问答" }));
    await user.type(await screen.findByLabelText("问题"), "对比并列出要点");
    await user.click(screen.getByRole("button", { name: "提问" }));

    expect(await screen.findByRole("heading", { name: "对比要点" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "资料要点" })).toBeInTheDocument();
    expect(screen.getByText("对比内容")).toBeInTheDocument();
    expect(screen.getByText("列表内容")).toBeInTheDocument();
    const comparison = screen.getByLabelText("对比要点");
    expect(within(comparison).getByText("对比项")).toBeInTheDocument();
    await user.click(within(comparison).getByRole("button", { name: "ev-1" }));
    expect(within(screen.getByLabelText("证据定位")).getByText("证据原文摘录。")).toBeInTheDocument();
  });

  it("发布面板轮询异步任务并在完成后自动刷新活动版本", async () => {
    const user = userEvent.setup();
    const api = new FakeApi();
    api.detail = emptyDetail("kb-1", "测试知识库");
    api.detail.revision = 1;
    api.detail.draft.ontology = { name: "本体", types: [{ id: "record", name: "Record" }], relations: [] };
    api.detail.draft.ontology_version = "onto-1";
    api.detail.versions = [
      {
        id: "rel-0",
        version: "rel-0",
        digest: "0000000000000000aaaa",
        created: "2026-12-21T08:00:00Z",
        active: false,
      },
    ];
    render(<App apiClient={api} />);
    expect(await screen.findByRole("heading", { name: "测试知识库" })).toBeInTheDocument();
    await user.click(screen.getByRole("link", { name: "发布与回滚" }));
    expect(await screen.findByText("rel-0")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "发布当前草稿" }));

    expect(await screen.findByText(/已创建发布任务/)).toBeInTheDocument();
    expect(await screen.findByText("发布完成，活动版本：rel-1。", undefined, { timeout: 4000 })).toBeInTheDocument();
    expect(api.getJobCalls).toEqual(["job-1", "job-1"]);
    expect(api.detail.active).toBe("rel-1");
    expect(screen.getByText("当前活动版本：").parentElement).toHaveTextContent("当前活动版本：rel-1");
    const releasesSection = screen
      .getByRole("heading", { name: /发布版本（2）/ })
      .closest(".subsection") as HTMLElement;
    const releaseCard = within(releasesSection)
      .getByText("rel-1", { selector: "strong.mono" })
      .closest("li");
    expect(releaseCard).not.toBeNull();
    expect(within(releaseCard as HTMLElement).getByText("活动版本")).toBeInTheDocument();
  });

  it("发布面板轮询到失败时显示任务诊断并结束发布状态", async () => {
    const user = userEvent.setup();
    const api = new FakeApi();
    api.detail = emptyDetail("kb-1", "测试知识库");
    api.detail.revision = 1;
    api.detail.draft.ontology = { name: "本体", types: [{ id: "record", name: "Record" }], relations: [] };
    api.detail.draft.ontology_version = "onto-1";
    api.failNextPublish = "对象存储不可用";
    render(<App apiClient={api} />);
    expect(await screen.findByRole("heading", { name: "测试知识库" })).toBeInTheDocument();
    await user.click(screen.getByRole("link", { name: "发布与回滚" }));
    await user.click(await screen.findByRole("button", { name: "发布当前草稿" }));

    expect(
      await screen.findByText("发布任务 job-1 失败：对象存储不可用", undefined, { timeout: 4000 }),
    ).toBeInTheDocument();
    expect(api.getJobCalls).toEqual(["job-1"]);
    expect(api.detail.active).toBeNull();
    expect(screen.getByRole("button", { name: "发布当前草稿" })).toBeEnabled();
  });
});

describe("阶段一 P0 回归：离开保护、竞态、权限矩阵与原文布局", () => {
  beforeEach(() => {
    window.history.replaceState(null, "", "/");
    window.sessionStorage.clear();
    document.title = "知识工作台";
  });

  it("Wiki 有未保存修改时切到资料 Tab 再切回 Wiki 仍保留草稿", async () => {
    const user = userEvent.setup();
    const api = new FakeApi();
    api.detail = emptyDetail("kb-1", "Wiki 保护库");
    api.detail.draft.pages = [
      { id: "page-1", title: "首页", body: "首页内容", evidence: [] },
      { id: "page-2", title: "详情页", body: "详情正文", evidence: [] },
    ];
    render(<App apiClient={api} />);

    expect(await screen.findByRole("heading", { name: "Wiki 保护库" })).toBeInTheDocument();
    await user.click(screen.getByRole("link", { name: "Wiki" }));
    await user.click(await screen.findByRole("button", { name: /详情页/ }));
    await user.clear(screen.getByLabelText("页面标题"));
    await user.type(screen.getByLabelText("页面标题"), "未保存的详情标题");
    await user.type(screen.getByLabelText("页面正文"), " + 追加未保存正文");

    await user.click(screen.getByRole("link", { name: "资料" }));
    expect(await screen.findByRole("button", { name: "上传资料" })).toBeInTheDocument();
    await user.click(screen.getByRole("link", { name: "Wiki" }));

    expect(await screen.findByLabelText("页面标题")).toHaveValue("未保存的详情标题");
    expect(screen.getByLabelText("页面正文")).toHaveValue("详情正文 + 追加未保存正文");
  });

  it("快速切换知识库时，迟到的旧知识库响应不会覆盖当前选中知识库", async () => {
    const user = userEvent.setup();
    const api = new FakeApi();
    const detailA = emptyDetail("kb-a", "知识库甲");
    const detailB = emptyDetail("kb-b", "知识库乙");
    let resolveA: ((value: KbDetail) => void) | null = null;
    const promiseA = new Promise<KbDetail>((resolve) => {
      resolveA = resolve;
    });

    const multiStatus: StatusResponse = {
      state: "published",
      libraries: [
        { id: "kb-a", name: "知识库甲", state: "published", role: "owner" },
        { id: "kb-b", name: "知识库乙", state: "published", role: "owner" },
      ],
    };
    api.getStatus = async () => clone(multiStatus);
    api.getKb = async (kb: string) => {
      if (kb === "kb-a") return promiseA;
      if (kb === "kb-b") return clone(detailB);
      throw new Error("未知知识库");
    };

    render(<App apiClient={api} />);
    await user.click(await screen.findByRole("button", { name: /知识库乙/ }));
    expect(await screen.findByRole("heading", { name: "知识库乙" })).toBeInTheDocument();

    resolveA!(clone(detailA));
    await new Promise((resolve) => setTimeout(resolve, 50));

    expect(screen.queryByRole("heading", { name: "知识库甲" })).not.toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "知识库乙" })).toBeInTheDocument();
  });

  describe.each([
    {
      role: "reviewer",
      expected: {
        uploadForm: false,
        ontologyReadOnly: true,
        saveOntology: false,
        approveOntology: true,
        generateOntologyCandidate: false,
        ontologyCandidateReview: true,
        candidateConfirm: false,
        candidateExtract: false,
        wikiSave: false,
        publishButton: true,
        rollbackButton: true,
        retryPublishJob: true,
      },
    },
    {
      role: "editor",
      expected: {
        uploadForm: true,
        ontologyReadOnly: false,
        saveOntology: true,
        approveOntology: false,
        generateOntologyCandidate: true,
        ontologyCandidateReview: false,
        candidateConfirm: true,
        candidateExtract: true,
        wikiSave: true,
        publishButton: false,
        rollbackButton: false,
        retryPublishJob: false,
      },
    },
  ])("角色 $role 的按钮与只读矩阵", ({ role, expected }) => {
    it("只展示当前角色有后端权限的操作入口", async () => {
      const user = userEvent.setup();
      const api = new FakeApi();
      api.detail = emptyDetail("kb-1", "权限矩阵库");
      api.detail.role = role;
      api.detail.draft.ontology = { name: "本体", types: [{ id: "record", name: "条目" }], relations: [] };
      api.detail.draft.ontology_version = "onto-1";
      api.detail.draft.documents = [{ id: "doc-1", title: "资料一", status: "parsed" }];
      api.detail.draft.pages = [{ id: "page-1", title: "页面一", body: "正文", evidence: [] }];
      api.detail.jobs = [
        { id: "pub-failed", kind: "publish", state: "failed" },
        { id: "parse-failed", kind: "parse", state: "failed" },
      ];
      api.detail.versions = [{ id: "rel-0", version: "rel-0", active: false }];
      api.ontologyCandidates = [
        {
          id: "oc-1",
          schema: { name: "候选本体", types: [{ id: "record", name: "条目" }], relations: [] },
          sourceIds: ["doc-1"],
          status: "pending",
        },
      ];
      api.candidates = [{ id: "cand-1", kind: "entity", name: "实体甲", status: "pending" }];

      render(<App apiClient={api} />);
      expect(await screen.findByRole("heading", { name: "权限矩阵库" })).toBeInTheDocument();

      await user.click(screen.getByRole("link", { name: "资料" }));
      await screen.findByRole("heading", { name: "资料" });
      if (expected.uploadForm) {
        expect(await screen.findByRole("button", { name: "上传资料" })).toBeInTheDocument();
      } else {
        expect(await screen.findByText(/当前角色仅可查看资料/)).toBeInTheDocument();
        expect(screen.queryByRole("button", { name: "上传资料" })).not.toBeInTheDocument();
        expect(screen.queryByRole("button", { name: "移除资料" })).not.toBeInTheDocument();
      }

      await user.click(screen.getByRole("link", { name: "本体" }));
      const ontologyEditor = await screen.findByLabelText("本体 JSON");
      if (expected.ontologyReadOnly) {
        expect(ontologyEditor).toHaveAttribute("readonly");
      } else {
        expect(ontologyEditor).not.toHaveAttribute("readonly");
      }
      expect(Boolean(screen.queryByRole("button", { name: "保存草稿" }))).toBe(expected.saveOntology);
      expect(Boolean(screen.queryByRole("button", { name: "审核通过并生成版本" }))).toBe(expected.approveOntology);
      expect(Boolean(screen.queryByRole("button", { name: "从资料生成本体候选" }))).toBe(expected.generateOntologyCandidate);
      expect(Boolean(screen.queryByRole("button", { name: "审核并应用" }))).toBe(expected.ontologyCandidateReview);
      expect(Boolean(screen.queryByRole("button", { name: "填入空白模板" }))).toBe(expected.generateOntologyCandidate);
      expect(screen.getByRole("button", { name: "校验本体" })).toBeEnabled();

      await user.click(screen.getByRole("link", { name: "候选审核" }));
      expect(Boolean(await screen.findByText("实体甲"))).toBe(true);
      expect(Boolean(screen.queryByRole("button", { name: "确认加入草稿" }))).toBe(expected.candidateConfirm);
      expect(Boolean(screen.queryByRole("button", { name: "为现有资料生成候选" }))).toBe(expected.candidateExtract);

      await user.click(screen.getByRole("link", { name: "Wiki" }));
      await screen.findByLabelText("页面标题");
      expect(Boolean(screen.queryByRole("button", { name: "保存页面草稿" }))).toBe(expected.wikiSave);

      await user.click(screen.getByRole("link", { name: "发布与回滚" }));
      await screen.findByRole("heading", { name: "发布与回滚" });
      expect(Boolean(screen.queryByRole("button", { name: "发布当前草稿" }))).toBe(expected.publishButton);
      expect(Boolean(screen.queryByRole("button", { name: "回滚到此版本" }))).toBe(expected.rollbackButton);
      expect(Boolean(screen.queryByRole("button", { name: "重试发布任务" }))).toBe(expected.retryPublishJob);
    });
  });

  it("reader 角色只看到概览、Wiki 与问答 Tab 且无编辑入口", async () => {
    const user = userEvent.setup();
    const api = new FakeApi();
    api.detail = emptyDetail("kb-1", "读者库");
    api.detail.role = "reader";
    api.detail.draft.pages = [{ id: "page-1", title: "公开页", body: "公开内容", evidence: [] }];
    render(<App apiClient={api} />);

    expect(await screen.findByRole("heading", { name: "读者库" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "概览" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Wiki" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "问答" })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "资料" })).not.toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "发布与回滚" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "删除知识库" })).not.toBeInTheDocument();

    await user.click(screen.getByRole("link", { name: "Wiki" }));
    await screen.findByLabelText("页面标题");
    expect(screen.getByLabelText("页面标题")).toHaveAttribute("readonly");
    expect(screen.queryByRole("button", { name: "保存页面草稿" })).not.toBeInTheDocument();
  });

  it("原文查看只渲染命中上下文窗口、支持展开全文并缓存同文档原文", async () => {
    const user = userEvent.setup();
    const api = new FakeApi();
    api.detail = emptyDetail("kb-1", "问答原文库");
    api.detail.active = "rel-1";
    api.detail.state = "published";
    const longText = "前".repeat(2000) + "目标证据原文片段" + "后".repeat(3000);
    const getSourceSpy = vi.fn(async (_kb: string, version: string, sourceId: string) => ({
      version,
      source_id: sourceId,
      sha256: "sha",
      title: "超长手册",
      text: longText,
    }));
    api.getPublishedSource = getSourceSpy;
    api.queryResult = {
      version: "rel-1",
      answer: "长文档回答",
      status: "answered",
      evidence: [
        { id: "ev-1", sourceId: "doc-1", documentId: "doc-1", documentTitle: "超长手册", charStart: 2000, charEnd: 2008, quote: "目标证据原文片段" },
        { id: "ev-2", sourceId: "doc-1", documentId: "doc-1", documentTitle: "超长手册", charStart: 2050, charEnd: 2058, quote: "第二处引用" },
      ],
      notices: [],
    };

    render(<App apiClient={api} />);
    expect(await screen.findByRole("heading", { name: "问答原文库" })).toBeInTheDocument();
    await user.click(screen.getByRole("link", { name: "问答" }));
    await user.type(await screen.findByLabelText("问题"), "请定位原文");
    await user.click(screen.getByRole("button", { name: "提问" }));

    const evidenceButtons = await screen.findAllByRole("button", { name: /超长手册/ });
    await user.click(evidenceButtons[0]);
    await user.click(await screen.findByRole("button", { name: "打开发布版本原文" }));

    const viewer = await screen.findByLabelText("发布版本原文");
    const pre = viewer.querySelector("pre") as HTMLPreElement;
    expect(pre).not.toBeNull();
    expect(pre.textContent).toContain("目标证据原文片段");
    expect(pre.textContent!.length).toBeLessThan(longText.length);
    expect(viewer.querySelector("mark")).not.toBeNull();
    expect(getSourceSpy).toHaveBeenCalledTimes(1);

    await user.click(screen.getByRole("button", { name: "展开全文" }));
    expect(viewer.querySelector("pre")!.textContent).toBe(longText);

    // 切到同一文档的另一处证据再打开，命中缓存不再请求接口
    await user.click(evidenceButtons[1]);
    await user.click(within(screen.getByLabelText("证据定位")).getByRole("button", { name: "打开发布版本原文" }));
    await waitFor(() => expect(screen.getByLabelText("发布版本原文").querySelector("mark")).not.toBeNull());
    expect(getSourceSpy).toHaveBeenCalledTimes(1);
  });
});


describe("阶段二任务 2.1：URL 路由与链接导航", () => {
  beforeEach(() => {
    window.history.replaceState(null, "", "/");
    window.sessionStorage.clear();
    document.title = "知识工作台";
  });

  it("顶部导航为带 href 的链接，点击切换 URL、aria-current 与 document.title", async () => {
    const user = userEvent.setup();
    const api = new FakeApi();
    api.detail = emptyDetail("kb-1", "路由知识库");
    render(<App apiClient={api} />);

    const ontologyLink = await screen.findByRole("link", { name: "本体" });
    const nav = screen.getByRole("navigation", { name: "工作台导航" });
    expect(nav).not.toHaveAttribute("role", "tablist");
    expect(screen.queryByRole("tab")).toBeNull();
    expect(ontologyLink).toHaveAttribute("href", "/kb/kb-1/ontology");

    await user.click(ontologyLink);
    expect(window.location.pathname).toBe("/kb/kb-1/ontology");
    await waitFor(() => expect(document.title).toBe("本体 · 路由知识库 - 知识工作台"));
    expect(screen.getByRole("link", { name: "本体" })).toHaveAttribute("aria-current", "page");
    expect(screen.getByRole("link", { name: "概览" })).not.toHaveAttribute("aria-current");

    // Ctrl/Cmd 点击不拦截（保留新标签页原生行为语义，不触发 SPA 跳转）
    window.history.replaceState(null, "", "/kb/kb-1/overview");
    act(() => { window.dispatchEvent(new PopStateEvent("popstate")); });
    // 临时拦截浏览器默认跳转，避免 jsdom 触发未实现的整页 navigation
    const link = screen.getByRole("link", { name: "问答" });
    const preventNative = (event: Event) => event.preventDefault();
    link.addEventListener("click", preventNative);
    try {
      fireEvent.click(link, { ctrlKey: true });
      expect(window.location.pathname).toBe("/kb/kb-1/overview");
    } finally {
      link.removeEventListener("click", preventNative);
    }
  });

  it("URL 直达指定 Tab，并通过浏览器历史回退/前进切换视图", async () => {
    const api = new FakeApi();
    api.detail = emptyDetail("kb-1", "直达知识库");
    api.detail.draft.pages = [{ id: "page-1", title: "直达页面", body: "正文", evidence: [] }];
    window.history.replaceState(null, "", "/kb/kb-1/wiki");
    render(<App apiClient={api} />);

    expect(await screen.findByRole("heading", { name: "已确认知识摘要" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Wiki" })).toHaveAttribute("aria-current", "page");

    // 点击“本体”产生一条新历史，再后退回到 Wiki
    fireEvent.click(screen.getByRole("link", { name: "本体" }));
    expect(await screen.findByLabelText("本体 JSON")).toBeInTheDocument();
    expect(window.location.pathname).toBe("/kb/kb-1/ontology");

    await act(async () => {
      window.history.back();
      await new Promise((resolve) => setTimeout(resolve, 20));
    });
    await waitFor(() => expect(window.location.pathname).toBe("/kb/kb-1/wiki"), { timeout: 2000 });
    expect(await screen.findByRole("heading", { name: "已确认知识摘要" })).toBeInTheDocument();
  });

  it("根路径 / 自动 replaceState 到第一个可用知识库的概览", async () => {
    const api = new FakeApi();
    api.detail = emptyDetail("kb-1", "默认库");
    const replaceSpy = vi.spyOn(window.history, "replaceState");
    try {
      render(<App apiClient={api} />);
      expect(await screen.findByRole("heading", { name: "默认库" })).toBeInTheDocument();
      await waitFor(() => expect(window.location.pathname).toBe("/kb/kb-1/overview"));
      expect(replaceSpy.mock.calls.some((call) => String(call[2]).includes("/kb/kb-1/overview"))).toBe(true);
    } finally {
      replaceSpy.mockRestore();
    }
  });

  it("reader 直达无权限 URL 时 replace 重定向到首个可用 Tab", async () => {
    const api = new FakeApi();
    api.detail = emptyDetail("kb-1", "读者路由库");
    api.detail.role = "reader";
    window.history.replaceState(null, "", "/kb/kb-1/publish");
    render(<App apiClient={api} />);

    expect(await screen.findByRole("heading", { name: "读者路由库" })).toBeInTheDocument();
    await waitFor(() => expect(window.location.pathname).toBe("/kb/kb-1/overview"));
    expect(screen.queryByRole("link", { name: "发布与回滚" })).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: "概览" })).toHaveAttribute("aria-current", "page");
  });

  it("未登录直达目标路径保持登录页 URL 不变，登录成功后恢复目标视图与标题", async () => {
    const user = userEvent.setup();
    const api = new FakeApi();
    api.detail = emptyDetail("kb-1", "恢复目标库");
    api.setToken("");
    window.history.replaceState(null, "", "/kb/kb-1/ontology");
    render(<App apiClient={api} />);

    expect(screen.getByRole("button", { name: "登录工作台" })).toBeInTheDocument();
    expect(window.location.pathname).toBe("/kb/kb-1/ontology");
    expect(document.title).toBe("登录 - 知识工作台");

    await user.type(screen.getByLabelText("账户"), "owner");
    await user.type(screen.getByLabelText("密码"), "correct horse");
    await user.click(screen.getByRole("button", { name: "登录工作台" }));

    expect(await screen.findByLabelText("本体 JSON")).toBeInTheDocument();
    await waitFor(() => expect(window.location.pathname).toBe("/kb/kb-1/ontology"));
    expect(document.title).toBe("本体 · 恢复目标库 - 知识工作台");
  });
});


describe("阶段二任务 2.2：原生确认对话框工作流", () => {
  beforeEach(() => {
    window.history.replaceState(null, "", "/");
    window.sessionStorage.clear();
  });

  it("删除知识库失败时对话框保持打开并在内部提示错误，Esc 取消后焦点归还删除按钮", async () => {
    const user = userEvent.setup();
    const api = new FakeApi();
    api.detail = emptyDetail("kb-1", "受保护知识库");
    api.deleteKb = vi.fn(async () => {
      throw new Error("存在进行中的发布任务，删除失败");
    });
    render(<App apiClient={api} />);

    const deleteTrigger = await screen.findByRole("button", { name: "删除知识库" });
    await user.click(deleteTrigger);
    const dialog = screen.getByRole("heading", { name: "永久删除“受保护知识库”" }).closest("dialog") as HTMLDialogElement;
    expect(dialog.open).toBe(true);

    await user.click(screen.getByRole("button", { name: "永久删除知识库" }));
    expect(await within(dialog).findByRole("alert")).toHaveTextContent("删除失败");
    expect(dialog.open).toBe(true);
    expect(screen.getByRole("heading", { name: "受保护知识库" })).toBeInTheDocument();

    fireEvent(dialog, new Event("cancel", { cancelable: true }));
    await waitFor(() => expect(dialog.open).toBe(false));
    expect(screen.queryByRole("button", { name: "永久删除知识库" })).toBeNull();
    expect(document.activeElement).toBe(deleteTrigger);
  });
});


describe("阶段二任务 2.3：表单校验收敛与原生无障碍", () => {
  beforeEach(() => {
    window.history.replaceState(null, "", "/");
    window.sessionStorage.clear();
  });

  it("Skip Link 指向唯一的主内容容器且 tabindex=-1，空库与有库分支均满足", async () => {
    const apiEmpty = new FakeApi();
    const first = render(<App apiClient={apiEmpty} />);
    expect(await screen.findByRole("heading", { name: "还没有知识库" })).toBeInTheDocument();
    const skipEmpty = screen.getByRole("link", { name: "跳到主内容" });
    expect(skipEmpty).toHaveAttribute("href", "#main-content");
    const mainsEmpty = document.querySelectorAll("main#main-content");
    expect(mainsEmpty).toHaveLength(1);
    expect(mainsEmpty[0]).toHaveAttribute("tabindex", "-1");
    first.unmount();

    const apiOne = new FakeApi();
    apiOne.detail = emptyDetail("kb-1", "主内容库");
    render(<App apiClient={apiOne} />);
    expect(await screen.findByRole("heading", { name: "主内容库" })).toBeInTheDocument();
    expect(document.querySelectorAll("main#main-content")).toHaveLength(1);
    expect(screen.getByRole("link", { name: "跳到主内容" })).toHaveAttribute("href", "#main-content");
  });

  it("新建知识库空表单走自定义错误并关联 aria-invalid / aria-describedby", async () => {
    const user = userEvent.setup();
    const api = new FakeApi();
    render(<App apiClient={api} />);

    expect(await screen.findByRole("heading", { name: "还没有知识库" })).toBeInTheDocument();
    const input = screen.getByLabelText("知识库名称");
    expect(input).toHaveAttribute("required");
    const form = input.closest("form") as HTMLFormElement;
    expect(form.noValidate).toBe(true);

    await user.click(screen.getByRole("button", { name: "创建知识库" }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("请输入知识库名称");
    expect(input).toHaveAttribute("aria-invalid", "true");
    const desc = input.getAttribute("aria-describedby");
    expect(desc && document.getElementById(desc)).toBe(alert);
    expect(api.createCalls).toEqual([]);
  });

  it("资料上传与提问表单必填控件关联校验错误", async () => {
    const user = userEvent.setup();
    const api = new FakeApi();
    api.detail = emptyDetail("kb-1", "校验库");
    render(<App apiClient={api} />);
    expect(await screen.findByRole("heading", { name: "校验库" })).toBeInTheDocument();

    await user.click(screen.getByRole("link", { name: "资料" }));
    const fileInput = await screen.findByLabelText("选择资料文件");
    const uploadForm = fileInput.closest("form") as HTMLFormElement;
    expect(uploadForm.noValidate).toBe(true);
    expect(fileInput).toHaveAttribute("required");
    await user.click(screen.getByRole("button", { name: "上传资料" }));
    const uploadAlert = await screen.findByRole("alert");
    expect(uploadAlert).toHaveTextContent("请选择要导入的资料文件");
    expect(fileInput).toHaveAttribute("aria-invalid", "true");

    await user.click(screen.getByRole("link", { name: "问答" }));
    const questionInput = await screen.findByLabelText("问题");
    const queryForm = questionInput.closest("form") as HTMLFormElement;
    expect(queryForm.noValidate).toBe(true);
    expect(questionInput).toHaveAttribute("required");
    await user.click(screen.getByRole("button", { name: "提问" }));
    const queryAlert = await screen.findByRole("alert");
    expect(queryAlert).toHaveTextContent("请输入问题");
    expect(questionInput).toHaveAttribute("aria-invalid", "true");
    expect(queryAlert.id).toBeTruthy();
    expect(questionInput.getAttribute("aria-describedby")).toBe(queryAlert.id);
  });
});


describe("阶段二任务 2.4：App 候选拒绝集成与角色权限", () => {
  beforeEach(() => {
    window.history.replaceState(null, "", "/");
    window.sessionStorage.clear();
  });

  it("候选拒绝弹窗提交 revision 并同步刷新，拒绝后不再出现在全选范围", async () => {
    const user = userEvent.setup();
    const api = new FakeApi();
    api.detail = emptyDetail("kb-1", "拒绝集成库");
    api.detail.revision = 5;
    api.candidates = [
      { id: "cand-r1", kind: "entity", name: "待拒条目", status: "pending" },
      { id: "cand-k1", kind: "entity", name: "保留条目", status: "pending" },
    ];
    render(<App apiClient={api} />);

    await user.click(await screen.findByRole("link", { name: "候选审核" }));
    expect(await screen.findByText("待拒条目")).toBeInTheDocument();
    await user.click(screen.getAllByRole("button", { name: "拒绝" })[0]);
    await user.type(screen.getByLabelText("拒绝原因"), "与现有概念重复");
    await user.click(screen.getByRole("button", { name: "确认拒绝" }));

    await waitFor(() => expect(api.rejectCalls).toEqual([{ candidateId: "cand-r1", revision: 5, reason: "与现有概念重复" }]));
    await waitFor(() => expect(api.candidates[0].status).toBe("rejected"));
    expect((await screen.findAllByText("已拒绝")).length).toBeGreaterThan(0);
    await waitFor(() => expect((screen.getByRole("checkbox", { name: "全选待审核候选" }) as HTMLInputElement).checked).toBe(false));
  });
});
