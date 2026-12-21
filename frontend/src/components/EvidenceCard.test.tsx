import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { EvidenceCard } from "./EvidenceCard";
import type { EvidenceItem } from "../types";

describe("EvidenceCard 引用展示", () => {
  it("展示人工编写 Wiki 引用的来源类型、章节与正文", () => {
    const evidence: EvidenceItem = {
      evidence_id: "E1",
      source_id: null,
      regulation_name: "示例人工概念",
      wiki_page: "concept-authored-demo",
      excerpt: null,
      retrieval_channel: "wiki_hybrid",
      metadata: {
        authored_wiki: true,
        wiki_context_only: true,
        wiki_section: "办理要点",
        wiki_context_text: "示例办理的窗口期为五个工作日，由人工在 Wiki 中记录。",
      },
    };

    render(<EvidenceCard evidence={evidence} index={0} />);

    expect(screen.getByTestId("authored-wiki-chip")).toHaveTextContent("人工编写的 Wiki 内容");
    expect(screen.getByText("Wiki 章节：")).toBeInTheDocument();
    expect(screen.getByText("办理要点")).toBeInTheDocument();
    expect(screen.getByTestId("authored-wiki-content")).toHaveTextContent(
      "示例办理的窗口期为五个工作日，由人工在 Wiki 中记录。",
    );
    expect(screen.queryByText("该引用未返回原文摘录。")).not.toBeInTheDocument();
  });

  it("编译器生成的 Wiki 上下文不会被标注为人工编写内容", () => {
    const evidence: EvidenceItem = {
      evidence_id: "E2",
      source_id: null,
      regulation_name: "示例生成概念",
      wiki_page: "concept-generated-demo",
      excerpt: null,
      retrieval_channel: "wiki_hybrid",
      metadata: {
        wiki_context_only: true,
        wiki_context_text: "编译器生成的检索上下文。",
      },
    };

    render(<EvidenceCard evidence={evidence} index={1} />);

    expect(screen.queryByTestId("authored-wiki-chip")).not.toBeInTheDocument();
    expect(screen.queryByText("人工编写的 Wiki 内容")).not.toBeInTheDocument();
    // 生成上下文不作为引用正文展示，也不带人工编写标签
    expect(screen.queryByTestId("authored-wiki-content")).not.toBeInTheDocument();
    expect(screen.queryByText("编译器生成的检索上下文。")).not.toBeInTheDocument();
    expect(screen.getByText("该引用未返回原文摘录。")).toBeInTheDocument();
  });

  it("原始来源引用不显示人工编写标签", () => {
    const evidence: EvidenceItem = {
      evidence_id: "E3",
      source_id: "src-new",
      regulation_name: "示例现行条例",
      provision_number: "第一条",
      official_url: "https://example.invalid/sources/src-new",
      excerpt: "示例申请应当在十个工作日内提出。",
      location_text: "第一条",
      wiki_page: "sources/src-new",
      retrieval_channel: "provision_lookup",
    };

    render(<EvidenceCard evidence={evidence} index={2} />);

    expect(screen.queryByTestId("authored-wiki-chip")).not.toBeInTheDocument();
    expect(screen.getByText("示例申请应当在十个工作日内提出。")).toBeInTheDocument();
  });
});
