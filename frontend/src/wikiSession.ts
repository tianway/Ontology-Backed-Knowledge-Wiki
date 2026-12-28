import type { WikiEvidence, WikiPage } from "./types";

export interface WikiFormDraft {
  title: string;
  body: string;
  evidence: WikiEvidence[];
}

/** 跨 Tab / 跨知识库保留的 Wiki 未保存会话快照（由 App 按 kbId 持有，非响应式可变对象） */
export interface WikiSessionSnapshot {
  selectedId: string | null;
  currentRevision: number;
  /** 仅记录存在未保存修改的页面草稿，键为页面 id */
  forms: Record<string, WikiFormDraft>;
  /** 本地新建但尚未保存到服务端的页面 */
  extraPages: WikiPage[];
}

export function createWikiSessionSnapshot(revision = 0): WikiSessionSnapshot {
  return { selectedId: null, currentRevision: revision, forms: {}, extraPages: [] };
}
