import dagre from "@dagrejs/dagre";
import { memo, useId, useMemo } from "react";
import type { OntologyRelation, OntologySchema, OntologyType } from "../types";

function cardinalityLabel(value?: string): string {
  const labels: Record<string, string> = {
    "one-one": "一对一",
    "one-many": "一对多",
    "many-one": "多对一",
    "many-many": "多对多",
  };
  return value ? labels[value] ?? value : "多对多";
}

function valueLabel(value: unknown): string {
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  try {
    return JSON.stringify(value);
  } catch {
    return "";
  }
}

interface Point {
  x: number;
  y: number;
}

interface NodeLayout {
  x: number;
  y: number;
  width: number;
  height: number;
  nameLines: string[];
  idLines: string[];
}

interface EdgeLabelLayout {
  x: number;
  y: number;
  width: number;
  height: number;
  lines: string[];
}

interface EdgeLayout {
  id: string;
  path: string;
  label: EdgeLabelLayout;
}

interface RelationGraphLayout {
  nodes: Map<string, NodeLayout>;
  edges: EdgeLayout[];
  width: number;
  height: number;
}

const NODE_NAME_FONT_SIZE = 12;
const NODE_ID_FONT_SIZE = 11;
const NODE_NAME_LINE_HEIGHT = 16;
const NODE_ID_LINE_HEIGHT = 14;
const NODE_PADDING_X = 12;
const NODE_PADDING_Y = 9;
const NODE_LINE_GAP = 3;
const NODE_MIN_WIDTH = 112;
const NODE_MAX_TEXT_WIDTH = 176;

const EDGE_LABEL_FONT_SIZE = 12;
const EDGE_LABEL_LINE_HEIGHT = 16;
const EDGE_LABEL_PADDING_X = 7;
const EDGE_LABEL_PADDING_Y = 5;
const EDGE_LABEL_MAX_TEXT_WIDTH = 150;

const GRAPH_PADDING = 24;
const SELF_LOOP_BASE_REACH = 44;
const SELF_LOOP_STEP = 24;
const SELF_LOOP_LABEL_GAP = 14;
const SELF_LOOP_LABEL_SPACING = 10;

function charWidth(char: string, fontSize: number): number {
  const code = char.codePointAt(0) ?? 0;
  if (code >= 0x2e80) return fontSize;
  if (char === " ") return fontSize * 0.32;
  if ("ilI1.,:;'|!()[]{}".includes(char)) return fontSize * 0.34;
  if ("MW@#%&".includes(char)) return fontSize * 0.86;
  if (code >= 65 && code <= 90) return fontSize * 0.68;
  return fontSize * 0.56;
}

function textWidth(text: string, fontSize: number): number {
  let width = 0;
  for (const char of Array.from(text)) {
    width += charWidth(char, fontSize);
  }
  return width;
}

function wrapText(text: string, maxWidth: number, fontSize: number): string[] {
  const lines: string[] = [];
  for (const paragraph of String(text).split(/\r?\n/)) {
    if (!paragraph) {
      lines.push("");
      continue;
    }
    let line = "";
    let lineWidth = 0;
    for (const char of Array.from(paragraph)) {
      const width = charWidth(char, fontSize);
      if (line && lineWidth + width > maxWidth) {
        const lastSpace = line.lastIndexOf(" ");
        if (lastSpace > 0 && lastSpace < line.length - 1) {
          lines.push(line.slice(0, lastSpace).trimEnd());
          line = line.slice(lastSpace + 1) + char;
          lineWidth = textWidth(line, fontSize);
        } else if (char === " ") {
          continue;
        } else {
          lines.push(line.trimEnd());
          line = char;
          lineWidth = width;
        }
      } else {
        line += char;
        lineWidth += width;
      }
    }
    lines.push(line.trimEnd());
  }
  return lines.length ? lines : [""];
}

function layoutTypeNode(type: OntologyType) {
  const nameLines = wrapText(type.name || type.id, NODE_MAX_TEXT_WIDTH, NODE_NAME_FONT_SIZE);
  const idLines = wrapText(type.id, NODE_MAX_TEXT_WIDTH, NODE_ID_FONT_SIZE);
  const contentWidth = Math.max(
    ...nameLines.map((line) => textWidth(line, NODE_NAME_FONT_SIZE)),
    ...idLines.map((line) => textWidth(line, NODE_ID_FONT_SIZE)),
    0,
  );
  const width = Math.max(NODE_MIN_WIDTH, Math.ceil(contentWidth + NODE_PADDING_X * 2));
  const height = Math.ceil(
    NODE_PADDING_Y * 2 +
      nameLines.length * NODE_NAME_LINE_HEIGHT +
      NODE_LINE_GAP +
      idLines.length * NODE_ID_LINE_HEIGHT,
  );
  return { width, height, nameLines, idLines };
}

function layoutRelationLabel(relation: OntologyRelation) {
  const text = `${relation.name || relation.id} · ${cardinalityLabel(relation.cardinality)}`;
  const lines = wrapText(text, EDGE_LABEL_MAX_TEXT_WIDTH, EDGE_LABEL_FONT_SIZE);
  const contentWidth = Math.max(
    ...lines.map((line) => textWidth(line, EDGE_LABEL_FONT_SIZE)),
    0,
  );
  const width = Math.max(36, Math.ceil(contentWidth + EDGE_LABEL_PADDING_X * 2));
  const height = Math.ceil(lines.length * EDGE_LABEL_LINE_HEIGHT + EDGE_LABEL_PADDING_Y * 2);
  return { lines, width, height };
}

function formatNumber(value: number): string {
  return String(Math.round(value * 100) / 100);
}

function pathFromPoints(points: Point[]): string {
  if (points.length === 0) return "";
  if (points.length === 1) {
    return `M ${formatNumber(points[0].x)} ${formatNumber(points[0].y)}`;
  }
  if (points.length === 2) {
    return `M ${formatNumber(points[0].x)} ${formatNumber(points[0].y)} L ${formatNumber(points[1].x)} ${formatNumber(points[1].y)}`;
  }
  let path = `M ${formatNumber(points[0].x)} ${formatNumber(points[0].y)}`;
  for (let index = 0; index < points.length - 1; index += 1) {
    const p0 = points[index - 1] ?? points[index];
    const p1 = points[index];
    const p2 = points[index + 1];
    const p3 = points[index + 2] ?? points[index + 1];
    const cp1x = p1.x + (p2.x - p0.x) / 6;
    const cp1y = p1.y + (p2.y - p0.y) / 6;
    const cp2x = p2.x - (p3.x - p1.x) / 6;
    const cp2y = p2.y - (p3.y - p1.y) / 6;
    path += ` C ${formatNumber(cp1x)} ${formatNumber(cp1y)}, ${formatNumber(cp2x)} ${formatNumber(cp2y)}, ${formatNumber(p2.x)} ${formatNumber(p2.y)}`;
  }
  return path;
}

interface RawNode {
  cx: number;
  cy: number;
  width: number;
  height: number;
  nameLines: string[];
  idLines: string[];
}

interface RawEdge {
  id: string;
  points?: Point[];
  selfLoop?: { nodeId: string; reach: number };
  label: { lines: string[]; width: number; height: number };
  labelCenter: Point;
}

function relationGraph(schema: OntologySchema): RelationGraphLayout {
  const types = schema.types;
  const relations = schema.relations ?? [];
  const typeNodes = new Map(types.map((type) => [type.id, layoutTypeNode(type)]));

  const graph = new dagre.graphlib.Graph({ multigraph: true, directed: true });
  graph.setGraph({
    rankdir: "TB",
    nodesep: 64,
    edgesep: 32,
    ranksep: 96,
    marginx: 28,
    marginy: 28,
  });
  graph.setDefaultEdgeLabel(() => ({}));
  for (const type of types) {
    const node = typeNodes.get(type.id)!;
    graph.setNode(type.id, { width: node.width, height: node.height });
  }

  const pendingEdges: Array<{
    relation: OntologyRelation;
    key: string;
    label: { lines: string[]; width: number; height: number };
    selfLoop: boolean;
  }> = [];

  relations.forEach((relation, index) => {
    if (!typeNodes.has(relation.source) || !typeNodes.has(relation.target)) return;
    const label = layoutRelationLabel(relation);
    const key = `${relation.id || "relation"}-${index}`;
    const selfLoop = relation.source === relation.target;
    if (!selfLoop) {
      graph.setEdge(
        relation.source,
        relation.target,
        {
          width: label.width + 12,
          height: label.height + 10,
          labelpos: "c",
        },
        key,
      );
    }
    pendingEdges.push({ relation, key, label, selfLoop });
  });

  dagre.layout(graph);

  const rawNodes = new Map<string, RawNode>();
  for (const type of types) {
    const node = typeNodes.get(type.id)!;
    const placed = graph.node(type.id);
    rawNodes.set(type.id, {
      cx: placed?.x ?? 0,
      cy: placed?.y ?? 0,
      width: node.width,
      height: node.height,
      nameLines: node.nameLines,
      idLines: node.idLines,
    });
  }

  const rawEdges: RawEdge[] = [];
  const selfLoopsByNode = new Map<string, typeof pendingEdges>();
  for (const edge of pendingEdges) {
    if (!edge.selfLoop) continue;
    const group = selfLoopsByNode.get(edge.relation.source) ?? [];
    group.push(edge);
    selfLoopsByNode.set(edge.relation.source, group);
  }

  for (const edge of pendingEdges) {
    if (edge.selfLoop) continue;
    const sourceNode = rawNodes.get(edge.relation.source)!;
    const targetNode = rawNodes.get(edge.relation.target)!;
    const placedEdge = graph.edge(edge.relation.source, edge.relation.target, edge.key);
    const points: Point[] = placedEdge?.points?.length
      ? placedEdge.points.map((point: Point) => ({ x: point.x, y: point.y }))
      : [
          { x: sourceNode.cx, y: sourceNode.cy },
          { x: targetNode.cx, y: targetNode.cy },
        ];
    const labelCenter: Point =
      typeof placedEdge?.x === "number" && typeof placedEdge?.y === "number"
        ? { x: placedEdge.x, y: placedEdge.y }
        : {
            x: (points[0].x + points[points.length - 1].x) / 2,
            y: (points[0].y + points[points.length - 1].y) / 2,
          };
    rawEdges.push({
      id: edge.key,
      points,
      label: edge.label,
      labelCenter,
    });
  }

  for (const [nodeId, group] of selfLoopsByNode) {
    const node = rawNodes.get(nodeId)!;
    const maxReach = SELF_LOOP_BASE_REACH + (group.length - 1) * SELF_LOOP_STEP;
    const totalHeight =
      group.reduce((sum, edge) => sum + edge.label.height, 0) +
      (group.length - 1) * SELF_LOOP_LABEL_SPACING;
    let cursorY = node.cy - totalHeight / 2;
    group.forEach((edge, index) => {
      const reach = SELF_LOOP_BASE_REACH + index * SELF_LOOP_STEP;
      const labelCenter: Point = {
        x: node.cx + node.width / 2 + maxReach + SELF_LOOP_LABEL_GAP + edge.label.width / 2,
        y: cursorY + edge.label.height / 2,
      };
      cursorY += edge.label.height + SELF_LOOP_LABEL_SPACING;
      rawEdges.push({
        id: edge.key,
        selfLoop: { nodeId, reach },
        label: edge.label,
        labelCenter,
      });
    });
  }

  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;

  const includePoint = (x: number, y: number) => {
    minX = Math.min(minX, x);
    minY = Math.min(minY, y);
    maxX = Math.max(maxX, x);
    maxY = Math.max(maxY, y);
  };
  const includeBox = (cx: number, cy: number, width: number, height: number) => {
    includePoint(cx - width / 2, cy - height / 2);
    includePoint(cx + width / 2, cy + height / 2);
  };

  for (const node of rawNodes.values()) {
    includeBox(node.cx, node.cy, node.width, node.height);
  }
  for (const edge of rawEdges) {
    includeBox(edge.labelCenter.x, edge.labelCenter.y, edge.label.width, edge.label.height);
    if (edge.selfLoop) {
      const node = rawNodes.get(edge.selfLoop.nodeId)!;
      const halfWidth = node.width / 2;
      const halfHeight = node.height / 2;
      includePoint(node.cx + halfWidth + edge.selfLoop.reach, node.cy - halfHeight - 30);
      includePoint(node.cx + halfWidth + edge.selfLoop.reach, node.cy + halfHeight + 30);
      includePoint(node.cx - halfWidth, node.cy);
    } else {
      for (const point of edge.points ?? []) {
        includePoint(point.x, point.y);
      }
    }
  }

  if (!Number.isFinite(minX)) {
    minX = 0;
    minY = 0;
    maxX = 0;
    maxY = 0;
  }
  const offsetX = GRAPH_PADDING - minX;
  const offsetY = GRAPH_PADDING - minY;
  const width = Math.ceil(maxX - minX + GRAPH_PADDING * 2);
  const height = Math.ceil(maxY - minY + GRAPH_PADDING * 2);

  const nodes = new Map<string, NodeLayout>();
  for (const [id, node] of rawNodes) {
    nodes.set(id, {
      x: node.cx - node.width / 2 + offsetX,
      y: node.cy - node.height / 2 + offsetY,
      width: node.width,
      height: node.height,
      nameLines: node.nameLines,
      idLines: node.idLines,
    });
  }

  const edges: EdgeLayout[] = rawEdges.map((edge) => {
    const labelCenter = {
      x: edge.labelCenter.x + offsetX,
      y: edge.labelCenter.y + offsetY,
    };
    let path: string;
    if (edge.selfLoop) {
      const node = rawNodes.get(edge.selfLoop.nodeId)!;
      const cx = node.cx + offsetX;
      const cy = node.cy + offsetY;
      const halfWidth = node.width / 2;
      const halfHeight = node.height / 2;
      const startX = cx + halfWidth;
      const startY = cy - Math.min(halfHeight * 0.35, 12);
      const endY = cy + Math.min(halfHeight * 0.35, 12);
      const reach = edge.selfLoop.reach;
      path =
        `M ${formatNumber(startX)} ${formatNumber(startY)} ` +
        `C ${formatNumber(startX + reach)} ${formatNumber(cy - halfHeight - 30)}, ` +
        `${formatNumber(startX + reach)} ${formatNumber(cy + halfHeight + 30)}, ` +
        `${formatNumber(startX)} ${formatNumber(endY)}`;
    } else {
      const shiftedPoints = (edge.points ?? []).map((point) => ({
        x: point.x + offsetX,
        y: point.y + offsetY,
      }));
      path = pathFromPoints(shiftedPoints);
    }
    return {
      id: edge.id,
      path,
      label: {
        x: labelCenter.x - edge.label.width / 2,
        y: labelCenter.y - edge.label.height / 2,
        width: edge.label.width,
        height: edge.label.height,
        lines: edge.label.lines,
      },
    };
  });

  return { nodes, edges, width, height };
}

const NODE_NAME_BASELINE =
  NODE_PADDING_Y + (NODE_NAME_LINE_HEIGHT - NODE_NAME_FONT_SIZE) / 2 + NODE_NAME_FONT_SIZE * 0.8;
const EDGE_LABEL_BASELINE =
  EDGE_LABEL_PADDING_Y + (EDGE_LABEL_LINE_HEIGHT - EDGE_LABEL_FONT_SIZE) / 2 + EDGE_LABEL_FONT_SIZE * 0.8;

export const OntologyStructureView = memo(function OntologyStructureView({
  schema,
}: {
  schema: OntologySchema | null;
}) {
  const markerId = `arrow-${useId().replace(/:/g, "")}`;
  const types = schema?.types ?? [];
  const relations = schema?.relations ?? [];
  const graph = useMemo(() => (schema ? relationGraph(schema) : null), [schema]);

  return (
    <section className="ontology-structure" aria-label="本体结构展示">
      <div className="ontology-structure-heading">
        <div>
          <h3>{schema?.name || "本体结构"}</h3>
          <p className="muted">实体类型说明了知识的组成方式，关系连接不同类型的实体。</p>
        </div>
        <p className="muted">{types.length} 种实体类型 · {relations.length} 种关系</p>
      </div>

      {!schema || types.length === 0 ? (
        <p className="ontology-structure-empty">保存本体草稿后，这里会展示实体属性和关系。</p>
      ) : (
        <>
          <section className="ontology-structure-section" aria-labelledby="ontology-types-title">
            <div className="ontology-section-title">
              <h4 id="ontology-types-title">实体类型与属性</h4>
              <span>{types.length} 种类型</span>
            </div>
            <div className="ontology-entity-grid">
              {types.map((type) => (
                <article className="ontology-entity-card" key={type.id}>
                  <header>
                    <div>
                      <h5>{type.name}</h5>
                      <code>{type.id}</code>
                    </div>
                    <span>{type.properties?.length ?? 0} 个属性</span>
                  </header>
                  {type.properties?.length ? (
                    <ul className="ontology-property-list">
                      {type.properties.map((property) => (
                        <li key={property.id}>
                          <div className="ontology-property-heading">
                            <strong>{property.name || property.id}</strong>
                            <code>{property.id}</code>
                          </div>
                          <div className="ontology-property-details">
                            <span className="ontology-type-chip">{property.kind}</span>
                            {property.required ? <span>必填</span> : null}
                            {property.unique ? <span>唯一</span> : null}
                            {property.values?.length ? <span>选项：{property.values.join("、")}</span> : null}
                            {property.minimum !== undefined || property.maximum !== undefined ? (
                              <span>范围：{property.minimum ?? "不限"} 至 {property.maximum ?? "不限"}</span>
                            ) : null}
                            {property.default !== undefined ? <span>默认值：{valueLabel(property.default)}</span> : null}
                          </div>
                        </li>
                      ))}
                    </ul>
                  ) : <p className="ontology-entity-empty">暂无属性定义</p>}
                </article>
              ))}
            </div>
          </section>

          <section className="ontology-structure-section" aria-labelledby="ontology-relations-title">
            <div className="ontology-section-title">
              <h4 id="ontology-relations-title">关系图</h4>
              <span>{relations.length} 种关系</span>
            </div>
            {relations.length > 0 && graph ? (
                <div className="ontology-relation-graph">
                  <svg
                    className="ontology-graph-canvas"
                    role="img"
                    aria-label="实体类型关系图"
                    width={graph.width}
                    height={graph.height}
                    viewBox={"0 0 " + graph.width + " " + graph.height}
                  >
                    <defs>
                      <marker id={markerId} className="ontology-graph-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
                        <path d="M0,0 L8,4 L0,8 z" />
                      </marker>
                    </defs>
                    {graph.edges.map((edge) => (
                      <g key={edge.id} className="ontology-graph-edge">
                        <path d={edge.path} markerEnd={`url(#${markerId})`} />
                        <g className="ontology-graph-edge-label">
                          <rect
                            x={edge.label.x}
                            y={edge.label.y}
                            width={edge.label.width}
                            height={edge.label.height}
                            rx="5"
                          />
                          <text
                            x={edge.label.x + edge.label.width / 2}
                            y={edge.label.y + EDGE_LABEL_BASELINE}
                            textAnchor="middle"
                          >
                            {edge.label.lines.map((line, index) => (
                              <tspan
                                key={index}
                                x={edge.label.x + edge.label.width / 2}
                                y={edge.label.y + EDGE_LABEL_BASELINE + index * EDGE_LABEL_LINE_HEIGHT}
                              >
                                {line}
                              </tspan>
                            ))}
                          </text>
                        </g>
                      </g>
                    ))}
                    {types.map((type) => {
                      const node = graph.nodes.get(type.id);
                      if (!node) return null;
                      const idBaseline =
                        NODE_PADDING_Y +
                        node.nameLines.length * NODE_NAME_LINE_HEIGHT +
                        NODE_LINE_GAP +
                        (NODE_ID_LINE_HEIGHT - NODE_ID_FONT_SIZE) / 2 +
                        NODE_ID_FONT_SIZE * 0.8;
                      return (
                        <g
                          key={type.id}
                          className="ontology-graph-node"
                          transform={"translate(" + formatNumber(node.x) + " " + formatNumber(node.y) + ")"}
                        >
                          <rect width={node.width} height={node.height} rx="10" />
                          <text x={node.width / 2} y={NODE_NAME_BASELINE} textAnchor="middle">
                            {node.nameLines.map((line, index) => (
                              <tspan
                                key={index}
                                x={node.width / 2}
                                y={NODE_NAME_BASELINE + index * NODE_NAME_LINE_HEIGHT}
                              >
                                {line}
                              </tspan>
                            ))}
                          </text>
                          <text
                            className="ontology-graph-node-id"
                            x={node.width / 2}
                            y={idBaseline}
                            textAnchor="middle"
                          >
                            {node.idLines.map((line, index) => (
                              <tspan
                                key={index}
                                x={node.width / 2}
                                y={idBaseline + index * NODE_ID_LINE_HEIGHT}
                              >
                                {line}
                              </tspan>
                            ))}
                          </text>
                        </g>
                      );
                    })}
                  </svg>
                </div>
            ) : <p className="ontology-structure-empty">当前本体没有关系定义。</p>}
          </section>
        </>
      )}
    </section>
  );
});
