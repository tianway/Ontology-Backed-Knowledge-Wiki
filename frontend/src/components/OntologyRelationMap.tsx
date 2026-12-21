import dagre from "@dagrejs/dagre";
import { useId, useMemo, useState } from "react";
import type { OntologyCoreRelation, OntologyEntityTypeDefinition, OntologyRelationDefinition } from "../types";
import { CORE_ENTITY_LABELS, CORE_RELATION_LABELS } from "./ontologyLabels";

type Relation = OntologyCoreRelation | OntologyRelationDefinition;
type Point = { x: number; y: number };
type GraphEdge = {
  key: string;
  source: string;
  target: string;
  relations: Array<{ key: string; label: string; relation: Relation }>;
  summary: string;
  summaryWidth: number;
};
type PositionedEdge = GraphEdge & { points: Point[]; path: string; label: Point };
type GraphLayout = {
  width: number;
  height: number;
  nodes: Map<string, Point>;
  edges: PositionedEdge[];
};

interface OntologyRelationMapProps {
  coreRelations: OntologyCoreRelation[];
  relations: OntologyRelationDefinition[];
  entityTypes: OntologyEntityTypeDefinition[];
}

const CORE_OVERVIEW_RELATIONS = new Set([
  "DOCUMENTS",
  "HAS_PROVISION",
  "DEFINES",
  "GOVERNS",
  "REQUIRES",
  "APPLIES_IN",
  "SCENARIO_USES_PROCEDURE",
  "SUPPORTED_BY",
]);

function entityLabel(name: string, labels: Map<string, string>) {
  return labels.get(name) ?? name;
}

function relationLabel(relation: Relation, isCore: boolean) {
  return isCore
    ? CORE_RELATION_LABELS[relation.name] ?? relation.name
    : (relation as OntologyRelationDefinition).label || relation.name;
}

function nodeWidth(label: string) {
  return Math.max(94, Math.min(168, 36 + [...label].length * 15));
}

function buildEdges(relations: Relation[], isCore: boolean, view: string): GraphEdge[] {
  const grouped = new Map<string, GraphEdge>();
  relations.forEach((relation, index) => {
    const key = relation.subject_type + "::" + relation.object_type;
    const edge = grouped.get(key) ?? {
      key,
      source: relation.subject_type,
      target: relation.object_type,
      relations: [],
      summary: "",
      summaryWidth: 0,
    };
    edge.relations.push({
      key: view + ":" + relation.name + ":" + index,
      label: relationLabel(relation, isCore),
      relation,
    });
    edge.summary = edge.relations.length === 1
      ? edge.relations[0].label
      : edge.relations.length + " 条关系";
    edge.summaryWidth = Math.max(72, [...edge.summary].length * 12 + 22);
    grouped.set(key, edge);
  });
  return [...grouped.values()];
}

function calculateLayout(
  nodeNames: string[],
  edges: GraphEdge[],
  labels: Map<string, string>,
): GraphLayout {
  const graph = new dagre.graphlib.Graph({ multigraph: true }).setDefaultEdgeLabel(() => ({}));
  graph.setGraph({
    rankdir: "LR",
    ranker: "network-simplex",
    acyclicer: "greedy",
    ranksep: 130,
    nodesep: 72,
    edgesep: 26,
    marginx: 54,
    marginy: 88,
  });
  nodeNames.forEach((name) => {
    graph.setNode(name, { width: nodeWidth(entityLabel(name, labels)), height: 48 });
  });
  edges.filter((edge) => edge.source !== edge.target).forEach((edge) => {
    graph.setEdge(
      { v: edge.source, w: edge.target, name: edge.key },
      { width: edge.summaryWidth, height: 28, label: edge.summary },
    );
  });
  dagre.layout(graph);

  const nodes = new Map<string, Point>();
  nodeNames.forEach((name) => {
    const node = graph.node(name);
    nodes.set(name, { x: node.x, y: node.y });
  });
  const positionedEdges = edges.map((edge) => {
    if (edge.source === edge.target) {
      const node = nodes.get(edge.source)!;
      const width = nodeWidth(entityLabel(edge.source, labels));
      const anchorX = node.x + width / 2 - 4;
      const path = "M " + (anchorX - 18) + " " + (node.y - 20)
        + " C " + (anchorX - 38) + " " + (node.y - 78)
        + ", " + (anchorX + 42) + " " + (node.y - 78)
        + ", " + (anchorX + 18) + " " + (node.y - 20);
      return {
        ...edge,
        points: [],
        path,
        label: { x: node.x, y: node.y - 82 },
      };
    }
    const layoutEdge = graph.edge({ v: edge.source, w: edge.target, name: edge.key });
    return {
      ...edge,
      points: layoutEdge.points ?? [],
      path: pathFromPoints(layoutEdge.points ?? []),
      label: { x: layoutEdge.x, y: layoutEdge.y },
    };
  });
  const dimensions = graph.graph();
  return {
    width: Math.max(dimensions.width ?? 0, 720),
    height: Math.max(dimensions.height ?? 0, 420),
    nodes,
    edges: positionedEdges,
  };
}

function pathFromPoints(points: Point[]) {
  return points
    .map((point, index) => (index === 0 ? "M " : "L ") + point.x + " " + point.y)
    .join(" ");
}

export function OntologyRelationMap({ coreRelations, relations, entityTypes }: OntologyRelationMapProps) {
  const markerId = "ontology-arrow-" + useId().replace(/:/g, "");
  const [view, setView] = useState<"core" | "scenario">("core");
  const [graphMode, setGraphMode] = useState<"overview" | "all">("overview");
  const [sourceFilter, setSourceFilter] = useState("");
  const [selectedEdgeKey, setSelectedEdgeKey] = useState<string | null>(null);
  const [selectedRelationKey, setSelectedRelationKey] = useState<string | null>(null);
  const [hoveredEdgeKey, setHoveredEdgeKey] = useState<string | null>(null);
  const labels = useMemo(() => {
    const next = new Map(Object.entries(CORE_ENTITY_LABELS));
    entityTypes.forEach((entity) => next.set(entity.name, entity.label || entity.name));
    return next;
  }, [entityTypes]);
  const activeRelations: Relation[] = view === "core" ? coreRelations : relations;
  const overviewRelations = useMemo(
    () => activeRelations.filter((relation) => CORE_OVERVIEW_RELATIONS.has(relation.name)),
    [activeRelations],
  );
  const displayedRelations = view === "core" && graphMode === "overview"
    ? overviewRelations
    : activeRelations;
  const sourceTypes = [...new Set(activeRelations.map((relation) => relation.subject_type))];
  const edges = useMemo(
    () => buildEdges(displayedRelations, view === "core", view)
      .filter((edge) => !sourceFilter || edge.source === sourceFilter),
    [displayedRelations, sourceFilter, view],
  );
  const nodeNames = sourceFilter
    ? [...new Set(edges.flatMap((edge) => [edge.source, edge.target]))]
    : view === "core"
      ? Object.keys(CORE_ENTITY_LABELS)
      : [...new Set(edges.flatMap((edge) => [edge.source, edge.target]))];
  const layout = useMemo(
    () => calculateLayout(nodeNames, edges, labels),
    [edges, labels, nodeNames.join("|")],
  );
  const visibleRelationCount = edges.reduce((total, edge) => total + edge.relations.length, 0);
  const selectedEdge = layout.edges.find((edge) => edge.key === selectedEdgeKey);
  const selectedRelation = selectedEdge?.relations.find((item) => item.key === selectedRelationKey);

  function switchView(nextView: "core" | "scenario") {
    setView(nextView);
    setGraphMode("overview");
    setSourceFilter("");
    setSelectedEdgeKey(null);
    setSelectedRelationKey(null);
  }

  function selectEdge(edge: GraphEdge) {
    setSelectedEdgeKey(edge.key);
    setSelectedRelationKey(edge.relations[0]?.key ?? null);
  }

  return (
    <section className="ontology-relation-map" aria-label="关系图">
      <div className="ontology-relation-map-toolbar">
        <div className="ontology-relation-map-tabs" role="group" aria-label="关系范围">
          <button
            type="button"
            className={view === "core" ? "ontology-relation-tab is-active" : "ontology-relation-tab"}
            aria-pressed={view === "core"}
            onClick={() => switchView("core")}
          >核心关系 <span>{coreRelations.length}</span></button>
          <button
            type="button"
            className={view === "scenario" ? "ontology-relation-tab is-active" : "ontology-relation-tab"}
            aria-pressed={view === "scenario"}
            onClick={() => switchView("scenario")}
          >场景关系 <span>{relations.length}</span></button>
        </div>
        {view === "core" && (
          <div className="ontology-relation-map-tabs ontology-relation-map-detail-tabs" role="group" aria-label="核心图谱显示范围">
            <button
              type="button"
              className={graphMode === "overview" ? "ontology-relation-tab is-active" : "ontology-relation-tab"}
              aria-pressed={graphMode === "overview"}
              onClick={() => { setGraphMode("overview"); setSelectedEdgeKey(null); }}
            >结构总览 <span>{overviewRelations.length}</span></button>
            <button
              type="button"
              className={graphMode === "all" ? "ontology-relation-tab is-active" : "ontology-relation-tab"}
              aria-pressed={graphMode === "all"}
              onClick={() => { setGraphMode("all"); setSelectedEdgeKey(null); }}
            >全部关系 <span>{coreRelations.length}</span></button>
          </div>
        )}
        <label className="ontology-relation-filter">
          <span>起点实体</span>
          <select value={sourceFilter} onChange={(event) => setSourceFilter(event.target.value)}>
            <option value="">全部实体</option>
            {sourceTypes.map((typeName) => (
              <option key={typeName} value={typeName}>{entityLabel(typeName, labels)}</option>
            ))}
          </select>
        </label>
      </div>

      <div className="ontology-relation-map-caption">
        <span className="ontology-relation-legend-dot" />实体类型
        <span className="ontology-relation-legend-line" />关系方向
        <span className="ontology-relation-map-hint">
          当前显示 {visibleRelationCount} / {activeRelations.length} 条关系，选择连线查看说明
        </span>
      </div>

      {layout.edges.length > 0 ? (
        <div className="ontology-relation-graph-scroll">
          <svg
            className="ontology-relation-graph"
            viewBox={"0 0 " + layout.width + " " + layout.height}
            style={{ aspectRatio: layout.width + " / " + layout.height }}
            role="group"
            aria-label={(view === "core" ? "核心关系" : "场景关系") + "有向关系图"}
          >
            <defs>
              <marker id={markerId} markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
                <path d="M 0 0 L 8 4 L 0 8 z" />
              </marker>
            </defs>
            {layout.edges.map((edge) => {
              const isSelected = edge.key === selectedEdgeKey;
              const isEmphasized = isSelected || edge.key === hoveredEdgeKey;
              const edgeLabel = edge.relations.map((item) => item.label).join("、");
              return (
                <g
                  className={isSelected ? "ontology-graph-edge is-selected" : "ontology-graph-edge"}
                  key={edge.key}
                  role="button"
                  tabIndex={0}
                  aria-label={entityLabel(edge.source, labels) + " 指向 " + entityLabel(edge.target, labels) + "，" + edgeLabel}
                  aria-pressed={isSelected}
                  onClick={() => selectEdge(edge)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" || event.key === " ") {
                      event.preventDefault();
                      selectEdge(edge);
                    }
                  }}
                  onMouseEnter={() => setHoveredEdgeKey(edge.key)}
                  onMouseLeave={() => setHoveredEdgeKey(null)}
                  onFocus={() => setHoveredEdgeKey(edge.key)}
                  onBlur={() => setHoveredEdgeKey(null)}
                >
                  <title>{edgeLabel}</title>
                  <path className="ontology-graph-edge-hit" d={edge.path} />
                  <path
                    className="ontology-graph-edge-line"
                    d={edge.path}
                    markerEnd={"url(#" + markerId + ")"}
                  />
                  {edge.source !== edge.target && (
                    <g className={isEmphasized ? "ontology-graph-edge-label is-emphasized" : "ontology-graph-edge-label"}>
                      <rect
                        x={edge.label.x - edge.summaryWidth / 2}
                        y={edge.label.y - 14}
                        width={edge.summaryWidth}
                        height="28"
                        rx="14"
                      />
                      <text x={edge.label.x} y={edge.label.y + 4}>{edge.summary}</text>
                    </g>
                  )}
                </g>
              );
            })}
            {nodeNames.map((name) => {
              const point = layout.nodes.get(name)!;
              const label = entityLabel(name, labels);
              const width = nodeWidth(label);
              return (
                <g className="ontology-graph-node" key={name} transform={"translate(" + point.x + ", " + point.y + ")"}>
                  <rect x={-width / 2} y="-24" width={width} height="48" rx="12" />
                  <text y="5">{label}</text>
                </g>
              );
            })}
          </svg>
        </div>
      ) : (
        <p className="muted-note ontology-relation-empty">当前范围没有可显示的关系。</p>
      )}

      {selectedEdge && (
        <aside className="ontology-relation-detail" aria-live="polite">
          <div className="ontology-relation-detail-route">
            <span>{entityLabel(selectedEdge.source, labels)}</span>
            <strong>关系</strong>
            <span>{entityLabel(selectedEdge.target, labels)}</span>
          </div>
          <div className="ontology-relation-detail-list">
            {selectedEdge.relations.map((item) => (
              <button
                className={item.key === selectedRelationKey ? "ontology-relation-chip is-selected" : "ontology-relation-chip"}
                key={item.key}
                type="button"
                aria-pressed={item.key === selectedRelationKey}
                onClick={() => setSelectedRelationKey(item.key)}
              >{item.label}</button>
            ))}
          </div>
          {selectedRelation?.relation.description && <p>{selectedRelation.relation.description}</p>}
          {selectedRelation && <code>{selectedRelation.relation.name}</code>}
        </aside>
      )}
    </section>
  );
}
