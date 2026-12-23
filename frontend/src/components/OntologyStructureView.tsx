import type { OntologySchema } from "../types";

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

function relationGraph(schema: OntologySchema) {
  const columns = Math.max(1, Math.ceil(Math.sqrt(schema.types.length)));
  const nodeWidth = 132;
  const nodeHeight = 44;
  const gapX = 74;
  const gapY = 60;
  const contentWidth = 80 + columns * nodeWidth + (columns - 1) * gapX;
  const width = Math.max(contentWidth, 720);
  const horizontalOffset = (width - contentWidth) / 2;
  const positions = new Map(schema.types.map((type, index) => [type.id, {
    x: horizontalOffset + 40 + (index % columns) * (nodeWidth + gapX),
    y: 32 + Math.floor(index / columns) * (nodeHeight + gapY),
  }]));
  const rows = Math.ceil(schema.types.length / columns);
  return {
    positions,
    nodeWidth,
    nodeHeight,
    width,
    height: 70 + rows * nodeHeight + Math.max(0, rows - 1) * gapY,
  };
}

export function OntologyStructureView({ schema }: { schema: OntologySchema | null }) {
  const types = schema?.types ?? [];
  const relations = schema?.relations ?? [];

  return (
    <section className="ontology-structure" aria-label="本体结构展示">
      <div className="ontology-structure-heading">
        <div>
          <h3>{schema?.name || "本体结构"}</h3>
          <p className="muted">实体类型说明了知识的组成方式，关系连接不同类型的实体。</p>
        </div>
        <span className="badge">{types.length} 种实体类型 · {relations.length} 种关系</span>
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
            {relations.length ? (() => {
              const graph = relationGraph(schema);
              return (
                <div className="ontology-relation-graph">
                  <svg className="ontology-graph-canvas" role="img" aria-label="实体类型关系图" viewBox={"0 0 " + graph.width + " " + graph.height}>
                    <defs>
                      <marker id="ontology-graph-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
                        <path d="M0,0 L8,4 L0,8 z" />
                      </marker>
                    </defs>
                    {relations.map((relation) => {
                      const source = graph.positions.get(relation.source);
                      const target = graph.positions.get(relation.target);
                      if (!source || !target) return null;
                      const sx = source.x + graph.nodeWidth / 2;
                      const sy = source.y + graph.nodeHeight / 2;
                      const tx = target.x + graph.nodeWidth / 2;
                      const ty = target.y + graph.nodeHeight / 2;
                      const path = relation.source === relation.target
                        ? "M " + (sx + graph.nodeWidth / 2 - 4) + " " + sy + " C " + (sx + 84) + " " + (sy - 58) + ", " + (sx - 84) + " " + (sy - 58) + ", " + (sx - graph.nodeWidth / 2 + 4) + " " + sy
                        : "M " + sx + " " + sy + " L " + tx + " " + ty;
                      return (
                        <g key={relation.id} className="ontology-graph-edge">
                          <path d={path} markerEnd="url(#ontology-graph-arrow)" />
                          <text x={(sx + tx) / 2} y={(sy + ty) / 2 - 8} textAnchor="middle">{relation.name || relation.id} · {cardinalityLabel(relation.cardinality)}</text>
                        </g>
                      );
                    })}
                    {schema.types.map((type) => {
                      const point = graph.positions.get(type.id)!;
                      return (
                        <g key={type.id} className="ontology-graph-node" transform={"translate(" + point.x + " " + point.y + ")"}>
                          <rect width={graph.nodeWidth} height={graph.nodeHeight} rx="10" />
                          <text x={graph.nodeWidth / 2} y="20" textAnchor="middle">{type.name}</text>
                          <text className="ontology-graph-node-id" x={graph.nodeWidth / 2} y="35" textAnchor="middle">{type.id}</text>
                        </g>
                      );
                    })}
                  </svg>
                </div>
              );
            })() : <p className="ontology-structure-empty">当前本体没有关系定义。</p>}
          </section>
        </>
      )}
    </section>
  );
}
