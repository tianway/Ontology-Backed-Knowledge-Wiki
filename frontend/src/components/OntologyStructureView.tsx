import type { OntologyRelation, OntologySchema } from "../types";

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

function endpointName(schema: OntologySchema, typeId: string): string {
  return schema.types.find((type) => type.id === typeId)?.name ?? typeId;
}

function RelationRow({ relation, schema }: { relation: OntologyRelation; schema: OntologySchema }) {
  return (
    <li className="ontology-relation-row">
      <span className="ontology-type-node">{endpointName(schema, relation.source)}</span>
      <span className="ontology-relation-edge" aria-label={"关系 " + (relation.name || relation.id)}>
        <span>{relation.name || relation.id}</span>
        <span aria-hidden="true">→</span>
      </span>
      <span className="ontology-type-node">{endpointName(schema, relation.target)}</span>
      <span className="ontology-type-chip">{cardinalityLabel(relation.cardinality)}</span>
    </li>
  );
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
            {relations.length ? (
              <ul className="ontology-relation-map" aria-label="实体类型关系图">
                {relations.map((relation) => <RelationRow key={relation.id} relation={relation} schema={schema} />)}
              </ul>
            ) : <p className="ontology-structure-empty">当前本体没有关系定义。</p>}
          </section>
        </>
      )}
    </section>
  );
}
