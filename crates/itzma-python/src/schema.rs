//! Schemas across the boundary: Python passes names, the core wants types.

use std::collections::BTreeMap;

use itzma_core::{AttrSchema, AttrType, ChunkIds, Metric, Schema, VectorField};
use serde_json::Value;

/// A typed schema. `attrs` maps field names to the type names `schema.json`
/// uses (`bool`, `number`, `string`, `set<string>`, `set<number>`, `geo_point`), and
/// `indexed` names the fields that get an attribute index, each one in `attrs`, and
/// `chunks` is the core's JSON form of a [`ChunkIds`], which `create` validates.
pub(crate) fn from_args(
    dim: usize,
    metric: &str,
    attrs: &BTreeMap<String, String>,
    indexed: &[String],
    chunks: Option<&str>,
) -> Result<Schema, String> {
    if let Some(name) = indexed.iter().find(|name| !attrs.contains_key(*name)) {
        return Err(format!("indexed field {name:?} is not in attrs"));
    }
    let metric: Metric = serde_json::from_value(Value::String(metric.into()))
        .map_err(|_| format!("unknown metric {metric:?}: expected cosine, l2 or dot"))?;
    let mut fields = AttrSchema::new();
    for (name, ty) in attrs {
        let ty: AttrType = serde_json::from_value(Value::String(ty.clone())).map_err(|_| {
            format!(
                "attribute {name:?}: unknown type {ty:?}: expected bool, number, string, \
                 set<string>, set<number> or geo_point"
            )
        })?;
        fields = if indexed.contains(name) {
            fields.indexed_field(name.clone(), ty)
        } else {
            fields.field(name.clone(), ty)
        };
    }
    let schema = Schema::new(dim, metric).with_attrs(fields);
    match chunks {
        None => Ok(schema),
        Some(json) => serde_json::from_str::<ChunkIds>(json)
            .map(|ids| schema.with_chunks(ids))
            .map_err(|e| format!("chunk ids: {e}")),
    }
}

/// `schema` with the named vector fields `json` declares: an object
/// of field name to `{"dim": n, "metric": "l2"}`, which `create` validates.
pub(crate) fn with_vector_fields(schema: Schema, json: Option<&str>) -> Result<Schema, String> {
    let Some(json) = json else {
        return Ok(schema);
    };
    let fields: BTreeMap<String, VectorField> =
        serde_json::from_str(json).map_err(|e| format!("vector fields: {e}"))?;
    Ok(fields.into_iter().fold(schema, |schema, (name, field)| {
        schema.with_vector_field(name, field)
    }))
}

/// The schema as `schema.json` writes it. A free-form namespace (from before
/// typed attributes) has no `attrs` key.
pub(crate) fn to_json(schema: &Schema) -> String {
    serde_json::to_string(schema).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use itzma_core::{AttrType, Metric};

    use super::*;

    #[test]
    fn builds_a_typed_schema() {
        let attrs = BTreeMap::from([
            ("tag".to_string(), "string".to_string()),
            ("labels".to_string(), "set<string>".to_string()),
        ]);
        let schema = from_args(4, "cosine", &attrs, &[], None).expect("schema");
        assert_eq!(schema.dim, 4);
        assert_eq!(schema.metric, Metric::Cosine);
        assert_eq!(schema.attrs.get("tag"), Some(AttrType::Text));
        assert_eq!(schema.attrs.get("labels"), Some(AttrType::TextSet));
    }

    #[test]
    fn named_vector_fields_are_read_from_json_and_checked_by_create() {
        let base = from_args(2, "l2", &BTreeMap::new(), &[], None).expect("schema");
        let json = r#"{"title":{"dim":3,"metric":"cosine"},"body":{"dim":4,"metric":"l2"}}"#;
        let schema = with_vector_fields(base.clone(), Some(json)).expect("fields");
        assert_eq!(schema.vector_fields.len(), 2);
        assert_eq!(schema.vector_fields["title"].dim, 3);
        assert!(
            with_vector_fields(base.clone(), None)
                .expect("none")
                .vector_fields
                .is_empty()
        );
        assert!(with_vector_fields(base, Some(r#"{"t":{"dim":3}}"#)).is_err());
    }

    #[test]
    fn no_attrs_is_typed_and_empty() {
        let schema = from_args(2, "l2", &BTreeMap::new(), &[], None).expect("schema");
        let json: serde_json::Value = serde_json::from_str(&to_json(&schema)).expect("json");
        assert_eq!(json["attrs"], serde_json::json!({}));
    }

    #[test]
    fn refuses_unknown_names() {
        assert!(
            from_args(2, "euclid", &BTreeMap::new(), &[], None)
                .unwrap_err()
                .contains("euclid")
        );
        let attrs = BTreeMap::from([("x".to_string(), "int".to_string())]);
        assert!(
            from_args(2, "l2", &attrs, &[], None)
                .unwrap_err()
                .contains("\"x\"")
        );
    }

    #[test]
    fn indexed_fields_are_written_in_the_object_form() {
        let attrs = BTreeMap::from([
            ("sku".to_string(), "string".to_string()),
            ("note".to_string(), "string".to_string()),
        ]);
        let schema = from_args(2, "l2", &attrs, &["sku".to_string()], None).expect("schema");
        let json: serde_json::Value = serde_json::from_str(&to_json(&schema)).expect("json");
        assert_eq!(
            json["attrs"],
            serde_json::json!({"sku": {"type": "string", "indexed": true}, "note": "string"})
        );
    }

    #[test]
    fn an_indexed_field_must_be_declared() {
        let err = from_args(2, "l2", &BTreeMap::new(), &["nope".to_string()], None).unwrap_err();
        assert!(err.contains("\"nope\""), "{err}");
    }

    #[test]
    fn takes_chunk_ids_as_the_core_json() {
        let schema = from_args(
            2,
            "l2",
            &BTreeMap::new(),
            &[],
            Some(r##"{"separator":"#","width":4}"##),
        )
        .expect("schema");
        assert_eq!(schema.chunks, Some(itzma_core::ChunkIds::new('#', 4)));
        assert!(to_json(&schema).contains(r##""chunks":{"separator":"#","width":4}"##));
        let err = from_args(2, "l2", &BTreeMap::new(), &[], Some(r#"{"width":4}"#)).unwrap_err();
        assert!(err.starts_with("chunk ids: "), "{err}");
    }
}
