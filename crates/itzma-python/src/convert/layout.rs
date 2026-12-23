//! Arrow out: one typed layout per namespace for every table the bridge
//! returns.

use std::sync::Arc;

use arrow_array::builder::{
    BooleanBuilder, Float32Builder, Float64Builder, ListBuilder, StringBuilder, StructBuilder,
    UInt32Builder,
};
use arrow_array::{ArrayRef, FixedSizeListArray, Float32Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Fields, Schema as ArrowSchema, SchemaRef};
use itzma_core::scan::{AttrColumns, Columns, ScanBatch};
use itzma_core::{AttrType, Hit, Matrix, Row, Schema, SparseVector};
use serde_json::Value;

/// Column names the layout itself uses; a field with one of them is renamed.
const BUILT_IN: [&str; 4] = ["id", "distance", "vector", "sparse"];

/// One declared attribute field and the Arrow column it becomes.
#[derive(Debug, Clone)]
struct AttrCol {
    field: String,
    name: String,
    ty: AttrType,
}

/// How a namespace's documents look as Arrow: built once per handle from its
/// schema, so every table the bridge returns has the same columns.
#[derive(Debug)]
pub(crate) struct ArrowLayout {
    dim: usize,
    /// `None` for a free-form namespace: one `attrs` column of JSON text.
    attrs: Vec<AttrCol>,
}

fn arrow_name(field: &str, schema: &Schema) -> String {
    let mut name = field.to_string();
    while BUILT_IN.contains(&name.as_str()) || (name != field && schema.attrs.get(&name).is_some())
    {
        name = format!("attr_{name}");
    }
    name
}

fn list_of(inner: DataType) -> DataType {
    DataType::List(Arc::new(Field::new_list_field(inner, true)))
}

fn sparse_entry() -> Fields {
    Fields::from(vec![
        Field::new("term", DataType::UInt32, false),
        Field::new("weight", DataType::Float32, false),
    ])
}

fn attr_type(ty: AttrType) -> DataType {
    match ty {
        AttrType::Bool => DataType::Boolean,
        AttrType::Number => DataType::Float64,
        AttrType::Text => DataType::Utf8,
        AttrType::TextSet => list_of(DataType::Utf8),
        AttrType::NumberSet => list_of(DataType::Float64),
        AttrType::GeoPoint => DataType::Struct(geo_fields()),
    }
}

/// A geo point as Arrow: a struct of two `float64`s, null when
/// the record has no location.
pub(crate) fn geo_fields() -> Fields {
    Fields::from(vec![
        Field::new("lat", DataType::Float64, false),
        Field::new("lon", DataType::Float64, false),
    ])
}

impl ArrowLayout {
    pub(crate) fn new(schema: &Schema) -> Self {
        let attrs = schema
            .attrs
            .fields()
            .map(|(field, ty)| AttrCol {
                field: field.to_string(),
                name: arrow_name(field, schema),
                ty,
            })
            .collect();
        Self {
            dim: schema.dim,
            attrs,
        }
    }

    /// The attribute columns `columns` asks for, in schema order.
    fn attr_cols(&self, columns: &Columns) -> Vec<&AttrCol> {
        match &columns.attrs {
            AttrColumns::All => self.attrs.iter().collect(),
            AttrColumns::Fields(fields) => self
                .attrs
                .iter()
                .filter(|c| fields.contains(&c.field))
                .collect(),
            _ => Vec::new(),
        }
    }

    /// The scan columns for Arrow column names (`None`: every column). `id`
    /// is always returned, so naming it changes nothing.
    pub(crate) fn columns(&self, names: Option<&[String]>) -> Result<Columns, String> {
        let Some(names) = names else {
            return Ok(Columns::default());
        };
        let mut columns = Columns::ids_only();
        let mut fields = Vec::new();
        for name in names {
            match name.as_str() {
                "id" => {}
                "vector" => columns = columns.vectors(true),
                "sparse" => columns = columns.sparse(true),
                other => match self.attrs.iter().find(|c| c.name == other) {
                    Some(c) => fields.push(c.field.clone()),
                    None => {
                        return Err(format!(
                            "unknown column {other:?}; the columns are {}",
                            self.names().join(", ")
                        ));
                    }
                },
            }
        }
        if !fields.is_empty() {
            columns = columns.attrs(AttrColumns::Fields(fields));
        }
        Ok(columns)
    }

    fn names(&self) -> Vec<String> {
        self.describe()
            .into_iter()
            .map(|(name, _, _)| name)
            .collect()
    }

    /// Every scan column: (Arrow name, field or `None`, type name or `None`).
    pub(crate) fn describe(&self) -> Vec<(String, Option<String>, Option<String>)> {
        let mut out = vec![
            ("id".to_string(), None, None),
            ("vector".to_string(), None, None),
        ];
        out.extend(self.attrs.iter().map(|c| {
            (
                c.name.clone(),
                Some(c.field.clone()),
                Some(c.ty.name().to_string()),
            )
        }));
        out.push(("sparse".to_string(), None, None));
        out
    }

    pub(crate) fn schema(&self, columns: &Columns, distance: bool) -> SchemaRef {
        let mut fields = vec![Field::new("id", DataType::Utf8, false)];
        if distance {
            fields.push(Field::new("distance", DataType::Float32, false));
        }
        if columns.vectors {
            fields.push(Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new_list_field(DataType::Float32, false)),
                    self.dim as i32,
                ),
                false,
            ));
        }
        for c in self.attr_cols(columns) {
            fields.push(Field::new(&c.name, attr_type(c.ty), true));
        }
        if columns.sparse {
            fields.push(Field::new(
                "sparse",
                list_of(DataType::Struct(sparse_entry())),
                true,
            ));
        }
        Arc::new(ArrowSchema::new(fields))
    }
}

fn field<'a>(attrs: Option<&'a Value>, key: &str) -> Option<&'a Value> {
    attrs.and_then(|a| a.get(key))
}

fn attr_array<'a>(ty: AttrType, values: impl Iterator<Item = Option<&'a Value>>) -> ArrayRef {
    match ty {
        AttrType::Bool => {
            let mut b = BooleanBuilder::new();
            values.for_each(|v| b.append_option(v.and_then(Value::as_bool)));
            Arc::new(b.finish())
        }
        AttrType::Number => {
            let mut b = Float64Builder::new();
            values
                .for_each(|v| b.append_option(v.filter(|v| v.is_number()).and_then(Value::as_f64)));
            Arc::new(b.finish())
        }
        AttrType::Text => {
            let mut b = StringBuilder::new();
            values.for_each(|v| b.append_option(v.and_then(Value::as_str)));
            Arc::new(b.finish())
        }
        AttrType::TextSet => {
            let mut b = ListBuilder::new(StringBuilder::new());
            for v in values {
                let items: Option<Vec<&str>> = v
                    .and_then(Value::as_array)
                    .and_then(|a| a.iter().map(Value::as_str).collect());
                match items {
                    Some(items) => {
                        items.iter().for_each(|s| b.values().append_value(s));
                        b.append(true);
                    }
                    None => b.append(false),
                }
            }
            Arc::new(b.finish())
        }
        AttrType::NumberSet => {
            let mut b = ListBuilder::new(Float64Builder::new());
            for v in values {
                let items: Option<Vec<f64>> = v.and_then(Value::as_array).and_then(|a| {
                    a.iter()
                        .map(|x| x.is_number().then(|| x.as_f64()).flatten())
                        .collect()
                });
                match items {
                    Some(items) => {
                        b.values().append_slice(&items);
                        b.append(true);
                    }
                    None => b.append(false),
                }
            }
            Arc::new(b.finish())
        }
        AttrType::GeoPoint => {
            let mut b = StructBuilder::new(
                geo_fields(),
                vec![
                    Box::new(Float64Builder::new()),
                    Box::new(Float64Builder::new()),
                ],
            );
            for v in values {
                let point = v
                    .and_then(Value::as_object)
                    .and_then(|p| Some((p.get("lat")?.as_f64()?, p.get("lon")?.as_f64()?)));
                let (lat, lon) = point.unwrap_or((0.0, 0.0));
                // The builder above is made with exactly these two field
                // builders, so both lookups find one.
                if let Some(f) = b.field_builder::<Float64Builder>(0) {
                    f.append_value(lat);
                }
                if let Some(f) = b.field_builder::<Float64Builder>(1) {
                    f.append_value(lon);
                }
                b.append(point.is_some());
            }
            Arc::new(b.finish())
        }
    }
}

fn sparse_array(rows: &[Option<Vec<(u32, f32)>>]) -> ArrayRef {
    let mut b = ListBuilder::new(StructBuilder::new(
        sparse_entry(),
        vec![
            Box::new(UInt32Builder::new()),
            Box::new(Float32Builder::new()),
        ],
    ));
    for row in rows {
        match row {
            Some(terms) => {
                for &(term, weight) in terms {
                    let s = b.values();
                    // The builder above is made with exactly these two field
                    // builders, so both lookups find one.
                    if let Some(t) = s.field_builder::<UInt32Builder>(0) {
                        t.append_value(term)
                    }
                    if let Some(w) = s.field_builder::<Float32Builder>(1) {
                        w.append_value(weight)
                    }
                    s.append(true);
                }
                b.append(true);
            }
            None => b.append(false),
        }
    }
    Arc::new(b.finish())
}

impl ArrowLayout {
    fn build(
        &self,
        ids: Vec<String>,
        distances: Option<Vec<f32>>,
        vectors: Option<Vec<f32>>,
        attrs: Option<Vec<Option<Value>>>,
        sparse: Option<Vec<Option<SparseVector>>>,
        columns: &Columns,
    ) -> Result<RecordBatch, String> {
        let rows = ids.len();
        let schema = self.schema(columns, distances.is_some());
        let mut arrays: Vec<ArrayRef> = vec![Arc::new(StringArray::from(ids))];
        if let Some(d) = distances {
            arrays.push(Arc::new(Float32Array::from(d)));
        }
        if columns.vectors {
            let values = vectors.ok_or("the scan returned no vectors")?;
            // `From<Vec<f32>>` wraps the vector's allocation: no copy.
            let values: ArrayRef = Arc::new(Float32Array::from(values));
            let item = Arc::new(Field::new_list_field(DataType::Float32, false));
            arrays.push(Arc::new(
                FixedSizeListArray::try_new(item, self.dim as i32, values, None)
                    .map_err(|e| e.to_string())?,
            ));
        }
        let none = vec![None; rows];
        let attrs = attrs.unwrap_or(none);
        for c in self.attr_cols(columns) {
            arrays.push(attr_array(
                c.ty,
                attrs.iter().map(|a| field(a.as_ref(), &c.field)),
            ));
        }
        if columns.sparse {
            arrays.push(sparse_array(&sparse.unwrap_or_else(|| vec![None; rows])));
        }
        RecordBatch::try_new(schema, arrays).map_err(|e| e.to_string())
    }

    pub(crate) fn scan_batch(
        &self,
        batch: ScanBatch,
        columns: &Columns,
    ) -> Result<RecordBatch, String> {
        self.build(
            batch.ids,
            None,
            batch.vectors.map(Matrix::into_values),
            batch.attrs,
            batch.sparse,
            columns,
        )
    }

    pub(crate) fn hits(&self, hits: &[Hit]) -> Result<RecordBatch, String> {
        let columns = Columns::ids_only().attrs(AttrColumns::All);
        self.build(
            hits.iter().map(|h| h.id.clone()).collect(),
            Some(hits.iter().map(|h| h.distance).collect()),
            None,
            Some(hits.iter().map(|h| h.attrs.clone()).collect()),
            None,
            &columns,
        )
    }

    /// The attributes a reranker asked for: `id` and one column per field,
    /// null where a candidate has none.
    pub(crate) fn attr_batch(
        &self,
        ids: Vec<String>,
        attrs: Vec<Option<Value>>,
        fields: &[String],
    ) -> Result<RecordBatch, String> {
        let columns = Columns::ids_only().attrs(AttrColumns::Fields(fields.to_vec()));
        self.build(ids, None, None, Some(attrs), None, &columns)
    }

    pub(crate) fn rows(&self, rows: &[Row]) -> Result<RecordBatch, String> {
        let columns = Columns::ids_only().attrs(AttrColumns::All);
        self.build(
            rows.iter().map(|r| r.id.clone()).collect(),
            None,
            None,
            Some(rows.iter().map(|r| r.attrs.clone()).collect()),
            None,
            &columns,
        )
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::Array;
    use arrow_array::cast::AsArray;
    use arrow_array::types::{Float32Type, Float64Type, UInt32Type};
    use arrow_schema::DataType;
    use itzma_core::scan::{AttrColumns, Columns, ScanOptions};
    use itzma_core::{AttrSchema, AttrType, Hit, Metric, Schema};
    use serde_json::{Value, json};

    use super::*;

    fn schema() -> Schema {
        Schema::new(2, Metric::L2).with_attrs(
            AttrSchema::new()
                .field("flag", AttrType::Bool)
                .field("year", AttrType::Number)
                .field("tag", AttrType::Text)
                .field("labels", AttrType::TextSet)
                .field("scores", AttrType::NumberSet),
        )
    }

    fn names(batch: &RecordBatch) -> Vec<String> {
        batch
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect()
    }

    /// `rows` documents with vectors `[2i, 2i + 1]`, the given attributes and
    /// no sparse vectors.
    fn scan(layout: &ArrowLayout, attrs: Vec<Option<Value>>, columns: &Columns) -> RecordBatch {
        let rows = attrs.len();
        let ids = (0..rows).map(|i| format!("d{i}")).collect();
        let vectors = (0..rows * 2).map(|i| i as f32).collect();
        layout
            .build(
                ids,
                None,
                Some(vectors),
                Some(attrs),
                Some(vec![None; rows]),
                columns,
            )
            .expect("batch")
    }

    #[test]
    fn columns_and_types() {
        let layout = ArrowLayout::new(&schema());
        let batch = scan(
            &layout,
            vec![Some(json!({"year": 2020}))],
            &Columns::default(),
        );
        assert_eq!(
            names(&batch),
            [
                "id", "vector", "flag", "labels", "scores", "tag", "year", "sparse"
            ]
        );
        let types: Vec<DataType> = batch
            .schema()
            .fields()
            .iter()
            .map(|f| f.data_type().clone())
            .collect();
        assert_eq!(types[0], DataType::Utf8);
        assert!(matches!(types[1], DataType::FixedSizeList(_, 2)));
        assert_eq!(types[2], DataType::Boolean);
        assert!(matches!(&types[3], DataType::List(f) if f.data_type() == &DataType::Utf8));
        assert!(matches!(&types[4], DataType::List(f) if f.data_type() == &DataType::Float64));
        assert_eq!(types[5], DataType::Utf8);
        assert_eq!(types[6], DataType::Float64);
        assert!(
            matches!(&types[7], DataType::List(f) if matches!(f.data_type(), DataType::Struct(_)))
        );
    }

    #[test]
    fn values_nulls_and_wrong_types() {
        let layout = ArrowLayout::new(&schema());
        let batch = scan(
            &layout,
            vec![
                Some(
                    json!({"flag": true, "year": 2020, "tag": "a", "labels": ["x", "y"], "scores": [1.5]}),
                ),
                Some(
                    json!({"flag": null, "year": "2020", "tag": 7, "labels": ["x", 3], "scores": "no"}),
                ),
                None,
            ],
            &Columns::default(),
        );
        let col = |n: &str| batch.column_by_name(n).expect(n).clone();
        assert!(col("flag").as_boolean().value(0));
        assert_eq!(col("year").as_primitive::<Float64Type>().value(0), 2020.0);
        assert_eq!(col("tag").as_string::<i32>().value(0), "a");
        let labels = col("labels");
        let first = labels.as_list::<i32>().value(0);
        assert_eq!(first.as_string::<i32>().value(1), "y");
        for name in ["flag", "year", "tag", "labels", "scores"] {
            assert!(col(name).is_null(1), "{name}: a wrong type is null");
            assert!(col(name).is_null(2), "{name}: no attributes is null");
        }
        assert!(col("sparse").is_null(0));
    }

    #[test]
    fn vectors_are_moved_not_copied() {
        let layout = ArrowLayout::new(&schema());
        let values = vec![1.0_f32, 2.0, 3.0, 4.0];
        let address = values.as_ptr();
        let columns = Columns::default().attrs(AttrColumns::None).sparse(false);
        let out = layout
            .build(
                vec!["a".into(), "b".into()],
                None,
                Some(values),
                None,
                None,
                &columns,
            )
            .expect("batch");
        let vectors = out.column_by_name("vector").expect("vector");
        let inner = vectors.as_fixed_size_list().values();
        assert_eq!(
            inner.as_primitive::<Float32Type>().values().as_ptr(),
            address
        );
    }

    #[test]
    fn collisions_are_prefixed() {
        let schema = Schema::new(2, Metric::L2).with_attrs(
            AttrSchema::new()
                .field("id", AttrType::Text)
                .field("attr_id", AttrType::Text)
                .field("vector", AttrType::Number),
        );
        let layout = ArrowLayout::new(&schema);
        let described: Vec<(String, Option<String>)> = layout
            .describe()
            .into_iter()
            .map(|(a, f, _)| (a, f))
            .collect();
        assert!(described.contains(&("attr_attr_id".into(), Some("id".into()))));
        assert!(described.contains(&("attr_id".into(), Some("attr_id".into()))));
        assert!(described.contains(&("attr_vector".into(), Some("vector".into()))));
        assert!(described.contains(&("id".into(), None)));
        let columns = layout
            .columns(Some(&["attr_attr_id".to_string()]))
            .expect("columns");
        assert_eq!(columns.attrs, AttrColumns::Fields(vec!["id".into()]));
    }

    #[test]
    fn columns_from_names() {
        let layout = ArrowLayout::new(&schema());
        assert_eq!(layout.columns(None).expect("all"), Columns::default());
        assert_eq!(layout.columns(Some(&[])).expect("ids"), Columns::ids_only());
        let some = layout
            .columns(Some(&["id".into(), "vector".into(), "year".into()]))
            .expect("some");
        assert!(some.vectors && !some.sparse);
        assert_eq!(some.attrs, AttrColumns::Fields(vec!["year".into()]));
        let err = layout
            .columns(Some(&["distance".into()]))
            .expect_err("not a scan column");
        assert!(err.contains("distance"), "{err}");
        let err = layout.columns(Some(&["nope".into()])).expect_err("unknown");
        assert!(err.contains("nope"), "{err}");
    }

    #[test]
    fn projection_shapes_the_batch() {
        let layout = ArrowLayout::new(&schema());
        let columns = layout.columns(Some(&["tag".into()])).expect("columns");
        let out = layout
            .build(
                vec!["a".into()],
                None,
                None,
                Some(vec![Some(json!({"tag": "x"}))]),
                None,
                &columns,
            )
            .expect("batch");
        assert_eq!(names(&out), ["id", "tag"]);
        assert_eq!(
            names(&RecordBatch::new_empty(layout.schema(&columns, false))),
            ["id", "tag"]
        );
    }

    #[test]
    fn hits_carry_distance_and_typed_attrs() {
        let layout = ArrowLayout::new(&schema());
        let hits = vec![Hit {
            id: "a".into(),
            distance: 0.5,
            attrs: Some(json!({"year": 1.0})),
        }];
        let out = layout.hits(&hits).expect("hits");
        assert_eq!(
            names(&out),
            ["id", "distance", "flag", "labels", "scores", "tag", "year"]
        );
        assert_eq!(out.column(1).as_primitive::<Float32Type>().value(0), 0.5);
    }

    #[test]
    fn a_reranker_gets_only_the_requested_attribute_columns() {
        let layout = ArrowLayout::new(&schema());
        let out = layout
            .attr_batch(
                vec!["a".into(), "b".into()],
                vec![Some(json!({"year": 2020.0, "tag": "x"})), None],
                &["year".to_string()],
            )
            .expect("attrs");
        assert_eq!(names(&out), ["id", "year"]);
        let year = out.column(1).as_primitive::<Float64Type>();
        assert_eq!(year.value(0), 2020.0);
        assert!(year.is_null(1));
    }

    #[test]
    fn a_scan_batch_keeps_its_matrix() {
        use futures::StreamExt;
        use itzma_core::{Document, Namespace};
        use object_store::memory::InMemory;

        let runtime = crate::runtime::current().expect("runtime");
        let batch = runtime.block_on(async {
            let ns = Namespace::create(Arc::new(InMemory::new()), "docs", schema())
                .await
                .expect("create");
            let docs = (0..3)
                .map(|i| Document {
                    id: format!("d{i}"),
                    vector: vec![i as f32, 1.0],
                    attrs: Some(json!({"year": 2020 + i})),
                    sparse: None,
                    payload: None,
                    named: Default::default(),
                })
                .collect();
            ns.upsert(docs).await.expect("upsert");
            let mut stream = ns.scan(ScanOptions::default()).expect("scan");
            stream.next().await.expect("a batch").expect("no error")
        });
        let address = batch.vectors.as_ref().expect("vectors").values().as_ptr();
        let layout = ArrowLayout::new(&schema());
        let out = layout
            .scan_batch(batch, &Columns::default())
            .expect("batch");
        let vectors = out.column_by_name("vector").expect("vector");
        let inner = vectors.as_fixed_size_list().values();
        assert_eq!(
            inner.as_primitive::<Float32Type>().values().as_ptr(),
            address
        );
        assert_eq!(inner.as_primitive::<Float32Type>().value(2), 1.0);
        let year = out.column_by_name("year").expect("year");
        assert_eq!(year.as_primitive::<Float64Type>().value(2), 2022.0);
    }

    #[test]
    fn sparse_vectors() {
        let layout = ArrowLayout::new(&schema());
        let columns = Columns::ids_only().sparse(true);
        let out = layout
            .build(
                vec!["a".into(), "b".into()],
                None,
                None,
                None,
                Some(vec![Some(vec![(7, 0.5)]), None]),
                &columns,
            )
            .expect("batch");
        let sparse = out
            .column_by_name("sparse")
            .expect("sparse")
            .as_list::<i32>()
            .clone();
        assert!(sparse.is_null(1));
        let first = sparse.value(0);
        let entry = first.as_struct();
        assert_eq!(entry.column(0).as_primitive::<UInt32Type>().value(0), 7);
        assert_eq!(entry.column(1).as_primitive::<Float32Type>().value(0), 0.5);
    }
}
