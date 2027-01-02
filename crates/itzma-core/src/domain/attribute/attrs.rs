//! Typed attributes. The declared types and the check a document's
//! `attrs` has to pass are values a document and its schema carry, so they
//! live with the document.

pub use crate::document::attrs::{
    AttrSchema, AttrType, MAX_ATTR_FIELDS, MAX_FIELD_NAME_LEN, MAX_SET_ELEMENTS,
};
