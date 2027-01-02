//! Opening a handle: its cache, fetch plan, key label and the rules a store must meet.

use super::*;

/// The cache tiers, or `None` when the caller asked for no cache.
pub(crate) fn cache_options(
    ram_bytes: Option<u64>,
    nvme_dir: Option<PathBuf>,
    nvme_bytes: Option<u64>,
) -> Result<Option<CacheOptions>, String> {
    let nvme = match (nvme_dir, nvme_bytes) {
        (Some(dir), Some(max_bytes)) => Some(NvmeOptions::new(dir, max_bytes)),
        (None, None) => None,
        _ => return Err("the NVMe cache needs both nvme_dir and nvme_bytes".into()),
    };
    if ram_bytes.is_none() && nvme.is_none() {
        return Ok(None);
    }
    let mut options = CacheOptions::default();
    options.ram_max_bytes = ram_bytes.unwrap_or(DEFAULT_RAM_MAX_BYTES);
    options.nvme = nvme;
    Ok(Some(options))
}

/// The fetch policy, or `None` when the caller set none of its
/// six fields — in which case `Namespace`'s own default (`object_store()`)
/// stands, so a caller that never heard of this setting is unaffected.
#[allow(clippy::too_many_arguments)]
pub(super) fn fetch_policy_options(
    min_gap: Option<u64>,
    max_gap: Option<u64>,
    gap_divisor: Option<u64>,
    split_above: Option<u64>,
    part_size: Option<u64>,
    align: Option<u64>,
) -> Option<FetchPolicy> {
    let any = min_gap.is_some()
        || max_gap.is_some()
        || gap_divisor.is_some()
        || split_above.is_some()
        || part_size.is_some()
        || align.is_some();
    if !any {
        return None;
    }
    // FetchPolicy is #[non_exhaustive]: no struct literal (even with every
    // field named, even `..base`) works outside itzma-core, so a tweak of
    // one field over the default goes through its setters instead.
    let mut policy = FetchPolicy::object_store();
    if let Some(v) = min_gap {
        policy = policy.min_gap(v);
    }
    if let Some(v) = max_gap {
        policy = policy.max_gap(v);
    }
    if let Some(v) = gap_divisor {
        policy = policy.gap_divisor(v);
    }
    if let Some(v) = split_above {
        policy = policy.split_above(v);
    }
    if let Some(v) = part_size {
        policy = policy.part_size(v);
    }
    if let Some(v) = align {
        policy = policy.align(v);
    }
    Some(policy)
}

/// Everything `create` and `open` need, gathered while the GIL is held.
pub(super) struct Opening {
    pub(super) store: Arc<dyn ObjectStore>,
    /// The store query reads go through: the query gate when the `Store` has
    /// one, else `store`.
    pub(super) query_store: Arc<dyn ObjectStore>,
    /// What the NVMe cache directory records as the store it serves.
    pub(super) cache_owner: String,
    pub(super) id: String,
    pub(super) schema: Option<Schema>,
    pub(super) read_budget: Option<u64>,
    pub(super) cache: Option<CacheOptions>,
    pub(super) fetch: Option<FetchPolicy>,
    pub(super) staleness: Option<Duration>,
}

impl Opening {
    pub(super) async fn run(self) -> PyResult<PyNamespace> {
        let ns = match self.schema {
            Some(schema) => Namespace::create(self.store.clone(), &self.id, schema).await,
            None => Namespace::open(self.store.clone(), &self.id).await,
        }
        .map_err(error::to_py)?;
        let ns = match self.read_budget {
            Some(bytes) => ns.with_read_budget(bytes),
            None => ns,
        };
        let ns = match self.fetch {
            Some(policy) => ns.with_fetch_policy(policy),
            None => ns,
        };
        let ns = match self.staleness {
            Some(max_age) => ns.with_staleness(max_age),
            None => ns,
        };
        let ns = match self.cache {
            Some(mut options) => {
                if let Some(nvme) = options.nvme.take() {
                    options.nvme = Some(nvme.owner(self.cache_owner));
                }
                let cached = CacheStore::new(self.query_store, options)
                    .map_err(|e| error::to_py(itzma_core::ItzmaError::Storage(e)))?;
                ns.with_cache(Arc::new(cached))
            }
            None => ns.with_cache(self.query_store),
        };
        Ok(PyNamespace::new(ns))
    }
}

/// The per-handle settings `create` and `open` share.
pub(super) struct Settings {
    pub(super) read_budget: Option<u64>,
    pub(super) cache_ram_bytes: Option<u64>,
    pub(super) cache_nvme_dir: Option<PathBuf>,
    pub(super) cache_nvme_bytes: Option<u64>,
    pub(super) fetch_min_gap: Option<u64>,
    pub(super) fetch_max_gap: Option<u64>,
    pub(super) fetch_gap_divisor: Option<u64>,
    pub(super) fetch_split_above: Option<u64>,
    pub(super) fetch_part_size: Option<u64>,
    pub(super) fetch_align: Option<u64>,
    pub(super) staleness_secs: Option<f64>,
}

/// A staleness bound in seconds as a `Duration`: finite and zero or more.
pub(super) fn staleness(secs: Option<f64>) -> Result<Option<Duration>, String> {
    secs.map(|s| {
        Duration::try_from_secs_f64(s).map_err(|_| {
            format!("staleness must be a finite number of seconds, zero or more, not {s}")
        })
    })
    .transpose()
}

pub(super) fn opening(
    store: &PyStore,
    id: String,
    schema: Option<Schema>,
    settings: Settings,
) -> PyResult<Opening> {
    let cache = cache_options(
        settings.cache_ram_bytes,
        settings.cache_nvme_dir,
        settings.cache_nvme_bytes,
    )
    .map_err(error::input)?;
    let staleness = staleness(settings.staleness_secs).map_err(error::input)?;
    let fetch = fetch_policy_options(
        settings.fetch_min_gap,
        settings.fetch_max_gap,
        settings.fetch_gap_divisor,
        settings.fetch_split_above,
        settings.fetch_part_size,
        settings.fetch_align,
    );
    Ok(Opening {
        store: store.handle()?,
        query_store: store.query_handle()?,
        cache_owner: store.cache_owner.clone(),
        id,
        schema,
        read_budget: settings.read_budget,
        cache,
        fetch,
        staleness,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staleness_cases() {
        assert_eq!(staleness(None), Ok(None));
        assert_eq!(staleness(Some(0.0)), Ok(Some(Duration::ZERO)));
        assert_eq!(staleness(Some(1.5)), Ok(Some(Duration::from_millis(1500))));
        for bad in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e30] {
            let err = staleness(Some(bad)).expect_err("refused");
            assert!(err.contains("staleness"), "{err}");
        }
    }

    #[test]
    fn cache_options_cases() {
        assert!(cache_options(None, None, None).expect("none").is_none());
        let ram = cache_options(Some(10), None, None)
            .expect("ram")
            .expect("some");
        assert_eq!(ram.ram_max_bytes, 10);
        assert!(ram.nvme.is_none());
        let nvme = cache_options(None, Some("/x".into()), Some(5))
            .expect("nvme")
            .expect("some");
        assert_eq!(nvme.ram_max_bytes, DEFAULT_RAM_MAX_BYTES);
        assert_eq!(nvme.nvme.expect("nvme").max_bytes, 5);
        assert!(cache_options(None, Some("/x".into()), None).is_err());
        assert!(cache_options(None, None, Some(5)).is_err());
    }
}
