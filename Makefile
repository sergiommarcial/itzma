.DEFAULT_GOAL := help

# Version floor this repo assumes, read from the workspace's rust-version so
# Cargo.toml stays the single source of truth.
RUST_MIN := $(shell sed -n 's/^rust-version = "\(.*\)"/\1/p' Cargo.toml)

# Where compose.yaml publishes its MinIO container.
S3_ENDPOINT := http://127.0.0.1:9000
# storage-testbench (compose profile gcs): the JSON API and the gRPC server.
GCS_ENDPOINT := http://127.0.0.1:9100
GCS_CONTROL_ENDPOINT := http://127.0.0.1:9101
# Azurite (compose profile azure): the development account's blob endpoint.
AZURE_ENDPOINT := http://127.0.0.1:10000/devstoreaccount1

# Cleanup options (scripts/cleanup.sh): DRY=1 only reports, CONFIRM=1 allows the
# shared caches, EVERYTHING=1 adds them to clean-all, WITH_MINIO=1 also removes
# the minio image that another project shares.
DRY ?= 0
CONFIRM ?= 0
EVERYTHING ?= 0
WITH_MINIO ?= 0
CLEANUP_ENV = DRY=$(DRY) CONFIRM=$(CONFIRM) EVERYTHING=$(EVERYTHING) WITH_MINIO=$(WITH_MINIO)

# The Python package and its virtualenv (uv).
PY_DIR := py-itzma
PY_VENV_PYTHON := $(CURDIR)/$(PY_DIR)/.venv/bin/python
# The itzma-python test binary links libpython; the loader has to find it.
PY_LIBDIR = $(shell $(PY_VENV_PYTHON) -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')
# PyO3 detects the interpreter again only when PYO3_PYTHON changes. The venv
# path never does, so a cached target/ can keep a libpython directory from
# another Python. The real path carries the version, and a new one rebuilds.
# A test that starts an embedded interpreter finds its standard library from
# the program name, which a test binary does not have. Name the prefix.
PY_HOME = $(shell $(PY_VENV_PYTHON) -c 'import sys; print(sys.base_prefix)')
PY_BASE_PYTHON = $(shell $(PY_VENV_PYTHON) -c 'import os, sys; print(os.path.realpath(sys.executable))')

.PHONY: help check-tools check-cargo check-cargo-deny check-cargo-machete check-docker check-uv \
	install install-tools \
	build build-release \
	test test-fast test-gated test-msrv test-s3 s3-up s3-down test-aws test-gcs gcs-up gcs-down test-azure azure-up azure-down bench \
	lint lint-latest fmt-check clippy doc deny machete \
	format doc-open \
	py-env py-dev py-rust py-rust-one py-lint py-format py-test py \
	release-test demo-results synthetic package \
	ci clean clean-all clean-repo clean-docker clean-session clean-caches clean-check context-graph boundaries boundaries-update boundaries-rename diagrams-check patterns

##@ General

help: ## Show this help
	@awk 'BEGIN {FS = ":.*##"; printf "\nitzma — available targets\n\nUsage:\n  make \033[36m<target>\033[0m\n"} /^[a-zA-Z_0-9-]+:.*##/ { printf "  \033[36m%-24s\033[0m %s\n", $$1, $$2 } /^##@/ { printf "\n\033[1m%s\033[0m\n", substr($$0, 5) }' $(MAKEFILE_LIST)
	@echo ""

##@ Environment checks

check-tools: check-cargo check-cargo-deny check-cargo-machete ## Verify cargo (with rustfmt and clippy), cargo-deny and cargo-machete are installed

check-cargo: ## Verify cargo is installed and rustc meets the rust-version in Cargo.toml
	@command -v cargo >/dev/null 2>&1 || { echo "cargo not found — install: https://rustup.rs"; exit 1; }
	@[ -n "$(RUST_MIN)" ] || { echo "could not read rust-version from Cargo.toml"; exit 1; }
	@printf '%s\n%s\n' "$(RUST_MIN)" "$$(rustc --version | cut -d' ' -f2)" | sort -V -C \
		|| { echo "$$(rustc --version) found, need >=$(RUST_MIN) (rust-version in Cargo.toml)"; exit 1; }
	@cargo fmt --version >/dev/null 2>&1 || { echo "rustfmt not found — run: rustup component add rustfmt"; exit 1; }
	@cargo clippy --version >/dev/null 2>&1 || { echo "clippy not found — run: rustup component add clippy"; exit 1; }
	@echo "cargo: OK ($$(rustc --version))"

check-cargo-deny: ## Verify cargo-deny is installed
	@cargo deny --version >/dev/null 2>&1 || { echo "cargo-deny not found — run: make install-tools"; exit 1; }
	@echo "cargo-deny: OK ($$(cargo deny --version))"

check-cargo-machete: ## Verify cargo-machete is installed
	@cargo machete --version >/dev/null 2>&1 || { echo "cargo-machete not found — run: make install-tools"; exit 1; }
	@echo "cargo-machete: OK ($$(cargo machete --version))"

check-docker: ## Verify docker and docker compose are installed and the daemon is running
	@command -v docker >/dev/null 2>&1 || { echo "docker not found — install: https://docs.docker.com/get-docker/"; exit 1; }
	@docker compose version >/dev/null 2>&1 || { echo "docker compose not found"; exit 1; }
	@docker info >/dev/null 2>&1 || { echo "docker daemon is not running"; exit 1; }
	@echo "docker: OK ($$(docker --version))"

check-uv: ## Verify uv is installed (the Python targets use it)
	@command -v uv >/dev/null 2>&1 || { echo "uv not found — install: https://docs.astral.sh/uv/"; exit 1; }
	@echo "uv: OK ($$(uv --version))"

##@ Setup

install: check-cargo ## Fetch the locked dependencies (after verifying the toolchain)
	cargo fetch --locked

install-tools: check-cargo ## Install the dev tools that lint needs: cargo-deny and cargo-machete
	cargo install cargo-deny cargo-machete --locked

##@ Build

build: check-cargo ## Build the workspace (debug)
	cargo build --locked

build-release: check-cargo ## Build the workspace (release)
	cargo build --release --locked

##@ Testing

test: check-cargo ## Run unit, integration, and doctests, and each benchmark once
	cargo test --locked
	cargo test --locked --bench core

test-msrv: ## Run the tests on the rust-version floor (needs rustup; the second leg of CI's test job)
	@command -v rustup >/dev/null 2>&1 || { echo "rustup not found — install: https://rustup.rs"; exit 1; }
	rustup toolchain install $(RUST_MIN) --profile minimal
	rustup run $(RUST_MIN) cargo test --locked

test-fast: check-cargo ## Per-task check: the library's unit tests plus the named integration test files only, no doctests or benches. Example: make test-fast TESTS="query filter"
	cargo test --locked -p itzma-core --lib $(foreach t,$(TESTS),--test $(t))

test-gated: check-cargo ## Run the read-path integration tests with every test store under a one-request, one-byte gate
	ITZMA_TEST_GATE=smallest cargo test --locked -p itzma-core --test query --test filter --test filtered_query --test sparse_query --test compaction --test index --test decoded --test gc --test recovery

test-s3: check-cargo s3-up ## Run the tests against a real S3-compatible store (MinIO via docker compose)
	ITZMA_TEST_S3_ENDPOINT=$(S3_ENDPOINT) cargo test --locked

bench: check-cargo ## Run the benchmarks (crates/itzma-core/benches, in-memory store, about 90 s)
	cargo bench --locked --bench core

##@ S3 test server

s3-up: check-docker ## Start MinIO and create the test bucket (compose.yaml)
	docker compose up -d --wait

s3-down: check-docker ## Stop MinIO and delete its data
	docker compose down -v

test-aws: check-cargo s3-up ## Run the AWS adapter's tests against MinIO (not a default member: Rust 1.94.1)
	ITZMA_TEST_S3_ENDPOINT=$(S3_ENDPOINT) cargo test --locked -p itzma-store-aws

##@ GCS test server

gcs-up: check-docker ## Start storage-testbench, its gRPC server and the test bucket (compose profile gcs)
	docker compose --profile gcs up -d gcs
	curl -sf --retry 60 --retry-all-errors --retry-delay 1 -o /dev/null $(GCS_ENDPOINT)/storage/v1/b?project=test
	curl -sf --retry 5 -o /dev/null "$(GCS_ENDPOINT)/start_grpc?port=9101"
	@code=$$(curl -s -o /dev/null -w '%{http_code}' -X POST -H 'Content-Type: application/json' -d '{"name":"itzma-test"}' "$(GCS_ENDPOINT)/storage/v1/b?project=test"); \
		case $$code in 200|409) ;; *) echo "creating the itzma-test bucket failed: HTTP $$code"; exit 1;; esac

gcs-down: check-docker ## Stop storage-testbench and drop its data
	docker compose --profile gcs rm -sf gcs

test-gcs: check-cargo gcs-up ## Run the GCS adapter's tests against storage-testbench (not a default member: Rust 1.91)
	ITZMA_TEST_GCS_ENDPOINT=$(GCS_ENDPOINT) ITZMA_TEST_GCS_CONTROL_ENDPOINT=$(GCS_CONTROL_ENDPOINT) cargo test --locked -p itzma-store-gcs

##@ Azure test server

azure-up: check-docker ## Start Azurite's blob service and create the test container (compose profile azure)
	docker compose --profile azure up -d azure
	curl -s --retry 30 --retry-all-errors --retry-delay 1 -o /dev/null $(AZURE_ENDPOINT)
	@code=$$(curl -s -o /dev/null -w '%{http_code}' -X PUT -H 'Content-Length: 0' "$(AZURE_ENDPOINT)/itzma-test?restype=container&$$(python3 scripts/azurite_sas.py)"); \
		case $$code in 201|409) ;; *) echo "creating the itzma-test container failed: HTTP $$code"; exit 1;; esac

azure-down: check-docker ## Stop Azurite and drop its data
	docker compose --profile azure rm -sf azure

test-azure: check-cargo azure-up ## Run the Azure adapter's tests against Azurite (not a default member: Rust 1.88)
	ITZMA_TEST_AZURE_ENDPOINT=$(AZURE_ENDPOINT) cargo test --locked -p itzma-store-azure

##@ Linting & formatting

lint: fmt-check clippy doc deny machete ## Run all static analysis (no files written)

# CI's lint job installs the newest stable on every run, so new clippy and
# rustdoc lints can fail there before a local toolchain has them.
lint-latest: ## Update the stable toolchain to what CI uses, then run CI's lint steps
	rustup update stable --no-self-update
	$(MAKE) fmt-check clippy doc

fmt-check: check-cargo ## Check formatting with rustfmt
	cargo fmt --check

clippy: check-cargo ## Lint with clippy, warnings are errors
	cargo clippy --locked --all-targets -- -D warnings
	cargo clippy --locked -p itzma-store-gcs -p itzma-store-azure -p itzma-store-aws --all-targets -- -D warnings

doc: check-cargo ## Build rustdoc; broken links and missing docs are errors
	RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps -p itzma-core

deny: check-cargo-deny ## Check advisories, licenses, bans, and sources (policy in deny.toml)
	cargo deny --locked check --hide-inclusion-graph

machete: check-cargo-machete ## Find unused dependencies
	cargo machete

format: check-cargo ## Reformat the code with rustfmt, writing changes
	cargo fmt

doc-open: check-cargo ## Build rustdoc and open it in the browser
	cargo doc --locked --no-deps -p itzma-core --open

##@ Architecture

context-graph: ## Regenerate docs/architecture/import-graph.md
	env -u PYTHONHOME python3 scripts/context_graph.py

boundaries: ## Fail on an import the context map does not allow and that is not already listed
	env -u PYTHONHOME python3 scripts/context_graph.py --check

boundaries-update: ## Take fixed violations off docs/architecture/boundaries-allowed.txt
	env -u PYTHONHOME python3 scripts/context_graph.py --update

boundaries-rename: ## A module moved: RENAME="old=new .." carries its listed violations over
	env -u PYTHONHOME python3 scripts/context_graph.py --rename $(RENAME)

diagrams-check: ## Check the diagrams, the context map and the links between the docs
	env -u PYTHONHOME python3 scripts/architecture_docs.py diagrams

patterns: ## Check every pattern's code and test still exist
	env -u PYTHONHOME python3 scripts/architecture_docs.py patterns

##@ Python bridge

py-env: check-uv ## Create py-itzma/.venv with the dev dependencies
	cd $(PY_DIR) && uv sync --locked --no-install-project

py-dev: py-env ## Build the extension and install it into py-itzma/.venv (maturin develop)
	cd $(PY_DIR) && uv run --no-sync maturin develop --uv

py-rust: py-env ## Test and lint the itzma-python crate against the venv's interpreter
	PYO3_PYTHON=$(PY_BASE_PYTHON) PYTHONHOME=$(PY_HOME) LD_LIBRARY_PATH=$(PY_LIBDIR) DYLD_LIBRARY_PATH=$(PY_LIBDIR) \
		cargo test --locked -p itzma-python
	PYO3_PYTHON=$(PY_BASE_PYTHON) cargo clippy --locked -p itzma-python --all-targets -- -D warnings

py-rust-one: py-env ## Run some itzma-python tests: make py-rust-one TESTS=<filter>
	PYO3_PYTHON=$(PY_BASE_PYTHON) PYTHONHOME=$(PY_HOME) LD_LIBRARY_PATH=$(PY_LIBDIR) DYLD_LIBRARY_PATH=$(PY_LIBDIR) \
		cargo test --locked -p itzma-python $(TESTS)

py-lint: py-dev ## ruff, mypy --strict and stubtest on the Python package
	cd $(PY_DIR) && uv run --no-sync ruff check . && uv run --no-sync ruff format --check .
	cd $(PY_DIR) && uv run --no-sync mypy
	cd $(PY_DIR) && uv run --no-sync python -m mypy.stubtest itzma._itzma --allowlist stubtest-allowlist.txt

py-format: py-env ## Reformat the Python package with ruff and apply its safe fixes, writing changes
	cd $(PY_DIR) && uv run --no-sync ruff format . && uv run --no-sync ruff check --fix .

py-test: py-dev ## Run the Python tests (MinIO, storage-testbench and Azurite too when their ITZMA_TEST_*_ENDPOINT is set)
	cd $(PY_DIR) && uv run --no-sync pytest -n 4 -m "not serial"
	cd $(PY_DIR) && uv run --no-sync pytest -m serial

py: py-rust py-lint py-test ## Everything CI's python job runs

##@ Release

release-test: check-uv ## Test the scripts/ tools: release, release.json, README check, synthetic data, cleanup and the architecture checks (version bumps, changelog, tag checks, release.json, README against the build, deterministic data, what a cleanup removes and keeps)
	uv run --no-project --with pytest pytest -q scripts

demo-results: ## Run the demos that chart their results into DIR (default dist/): VERSION=X.Y.Z [DIR=<folder>] [SIZE=small|full], as Publish does at a tag
	python3 scripts/demo_results.py $(VERSION) --out $(or $(DIR),dist) --size $(or $(SIZE),full)

synthetic: ## Generate the synthetic test and demo data into synthetic/ (gitignored); SIZE=small|full, ONLY="name ..." for some
	python3 scripts/synthetic.py build $(if $(ONLY),--only $(ONLY),--all) --size $(or $(SIZE),small)

package: check-cargo check-uv ## Build what a release publishes, without publishing: the crates (cargo publish --dry-run) and the Python sdist
	cargo publish --locked --dry-run --allow-dirty -p itzma-core -p itzma-store -p itzma-store-gcs -p itzma-store-azure -p itzma-store-aws
	cd py-itzma && uvx --from 'maturin>=1.9,<2' maturin sdist --out ../target/dist

##@ CI

ci: lint release-test boundaries diagrams-check patterns test py ## Run what .github/workflows/ci.yml runs on stable, without docker (test-s3 and test-msrv cover the other two test jobs)

##@ Cleanup

clean: check-cargo ## Remove build artifacts (target/)
	cargo clean

clean-all: ## Full cleanup when the owner asks: sizes, repo, Docker, session state, check. DRY=1 reports only; EVERYTHING=1 CONFIRM=1 adds the shared caches
	$(CLEANUP_ENV) scripts/cleanup.sh all

clean-repo: ## Build output, Python venv and caches, synthetic data and generated files in the repo (never tracked files)
	$(CLEANUP_ENV) scripts/cleanup.sh repo

clean-docker: ## itzma's containers, volumes and test images in Rancher Desktop (not other projects')
	$(CLEANUP_ENV) scripts/cleanup.sh docker

clean-session: ## This project's scratchpad and leftover test temp dirs
	$(CLEANUP_ENV) scripts/cleanup.sh session

clean-caches: ## Shared cargo, uv, pip and model caches (needs CONFIRM=1)
	$(CLEANUP_ENV) scripts/cleanup.sh caches

clean-check: ## Show what remains after a cleanup: ignored files, sizes, Docker, free space
	$(CLEANUP_ENV) scripts/cleanup.sh check
