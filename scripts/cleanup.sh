#!/usr/bin/env bash
# Cleanup of this repo and the owner's machine: the itzma-cleanup and
# rust-cleanup skills as one command. Run it only when the owner asks.
#
#   scripts/cleanup.sh all|measure|repo|docker|session|caches|check
#
# Environment:
#   DRY=1         say what would be removed and remove nothing
#   CONFIRM=1     allow the shared caches
#   EVERYTHING=1  add the shared caches to `all` (needs CONFIRM=1)
#   WITH_MINIO=1  also remove the minio image, which another project shares
#   DOCKER, CLEANUP_ROOT (the repo; tests set it)
#
# Exit status is 1 when a part could not be done (Docker unreachable, a
# command failed), so a cleanup that stopped halfway does not look finished.

set -uo pipefail

ROOT=${CLEANUP_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
DRY=${DRY:-0}
CONFIRM=${CONFIRM:-0}
EVERYTHING=${EVERYTHING:-0}
WITH_MINIO=${WITH_MINIO:-0}
PY_DIR=py-itzma
INCOMPLETE=0

export PATH="$HOME/.cargo/bin:/opt/homebrew/bin:$PATH"

say() { printf '%s\n' "$*"; }
problem() { say "NOT DONE: $*"; INCOMPLETE=1; }

# Remove one path, or say that it would be removed.
delete() {
  local path=$1 size
  [ -e "$path" ] || [ -L "$path" ] || return 0
  size=$(du -sh "$path" 2>/dev/null | cut -f1)
  if [ "$DRY" = 1 ]; then
    say "would remove ${size:-?}  $path"
  elif rm -rf -- "$path"; then
    say "removed ${size:-?}  $path"
  else
    problem "could not remove $path"
  fi
}

# Remove a path inside the repo, and only when git tracks nothing under it.
remove_in_repo() {
  case $1 in
    "$ROOT"/*) ;;
    *) say "refused, outside the repo: $1"; return 0 ;;
  esac
  case $1 in
    "$ROOT"/.remember|"$ROOT"/.remember/*|"$ROOT"/.claude|"$ROOT"/.claude/*|"$ROOT"/CLAUDE.md)
      return 0 ;; # the owner's notes and local guidance, never removed without asking
  esac
  [ -e "$1" ] || [ -L "$1" ] || return 0
  if [ -n "$(git -C "$ROOT" ls-files -- "$1" 2>/dev/null | head -n 1)" ]; then
    say "left, git tracks files under it: $1"
    return 0
  fi
  delete "$1"
}

step_measure() {
  say "== sizes before"
  du -sh "$ROOT/target" "$ROOT/$PY_DIR/.venv" "$ROOT/synthetic" 2>&1 | sed 's/^/  /'
  df -h "$ROOT" | sed 's/^/  /'
}

step_repo() {
  say "== repo"
  local nested manifest line path
  if [ -f "$ROOT/Cargo.toml" ] && command -v cargo >/dev/null 2>&1; then
    # Other target directories: a nested cargo workspace has its own.
    nested=$(find "$ROOT" -maxdepth 3 -type d -name target -not -path "$ROOT/target" \
      -not -path '*/node_modules/*' -not -path '*/.git/*' -prune -print)
    if [ "$DRY" = 1 ]; then
      say "would run cargo clean ($(du -sh "$ROOT/target" 2>/dev/null | cut -f1) in target/)"
    else
      (cd "$ROOT" && cargo clean 2>&1 | tail -n 1) || problem "cargo clean failed"
    fi
    while IFS= read -r path; do
      [ -n "$path" ] || continue
      manifest=$(dirname "$path")/Cargo.toml
      if [ -f "$manifest" ] && [ -f "$path/CACHEDIR.TAG" ]; then
        if [ "$DRY" = 1 ]; then
          say "would run cargo clean --manifest-path $manifest"
        else
          cargo clean --manifest-path "$manifest" 2>&1 | tail -n 1
        fi
      else
        say "left, not a cargo target directory: $path"
      fi
    done <<EOF
$nested
EOF
    if [ -n "${CARGO_TARGET_DIR:-}" ]; then
      say "CARGO_TARGET_DIR is $CARGO_TARGET_DIR (cargo clean covers it)"
    fi
  else
    say "no Cargo.toml or no cargo here: skipping cargo clean"
  fi

  for rel in .venv .pytest_cache .ruff_cache .mypy_cache dist build; do
    remove_in_repo "$ROOT/$PY_DIR/$rel"
  done
  # Test data made by make synthetic, and caches left at the top.
  for rel in synthetic .pytest_cache .ruff_cache .mypy_cache; do
    remove_in_repo "$ROOT/$rel"
  done

  # Generated output and caches anywhere in the repo, never under target/,
  # .git or the virtualenv.
  find "$ROOT" \( -path "$ROOT/target" -o -path "$ROOT/.git" -o -path "$ROOT/$PY_DIR/.venv" \) -prune -o \
    \( -type d \( -name __pycache__ -o -name '*.egg-info' -o -name 'mutants.out*' \) -prune -print0 \) -o \
    \( -type f \( -name '*.profraw' -o -name '*.profdata' -o -name '*.rs.bk' -o -name '*.pdb' \
      -o -name 'perf.data*' -o -name 'flamegraph*.svg' -o -name 'lcov.info' \
      -o -name 'tarpaulin-report.*' -o -name '*.whl' \
      -o -name 'rustc-ice-*.txt' -o -name '_itzma*.so' \) -print0 \) 2>/dev/null |
    while IFS= read -r -d '' path; do remove_in_repo "$path"; done

  # Logs from background runs: removed when git ignores them, only listed
  # when it does not (they may be someone's notes).
  git -C "$ROOT" ls-files --others --ignored --exclude-standard -- '*.log' '*.out' 2>/dev/null |
    while IFS= read -r line; do remove_in_repo "$ROOT/$line"; done
  git -C "$ROOT" ls-files --others --exclude-standard -- '*.log' '*.out' 2>/dev/null |
    while IFS= read -r line; do say "left, untracked and not ignored: $line"; done
}

step_docker() {
  say "== docker (itzma's containers, images and volumes only)"
  local docker=${DOCKER:-/opt/homebrew/bin/docker} id image ref port
  [ -x "$docker" ] || docker=$(command -v docker || true)
  if [ -z "$docker" ]; then
    problem "docker is not installed, so containers and images were not checked"
    return
  fi
  export DOCKER_CONTEXT=${DOCKER_CONTEXT:-rancher-desktop}
  if ! "$docker" info >/dev/null 2>&1; then
    problem "docker is not reachable (is Rancher Desktop running?), so containers and images were not checked"
    return
  fi

  if [ "$DRY" = 1 ]; then
    say "would run docker compose --profile gcs --profile azure down -v --remove-orphans"
  else
    (cd "$ROOT" && "$docker" compose --profile gcs --profile azure \
      down -v --remove-orphans) || problem "docker compose down failed"
  fi

  # Containers of the itzma-only images that compose no longer knows.
  while read -r id image; do
    [ -n "$id" ] || continue
    case $image in
      gcr.io/cloud-devrel-public-resources/storage-testbench*|mcr.microsoft.com/azure-storage/azurite*)
        if [ "$DRY" = 1 ]; then say "would remove container $id ($image)"; else
          "$docker" rm -f "$id" >/dev/null && say "removed container $id ($image)"
        fi ;;
    esac
  done <<EOF
$("$docker" ps -a --format '{{.ID}} {{.Image}}')
EOF

  for ref in gcr.io/cloud-devrel-public-resources/storage-testbench mcr.microsoft.com/azure-storage/azurite; do
    "$docker" images --format '{{.Repository}}:{{.Tag}}' "$ref" | while IFS= read -r image; do
      [ -n "$image" ] || continue
      if [ "$DRY" = 1 ]; then say "would remove image $image"; else
        "$docker" image rm "$image" >/dev/null && say "removed image $image"
      fi
    done
  done
  if [ "$WITH_MINIO" = 1 ]; then
    "$docker" images --format '{{.Repository}}:{{.Tag}}' cgr.dev/chainguard/minio | while IFS= read -r image; do
      if [ "$DRY" = 1 ]; then say "would remove image $image (shared with another project)"; else
        "$docker" image rm "$image" >/dev/null && say "removed image $image"
      fi
    done
  else
    say "left: cgr.dev/chainguard/minio (shared with another project; WITH_MINIO=1 removes it)"
  fi

  # Anything else on an itzma port may belong to another project: show it.
  for port in 9000 9100 9101 10000; do
    "$docker" ps --filter "publish=$port" --format '{{.Names}} ({{.Image}})' | while IFS= read -r line; do
      say "left, uses port $port and may be another project's: $line"
    done
  done
  "$docker" volume ls -f dangling=true -q | while IFS= read -r line; do
    say "left, dangling volume (look before removing): $line"
  done
}

step_session() {
  say "== session and temp state"
  local scratch="/private/tmp/claude-$(id -u)/$(printf '%s' "$ROOT" | tr / -)" tmp=${TMPDIR:-/tmp} path
  delete "$scratch"
  if [ -d "/private/tmp/claude-$(id -u)/s" ]; then
    say "left: /private/tmp/claude-$(id -u)/s ($(du -sh "/private/tmp/claude-$(id -u)/s" 2>/dev/null | cut -f1)) holds every project's sessions; remove this project's finished ones by hand"
  fi
  # Directories tests leave when they panic, older than a day and not open.
  find "$tmp" -maxdepth 1 -mindepth 1 \( -name 'itzma*' -o -name '.tmp*' -o -name 'cache-*' \) -mtime +0 -print0 2>/dev/null |
    while IFS= read -r -d '' path; do
      if { [ -d "$path" ] && lsof +D "$path" >/dev/null 2>&1; } || { [ -f "$path" ] && lsof "$path" >/dev/null 2>&1; }; then
        say "left, in use: $path"
      else
        delete "$path"
      fi
    done
  say "left on purpose: CLAUDE.md, .remember/, .claude/, untracked work, git branches, Cargo.lock"
}

step_caches() {
  say "== shared caches"
  if [ "$CONFIRM" != 1 ]; then
    say "skipped: shared with every Rust and Python project on this machine. CONFIRM=1 removes them"
    return
  fi
  delete "$HOME/.cargo/registry"
  delete "$HOME/.cargo/git"
  command -v uv >/dev/null 2>&1 && { [ "$DRY" = 1 ] && say "would run uv cache clean" || uv cache clean; }
  delete "$HOME/Library/Caches/pip"
  delete "$HOME/Library/Caches/uv"
  delete "$HOME/.cache/huggingface"
  say "left: ~/.cargo/bin and ~/.rustup/toolchains (tools, not caches)"
}

step_check() {
  say "== check"
  git -C "$ROOT" status --short --ignored | sed 's/^/  /'
  du -sh "$ROOT/target" "$ROOT/$PY_DIR/.venv" "$ROOT/synthetic" 2>&1 | sed 's/^/  /'
  local docker=${DOCKER:-/opt/homebrew/bin/docker}
  if [ -x "$docker" ] && DOCKER_CONTEXT=${DOCKER_CONTEXT:-rancher-desktop} "$docker" info >/dev/null 2>&1; then
    export DOCKER_CONTEXT=${DOCKER_CONTEXT:-rancher-desktop}
    "$docker" ps -a | sed 's/^/  /'
    "$docker" volume ls | sed 's/^/  /'
    "$docker" images | sed 's/^/  /'
  fi
  df -h "$ROOT" | sed 's/^/  /'
  say "Only CLAUDE.md, .remember/ and your own untracked work may remain. On APFS df can lag: quote cargo's own total."
  say "The next make test-fast is a full rebuild; make py-dev runs again before the Python tests, and make synthetic regenerates the demo data."
}

case ${1:-} in
  measure) step_measure ;;
  repo) step_repo ;;
  docker) step_docker ;;
  session) step_session ;;
  caches) step_caches ;;
  check) step_check ;;
  all)
    step_measure
    step_repo
    step_docker
    step_session
    if [ "$EVERYTHING" = 1 ]; then step_caches; fi
    step_check
    ;;
  *) say "usage: scripts/cleanup.sh all|measure|repo|docker|session|caches|check"; exit 2 ;;
esac
exit "$INCOMPLETE"
