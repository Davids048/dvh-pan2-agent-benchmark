#!/usr/bin/env bash
# Create the standalone `pan-benchmark` dsh profile in $DSH_HOME/profiles.
# Stacks ONLY `@pan/bundle` (zero dsh-base, dsh-web-app, or @dv/bundle plugins),
# keeps any existing manifest/patch/workspace files intact on re-run, and links
# `node_modules/@pan/bundle` to this checkout's `packages/bundle/pan`.
set -euo pipefail

: "${DSH_HOME:?DSH_HOME must name the harness home directory}"
fork_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

profile_dir="$DSH_HOME/profiles/pan-benchmark"
mkdir -p "$profile_dir/node_modules/@pan"
[[ -e "$profile_dir/package.json" ]] || echo '{"name":"dsh-profile-pan-benchmark","private":true,"dsh":{"profile":{"bundles":["@pan/bundle"]}}}' \
  > "$profile_dir/package.json"
[[ -e "$profile_dir/cordis.patch.yml" ]] || printf '[]\n' > "$profile_dir/cordis.patch.yml"
# The settings of PROFILE_PNPM_WORKSPACE in packages/boot/app-boot/src/profile.ts.
[[ -e "$profile_dir/pnpm-workspace.yaml" ]] || printf 'packages:\n  - .\n\nnodeLinker: hoisted\nautoInstallPeers: false\n' \
  > "$profile_dir/pnpm-workspace.yaml"
ln -sfn "$fork_root/packages/bundle/pan" "$profile_dir/node_modules/@pan/bundle"
