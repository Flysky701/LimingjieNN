#!/usr/bin/env bash
set -euo pipefail

# Build self-contained Linux x64 PCRCalculatorServer from pinned master commit 5ab6e77
# with the TW masterRef/OverrideWith patch applied, matching upstream server-linux.zip layout.
#
# Usage:
#   bash scripts/build_tw_simulator.sh \
#     --out-zip artifacts/local_sim_cache/PCRCalculator-tw-master-5ab6e77-server-linux.zip

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

REPO_URL="${PCRCALC_REPO_URL:-https://github.com/cc004/PCRCalculator.git}"
COMMIT="${PCRCALC_COMMIT:-5ab6e77}"
PATCH_FILE="${PCRCALC_PATCH_FILE:-$REPO_ROOT/patches/pcrcalculator_tw_master.patch}"
SRC_DIR="${PCRCALC_SRC_DIR:-/tmp/pcrcalculator_tw_src}"
OUT_ZIP="${PCRCALC_OUT_ZIP:-$REPO_ROOT/artifacts/local_sim_cache/PCRCalculator-tw-master-${COMMIT}-server-linux.zip}"
RUNTIME="${PCRCALC_RUNTIME:-linux-x64}"
SELF_CONTAINED="true"
SKIP_FETCH="false"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo-url|--commit|--patch|--src-dir|--out-zip|--runtime)
      if [[ -z "${2:-}" || "$2" == --* ]]; then
        echo "[error] $1 requires a value" >&2
        exit 2
      fi
      ;;
  esac
  case "$1" in
    --repo-url) REPO_URL="$2"; shift 2 ;;
    --commit) COMMIT="$2"; shift 2 ;;
    --patch) PATCH_FILE="$2"; shift 2 ;;
    --src-dir) SRC_DIR="$2"; shift 2 ;;
    --out-zip) OUT_ZIP="$2"; shift 2 ;;
    --runtime) RUNTIME="$2"; shift 2 ;;
    --framework-dependent) SELF_CONTAINED="false"; shift ;;
    --skip-fetch) SKIP_FETCH="true"; shift ;;
    -h|--help)
      echo "Usage: $0 [--repo-url URL] [--commit SHA] [--patch PATH] [--src-dir DIR] [--out-zip ZIP] [--runtime linux-x64] [--framework-dependent] [--skip-fetch]"
      exit 0
      ;;
    *) echo "[error] Unknown option: $1" >&2; exit 2 ;;
  esac
done

if [[ ! -f "$PATCH_FILE" ]]; then
  echo "[error] Patch file not found: $PATCH_FILE" >&2
  exit 1
fi
for cmd in git dotnet python3 sha256sum; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "[error] Missing required tool: $cmd" >&2
    exit 1
  fi
done

PATCH_ABS="$(python3 -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$PATCH_FILE")"
OUT_ZIP_ABS="$(python3 -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$OUT_ZIP")"
mkdir -p "$(dirname "$OUT_ZIP_ABS")"

if [[ ! -d "$SRC_DIR/.git" ]]; then
  echo "[build] Cloning $REPO_URL -> $SRC_DIR"
  mkdir -p "$(dirname "$SRC_DIR")"
  git clone --no-checkout "$REPO_URL" "$SRC_DIR"
fi

cd "$SRC_DIR"
if [[ "$SKIP_FETCH" != "true" ]]; then
  if ! git cat-file -e "${COMMIT}^{commit}" 2>/dev/null; then
    echo "[build] Fetching $COMMIT from $REPO_URL"
    git fetch origin "$COMMIT" || git fetch origin
  fi
fi

echo "[build] Checking out clean $COMMIT"
git checkout --force "$COMMIT"
git reset --hard "$COMMIT"
git clean -fdx -e Builds

RESOLVED_SHA="$(git rev-parse HEAD)"
echo "[build] Checked out commit: $RESOLVED_SHA"

echo "[build] Applying TW patch: $PATCH_ABS"
if git apply --check "$PATCH_ABS" 2>/dev/null; then
  git apply "$PATCH_ABS"
else
  git apply --check --ignore-whitespace "$PATCH_ABS"
  git apply --ignore-whitespace "$PATCH_ABS"
fi

STAGING_DIR="$(mktemp -d /tmp/pcrcalc_tw_publish.XXXXXX)"
trap 'rm -rf "$STAGING_DIR"' EXIT

echo "[build] Publishing PCRCalculatorServer ($RUNTIME, self-contained=$SELF_CONTAINED)"
dotnet publish "$SRC_DIR/PCRCalculatorServer/PCRCalculatorServer.csproj" \
  -c Release \
  -r "$RUNTIME" \
  --self-contained "$SELF_CONTAINED" \
  -p:PublishSingleFile=true \
  -o "$STAGING_DIR/publish"

if [[ ! -f "$STAGING_DIR/publish/PCRCalculatorServer" ]]; then
  echo "[error] Published binary missing: $STAGING_DIR/publish/PCRCalculatorServer" >&2
  exit 1
fi
chmod +x "$STAGING_DIR/publish/PCRCalculatorServer"

TMP_ZIP="${OUT_ZIP_ABS}.part.$$"
TMP_SHA="${OUT_ZIP_ABS}.sha256.part.$$"
rm -f "$TMP_ZIP" "$TMP_SHA"
trap 'rm -rf "$STAGING_DIR" "$TMP_ZIP" "$TMP_SHA"' EXIT

python3 - "$STAGING_DIR" "$TMP_ZIP" <<'PY'
import os, sys, zipfile
staging = sys.argv[1]
out_zip = sys.argv[2]
with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for root, dirs, files in os.walk(staging):
        dirs.sort()
        files.sort()
        rel_root = os.path.relpath(root, staging)
        if rel_root != ".":
            zf.writestr(rel_root.replace("\\", "/") + "/", b"")
        for fname in files:
            fpath = os.path.join(root, fname)
            arcname = os.path.relpath(fpath, staging).replace("\\", "/")
            info = zipfile.ZipInfo.from_file(fpath, arcname)
            info.compress_type = zipfile.ZIP_DEFLATED
            with open(fpath, "rb") as fh:
                zf.writestr(info, fh.read())
PY

ZIP_SHA="$(sha256sum < "$TMP_ZIP" | awk '{print $1}')"
printf '%s  %s\n' "$ZIP_SHA" "$(basename "$OUT_ZIP_ABS")" > "$TMP_SHA"
mv -f "$TMP_ZIP" "$OUT_ZIP_ABS"
mv -f "$TMP_SHA" "${OUT_ZIP_ABS}.sha256"
trap 'rm -rf "$STAGING_DIR"' EXIT

echo "[build] Packaged $OUT_ZIP_ABS"
echo "[build] SHA-256: $ZIP_SHA (${OUT_ZIP_ABS}.sha256)"
