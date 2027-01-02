#!/usr/bin/env bash
set -euo pipefail

# Setup & launch headless PCRCalculatorServer (Linux x64) on Colab or local Linux/WSL2
# with locked CN/TW DB caching and offline manifest staging.
#
# Examples:
#   # CN:
#   bash scripts/colab_setup_simulator.sh \
#     --cache-dir /content/drive/MyDrive/LimingjieNN/cache \
#     --db-path /content/drive/MyDrive/LimingjieNN/master_cn.db \
#     --db-version 202611131613 \
#     --persistent-tar /content/drive/MyDrive/LimingjieNN/cache/persistent_offline_202611131613.tar \
#     --port 18080
#
#   # TW (tw_620030 -> sim numeric 620030, local built server zip):
#   bash scripts/colab_setup_simulator.sh \
#     --server-zip artifacts/local_sim_cache/PCRCalculator-tw-master-5ab6e77-server-linux.zip \
#     --db-path /mnt/d/Project/LimingjieDesktop/data/master-db/master_tw_unhash_620030_2026-12-28.db \
#     --db-version tw_620030 \
#     --sim-db-version 620030 \
#     --char-version-jp 10070600 \
#     --boss-version-jp 10070600 \
#     --port 18080

CACHE_DIR="${PCRCALC_CACHE_DIR:-/content/pcr_cache}"
WORK_DIR="${PCRCALC_WORK_DIR:-}"
DB_PATH="${PCRCALC_CN_DB_PATH:-}"
DB_SHA256="${PCRCALC_CN_DB_SHA256:-}"
DB_VERSION="${PCRCALC_CN_VERSION:-202611131613}"
SIM_DB_VERSION="${PCRCALC_SIM_DB_VERSION:-}"
CHAR_VERSION_JP="${PCRCALC_CHAR_VER_JP:-10066000}"
BOSS_VERSION_JP="${PCRCALC_BOSS_VER_JP:-10066000}"
PORT="${PCRCALC_PORT:-18080}"
HOST="${PCRCALC_HOST:-127.0.0.1}"
RELEASE_URL="${PCRCALC_RELEASE_URL:-https://github.com/cc004/PCRCalculator/releases/download/v2.11.0/PCRCalculator-2.11.0-server-linux.zip}"
SERVER_ZIP="${PCRCALC_SERVER_ZIP:-}"
SERVER_ZIP_SHA256="${PCRCALC_SERVER_ZIP_SHA256:-}"
DISCOVER_LATEST="false"
PERSISTENT_TAR="${PCRCALC_PERSISTENT_TAR:-}"
PERSISTENT_TAR_SHA256="${PCRCALC_PERSISTENT_TAR_SHA256:-}"
STOP_ONLY=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cache-dir|--work-dir|--db-path|--db-sha256|--db-version|--sim-db-version|--char-version-jp|--boss-version-jp|--port|--host|--release-url|--server-zip|--server-zip-sha256|--persistent-tar|--persistent-tar-sha256)
      if [[ -z "${2:-}" || "$2" == --* ]]; then
        echo "[error] $1 requires a value" >&2
        exit 2
      fi
      ;;
  esac
  case "$1" in
    --cache-dir) CACHE_DIR="$2"; shift 2 ;;
    --work-dir) WORK_DIR="$2"; shift 2 ;;
    --db-path) DB_PATH="$2"; shift 2 ;;
    --db-sha256) DB_SHA256="$2"; shift 2 ;;
    --db-version) DB_VERSION="$2"; shift 2 ;;
    --sim-db-version) SIM_DB_VERSION="$2"; shift 2 ;;
    --char-version-jp) CHAR_VERSION_JP="$2"; shift 2 ;;
    --boss-version-jp) BOSS_VERSION_JP="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --release-url) RELEASE_URL="$2"; shift 2 ;;
    --server-zip) SERVER_ZIP="$2"; shift 2 ;;
    --server-zip-sha256) SERVER_ZIP_SHA256="$2"; shift 2 ;;
    --persistent-tar) PERSISTENT_TAR="$2"; shift 2 ;;
    --persistent-tar-sha256) PERSISTENT_TAR_SHA256="$2"; shift 2 ;;
    --stop-only) STOP_ONLY=true; shift ;;
    --discover-latest) DISCOVER_LATEST="true"; shift ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

# Decouple numeric simulator BossVersionCN (e.g. 620030) from catalog db_version string (e.g. tw_620030).
if [[ -z "$SIM_DB_VERSION" ]]; then
  if [[ "$DB_VERSION" =~ ^[0-9]+$ ]]; then
    SIM_DB_VERSION="$DB_VERSION"
  elif [[ "$DB_VERSION" =~ ([0-9]+)$ ]]; then
    SIM_DB_VERSION="${BASH_REMATCH[1]}"
  else
    echo "[error] Non-numeric --db-version '$DB_VERSION' requires explicit numeric --sim-db-version" >&2
    exit 2
  fi
fi
if [[ ! "$SIM_DB_VERSION" =~ ^[0-9]+$ ]]; then
  echo "[error] --sim-db-version must be strictly numeric, got: $SIM_DB_VERSION" >&2
  exit 2
fi
if [[ ! "$CHAR_VERSION_JP" =~ ^[0-9]+$ || ! "$BOSS_VERSION_JP" =~ ^[0-9]+$ ]]; then
  echo "[error] --char-version-jp and --boss-version-jp must be numeric" >&2
  exit 2
fi

WORK_DIR="${WORK_DIR:-/tmp/pcr_calc_server_${PORT}}"
PID_FILE="/tmp/pcr_calc_server_${PORT}.pid"
LOG_FILE="/tmp/pcr_calc_server_${PORT}.log"
export PCRCALC_PERSISTENT_DATA_PATH="${PCRCALC_PERSISTENT_DATA_PATH:-/tmp/pcr_calc_persistent_${PORT}}"
stop_server() {
  local old_pid="" attempt
  if [[ -f "$PID_FILE" ]]; then
    old_pid="$(cat "$PID_FILE")" || old_pid=""
    if [[ "$old_pid" =~ ^[1-9][0-9]*$ ]] && kill -0 "$old_pid" 2>/dev/null; then
      kill -TERM "$old_pid" 2>/dev/null || true
      for ((attempt = 0; attempt < 10; attempt++)); do
        kill -0 "$old_pid" 2>/dev/null || break
        sleep 0.5
      done
      if kill -0 "$old_pid" 2>/dev/null; then
        kill -KILL "$old_pid" 2>/dev/null || true
      fi
    fi
  fi
  rm -f "$PID_FILE"
}

if [[ "$STOP_ONLY" == true ]]; then
  stop_server
  exit 0
fi

mkdir -p "$CACHE_DIR" "$WORK_DIR"

# 1) Install minimal Ubuntu shared libs if missing (best-effort on Colab;
#    PCRCalculator master Mono.Data.Sqlite requires unversioned libsqlite3.so from libsqlite3-dev)
if command -v apt-get >/dev/null 2>&1; then
  if ! ldconfig -p 2>/dev/null | grep -qE 'libsqlite3\.so[[:space:]]' && [[ ! -e /usr/lib/x86_64-linux-gnu/libsqlite3.so ]]; then
    apt-get update -qq && apt-get install -y -qq libsqlite3-0 libsqlite3-dev libicu-dev unzip curl >/dev/null || true
  fi
fi

# 2) Resolve server zip (local --server-zip without curl, or download & cache --release-url)
if [[ -n "$SERVER_ZIP" ]]; then
  if [[ ! -f "$SERVER_ZIP" ]]; then
    echo "[error] Specified --server-zip does not exist: $SERVER_ZIP" >&2
    exit 1
  fi
  ZIP_PATH="$SERVER_ZIP"
  if [[ -z "$SERVER_ZIP_SHA256" && -f "${ZIP_PATH}.sha256" ]]; then
    SERVER_ZIP_SHA256="$(awk 'NR == 1 {print $1; exit}' "${ZIP_PATH}.sha256")"
  fi
  if [[ -n "$SERVER_ZIP_SHA256" ]]; then
    ACTUAL_ZIP_SHA="$(sha256sum < "$ZIP_PATH" | awk '{print $1}')"
    if [[ "${ACTUAL_ZIP_SHA,,}" != "${SERVER_ZIP_SHA256,,}" ]]; then
      echo "[error] Server zip SHA256 mismatch: expected=$SERVER_ZIP_SHA256 actual=$ACTUAL_ZIP_SHA" >&2
      exit 1
    fi
    echo "[setup] Verified local server zip SHA256: $ACTUAL_ZIP_SHA"
  else
    echo "[setup] Using local server zip: $ZIP_PATH"
  fi
else
  ZIP_NAME="$(basename "$RELEASE_URL")"
  ZIP_PATH="$CACHE_DIR/$ZIP_NAME"
  if [[ ! -s "$ZIP_PATH" ]]; then
    echo "[setup] Downloading $RELEASE_URL -> $ZIP_PATH"
    ZIP_TEMP="$(mktemp "${ZIP_PATH}.part.XXXXXX")"
    trap 'rm -f "$ZIP_TEMP"' EXIT
    curl -fL --retry 3 --retry-delay 3 -o "$ZIP_TEMP" "$RELEASE_URL"
    mv -f "$ZIP_TEMP" "$ZIP_PATH"
    trap - EXIT
  else
    echo "[setup] Reusing cached archive: $ZIP_PATH"
  fi
fi

# 3) Unpack server into fast local workdir (always stop and force-overwrite binary when zip SHA changes)
ZIP_SHA="$(sha256sum < "$ZIP_PATH" | awk '{print $1}')"
UNPACKED_ZIP_SHA_FILE="$WORK_DIR/.server_zip_sha256"
if [[ ! -x "$WORK_DIR/PCRCalculatorServer" || ! -f "$UNPACKED_ZIP_SHA_FILE" || "$(cat "$UNPACKED_ZIP_SHA_FILE")" != "$ZIP_SHA" ]]; then
  echo "[setup] Unpacking $ZIP_PATH -> $WORK_DIR"
  stop_server
  rm -rf "$WORK_DIR/publish" "$WORK_DIR/PCRCalculatorServer" "$UNPACKED_ZIP_SHA_FILE"
  UNPACK_TMP="$(mktemp -d "${WORK_DIR}/.unpack.XXXXXX")"
  trap 'rm -rf "$UNPACK_TMP"' EXIT
  unzip -q -o "$ZIP_PATH" -d "$UNPACK_TMP"
  NESTED_BIN="$(find "$UNPACK_TMP" -maxdepth 3 -type f -name 'PCRCalculatorServer' | head -n 1 || true)"
  if [[ -z "$NESTED_BIN" ]]; then
    echo "[error] Unpacked server zip contains no PCRCalculatorServer binary: $ZIP_PATH" >&2
    exit 1
  fi
  NESTED_DIR="$(dirname "$NESTED_BIN")"
  cp -a "$NESTED_DIR/." "$WORK_DIR/"
  rm -rf "$UNPACK_TMP"
  trap - EXIT
  chmod +x "$WORK_DIR/PCRCalculatorServer"
  printf '%s\n' "$ZIP_SHA" > "$UNPACKED_ZIP_SHA_FILE"
fi

# 4) Stage the offline cache and locked DB on local storage.
stop_server
if python3 -c "import socket; s=socket.create_connection(('${HOST}', int('${PORT}')), 1); s.close()" >/dev/null 2>&1; then
  echo "[error] ${HOST}:${PORT} is already in use by another process (Colab often occupies 8080). Pass a free port such as --port 18080." >&2
  if command -v ss >/dev/null 2>&1; then
    ss -ltnp "sport = :${PORT}" >&2 || true
  fi
  exit 1
fi
if [[ -L "$PCRCALC_PERSISTENT_DATA_PATH" ]]; then
  rm -f "$PCRCALC_PERSISTENT_DATA_PATH"
fi
mkdir -p "$PCRCALC_PERSISTENT_DATA_PATH"

if [[ -z "$PERSISTENT_TAR" ]]; then
  if [[ -f "$CACHE_DIR/persistent_offline_${DB_VERSION}.tar" ]]; then
    PERSISTENT_TAR="$CACHE_DIR/persistent_offline_${DB_VERSION}.tar"
  elif [[ -f "$CACHE_DIR/persistent_offline_${SIM_DB_VERSION}.tar" ]]; then
    PERSISTENT_TAR="$CACHE_DIR/persistent_offline_${SIM_DB_VERSION}.tar"
  fi
fi
if [[ -n "$PERSISTENT_TAR" ]]; then
  if [[ ! -f "$PERSISTENT_TAR" ]]; then
    echo "[error] Persistent archive does not exist: $PERSISTENT_TAR" >&2
    exit 1
  fi
  if [[ -z "$PERSISTENT_TAR_SHA256" && -f "${PERSISTENT_TAR}.sha256" ]]; then
    PERSISTENT_TAR_SHA256="$(awk 'NR == 1 {print $1; exit}' "${PERSISTENT_TAR}.sha256")"
    if [[ ! "$PERSISTENT_TAR_SHA256" =~ ^[[:xdigit:]]{64}$ ]]; then
      echo "[error] Invalid SHA256 in ${PERSISTENT_TAR}.sha256" >&2
      exit 1
    fi
  fi
  TAR_SHA="$(sha256sum < "$PERSISTENT_TAR" | awk '{print $1}')"
  if [[ -n "$PERSISTENT_TAR_SHA256" && "${TAR_SHA,,}" != "${PERSISTENT_TAR_SHA256,,}" ]]; then
    echo "[error] Persistent archive SHA256 mismatch: expected=$PERSISTENT_TAR_SHA256 actual=$TAR_SHA" >&2
    exit 1
  fi
fi

find "$PCRCALC_PERSISTENT_DATA_PATH" -type l -delete

DB_NAME="prod${SIM_DB_VERSION}.db"
if [[ -z "$DB_PATH" && ! -f "$PCRCALC_PERSISTENT_DATA_PATH/$DB_NAME" && -f "$CACHE_DIR/persistent/$DB_NAME" ]]; then
  DB_PATH="$CACHE_DIR/persistent/$DB_NAME"
fi

if [[ -n "$PERSISTENT_TAR" ]]; then
  UNPACKED_SHA_FILE="$PCRCALC_PERSISTENT_DATA_PATH/.unpacked_tar_sha256"
  if [[ ! -f "$UNPACKED_SHA_FILE" || "$(cat "$UNPACKED_SHA_FILE")" != "$TAR_SHA" ]]; then
    echo "[setup] Staging $PERSISTENT_TAR -> $PCRCALC_PERSISTENT_DATA_PATH"
    rm -f "$UNPACKED_SHA_FILE"
    tar -xf "$PERSISTENT_TAR" -C "$PCRCALC_PERSISTENT_DATA_PATH"
    find "$PCRCALC_PERSISTENT_DATA_PATH" -type l -delete
    printf '%s\n' "$TAR_SHA" > "$UNPACKED_SHA_FILE"
  else
    echo "[setup] Reusing locally unpacked cache: $PCRCALC_PERSISTENT_DATA_PATH"
  fi
fi

if [[ -n "$DB_PATH" ]]; then
  if [[ ! -f "$DB_PATH" ]]; then
    echo "[error] Specified --db-path does not exist: $DB_PATH" >&2
    exit 1
  fi
  if [[ -n "$DB_SHA256" ]]; then
    ACTUAL_SHA="$(sha256sum < "$DB_PATH" | awk '{print $1}')"
    if [[ "${ACTUAL_SHA,,}" != "${DB_SHA256,,}" ]]; then
      echo "[error] DB SHA256 mismatch: expected=$DB_SHA256 actual=$ACTUAL_SHA" >&2
      exit 1
    fi
    echo "[setup] Verified DB SHA256: $ACTUAL_SHA"
  fi
fi

LOCAL_DB="$PCRCALC_PERSISTENT_DATA_PATH/$DB_NAME"
WORK_DB="$WORK_DIR/$DB_NAME"
if [[ -L "$WORK_DB" ]]; then
  rm -f "$WORK_DB"
fi
if [[ -n "$DB_PATH" && ! "$DB_PATH" -ef "$LOCAL_DB" ]]; then
  cp -f --remove-destination "$DB_PATH" "$LOCAL_DB"
  echo "[setup] Staged offline DB as $DB_NAME"
fi
if [[ -f "$LOCAL_DB" && ! "$LOCAL_DB" -ef "$WORK_DB" ]]; then
  cp -f --remove-destination "$LOCAL_DB" "$WORK_DB"
fi

# 4b) Ensure a valid non-empty offline manifest_ob<SIM_DB_VERSION>.json exists when staging a local DB
#     (prevents PCRCalculator v2.12+/master AssetManagerCN.cs from rejecting empty {} and hitting CN CDN 404 on TW DBs).
MANIFEST_OB="$PCRCALC_PERSISTENT_DATA_PATH/manifest_ob${SIM_DB_VERSION}.json"
if [[ "$DISCOVER_LATEST" != "true" && -f "$LOCAL_DB" ]]; then
  python3 - "$MANIFEST_OB" <<'PY'
import json, os, sys
path = sys.argv[1]
need_dummy = True
if os.path.isfile(path) and os.path.getsize(path) > 0:
    try:
        data = json.loads(open(path, "r", encoding="utf-8").read())
        if isinstance(data, dict) and len(data) > 0:
            bad = any(
                (v.get("type") != "every" or not str(v.get("url", "")).startswith("manifest/"))
                and v.get("path") is None
                for v in data.values() if isinstance(v, dict)
            )
            if not bad:
                need_dummy = False
    except Exception:
        need_dummy = True
if need_dummy:
    dummy = {
        "manifest/dummy": {
            "url": "manifest/dummy",
            "md5": "",
            "type": "every",
            "class": "AssetBundles/Android",
            "path": "",
            "size": 0,
            "children": [],
        }
    }
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(dummy, fh, separators=(",", ":"))
    os.replace(tmp, path)
    print(f"[setup] Generated offline non-empty dummy manifest: {path}")
else:
    print(f"[setup] Verified existing offline manifest: {path}")
PY
fi

# 5) Configure runtime environment (pinned offline version unless --discover-latest)
if [[ "$DISCOVER_LATEST" == "true" ]]; then
  export PCRCALC_VERSION_DATA="{\"CharacterVersionJP\":${CHAR_VERSION_JP},\"BossVersionJP\":${BOSS_VERSION_JP},\"BossVersionCN\":0,\"useQA\":false,\"useJP\":false,\"newAB\":false,\"useLatestProd\":true}"
else
  export PCRCALC_VERSION_DATA="{\"CharacterVersionJP\":${CHAR_VERSION_JP},\"BossVersionJP\":${BOSS_VERSION_JP},\"BossVersionCN\":${SIM_DB_VERSION},\"useQA\":false,\"useJP\":false,\"newAB\":false,\"useLatestProd\":false}"
fi

# 6) Start headless server in background and wait until POST /simulate is served
cd "$WORK_DIR"
nohup ./PCRCalculatorServer --server --host "$HOST" --port "$PORT" >"$LOG_FILE" 2>&1 &
SERVER_PID=$!
echo "$SERVER_PID" > "$PID_FILE"

echo "[setup] Waiting for PCRCalculatorServer (pid=$SERVER_PID) at http://$HOST:$PORT/simulate ..."
for i in $(seq 1 120); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[error] PCRCalculatorServer exited prematurely. Tail of $LOG_FILE:" >&2
    tail -n 60 "$LOG_FILE" >&2 || true
    exit 1
  fi
  if READY_CODE="$(python3 -c '
import http.client, sys, urllib.error, urllib.request
url = f"http://{sys.argv[1]}:{sys.argv[2]}/simulate"
req = urllib.request.Request(
    url, method="POST", data=b"[]",
    headers={"Content-Type": "application/json", "Accept": "application/json"},
)
try:
    with urllib.request.urlopen(req, timeout=3) as resp:
        print(resp.status)
        sys.exit(0)
except urllib.error.HTTPError as exc:
    with exc:
        if exc.code in (404, 502, 503):
            sys.exit(1)
        print(exc.code)
        sys.exit(0)
except (OSError, urllib.error.URLError, http.client.HTTPException):
    sys.exit(1)
' "$HOST" "$PORT" 2>/dev/null)"; then
    sleep 1
    echo "[setup] PCRCalculatorServer ready at http://$HOST:$PORT (POST /simulate -> HTTP $READY_CODE, persistent=$PCRCALC_PERSISTENT_DATA_PATH, version=$PCRCALC_VERSION_DATA)"
    exit 0
  fi
  sleep 2
done

echo "[error] Timed out waiting for PCRCalculatorServer. Tail of $LOG_FILE:" >&2
tail -n 60 "$LOG_FILE" >&2 || true
exit 1
