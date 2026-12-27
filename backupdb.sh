#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${ENV_FILE:-${SCRIPT_DIR}/.env}"

# Source .env so variable references like $PROJECT_HOME expand cleanly
if [[ -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck source=/dev/null
  source "$ENV_FILE"
  set +a
fi

# Required paths
SRC="${DB_FILE:?DB_FILE must be set}"
DEST_DIR="${DB_BACKUP_FILE:?DB_BACKUP_FILE must be set}"
TIMESTAMP="$(date +"%Y-%m-%d_%H%M%S")"
TARGET="${DEST_DIR}/nashboard_${TIMESTAMP}.db"

# Required GitHub Release settings (never prints secret values)
GH_BACKUP_REPO="${GH_BACKUP_REPO:?GH_BACKUP_REPO must be set (e.g. owner/repo)}"
GH_BACKUP_TAG="${GH_BACKUP_TAG:-db-backup-latest}"
: "${GH_TOKEN:?GH_TOKEN must be set (in environment or .env)}"
export GH_TOKEN

# Verify required CLI tools (fail loudly if missing)
SQLITE_BIN="$(command -v sqlite3 || true)"
if [[ -z "$SQLITE_BIN" ]]; then
  echo "ERROR: sqlite3 is not installed." >&2
  exit 1
fi

if ! command -v gh >/dev/null 2>&1; then
  echo "ERROR: gh (GitHub CLI) is not installed. Install it before running backupdb.sh." >&2
  exit 1
fi

COMP_BIN=""
COMP_EXT=""
if command -v zstd >/dev/null 2>&1; then
  COMP_BIN="zstd"
  COMP_EXT="zst"
elif command -v gzip >/dev/null 2>&1; then
  COMP_BIN="gzip"
  COMP_EXT="gz"
else
  echo "ERROR: Neither zstd nor gzip is installed." >&2
  exit 1
fi

ENC_MODE=""
if [[ -n "${DB_BACKUP_AGE_RECIPIENT:-}" ]]; then
  if ! command -v age >/dev/null 2>&1; then
    echo "ERROR: DB_BACKUP_AGE_RECIPIENT is set, but 'age' is not installed." >&2
    exit 1
  fi
  ENC_MODE="age"
elif [[ -n "${DB_BACKUP_PASSPHRASE:-}" ]]; then
  if ! command -v openssl >/dev/null 2>&1; then
    echo "ERROR: DB_BACKUP_PASSPHRASE is set, but 'openssl' is not installed." >&2
    exit 1
  fi
  ENC_MODE="openssl"
else
  echo "ERROR: Set either DB_BACKUP_AGE_RECIPIENT (recommended) or DB_BACKUP_PASSPHRASE so the backup is never uploaded unencrypted." >&2
  exit 1
fi

mkdir -p "$DEST_DIR"

TMP_DIR="$(mktemp -d "${DEST_DIR}/.gh_upload_XXXXXX")"
cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

# 1. Create consistent snapshot (.backup is safer/lighter than VACUUM INTO on live WAL DBs)
if ! "$SQLITE_BIN" "$SRC" ".timeout 30000" ".backup '${TARGET}'"; then
  echo "ERROR: SQLite backup failed for '${SRC}' -> '${TARGET}'." >&2
  echo "HINT: Check permissions on '${SRC}' (incl. -wal/-shm files & parent dir) and '${DEST_DIR}' (Docker creates DB files as root by default)." >&2
  exit 1
fi

# 2. Verify backup integrity
"$SQLITE_BIN" "$TARGET" "PRAGMA integrity_check;" | grep -q "^ok$"

# 3. Keep only the 10 most recent local backups
ls -1t "${DEST_DIR}"/nashboard_*.db | tail -n +11 | xargs -r rm -f

# 4. Compress snapshot into temp directory
COMP_FILE="${TMP_DIR}/nashboard_latest.db.${COMP_EXT}"
if [[ "$COMP_BIN" == "zstd" ]]; then
  zstd -q -T0 -10 -f -o "$COMP_FILE" "$TARGET"
else
  gzip -9 -c "$TARGET" > "$COMP_FILE"
fi

# 5. Encrypt compressed snapshot (non-interactive, no secret on CLI args)
if [[ "$ENC_MODE" == "age" ]]; then
  UPLOAD_FILE="${TMP_DIR}/nashboard_latest.db.${COMP_EXT}.age"
  age -r "$DB_BACKUP_AGE_RECIPIENT" -o "$UPLOAD_FILE" "$COMP_FILE"
else
  UPLOAD_FILE="${TMP_DIR}/nashboard_latest.db.${COMP_EXT}.enc"
  openssl enc -aes-256-cbc -pbkdf2 -iter 600000 -salt \
    -in "$COMP_FILE" -out "$UPLOAD_FILE" -pass env:DB_BACKUP_PASSPHRASE
fi
rm -f "$COMP_FILE"

ASSET_NAME="$(basename "$UPLOAD_FILE")"
ASSET_SIZE="$(du -h "$UPLOAD_FILE" | cut -f1)"

# 6. Ensure target GitHub release exists, then overwrite single asset via --clobber
if ! gh release view "$GH_BACKUP_TAG" --repo "$GH_BACKUP_REPO" >/dev/null 2>&1; then
  gh release create "$GH_BACKUP_TAG" \
    --repo "$GH_BACKUP_REPO" \
    --title "Encrypted DB Backup (latest)" \
    --notes "Automated compressed & encrypted SQLite snapshot (updated by backupdb.sh)." \
    --latest=false
fi

gh release upload "$GH_BACKUP_TAG" "$UPLOAD_FILE" \
  --repo "$GH_BACKUP_REPO" \
  --clobber

echo "OK: Uploaded ${ASSET_NAME} (${ASSET_SIZE}, ${COMP_BIN}+${ENC_MODE}) to ${GH_BACKUP_REPO}@${GH_BACKUP_TAG}"
