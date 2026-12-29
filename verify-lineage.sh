#!/usr/bin/env bash
# Rebuild a publisher's full-precision GGUF from the original model, and compare the two.
#
#   verify-lineage.sh setup   MODEL       download the original model, build llama.cpp's converter
#   verify-lineage.sh convert MODEL RUN   convert the original to GGUF and compare with the publisher's file
#   verify-lineage.sh same    MODEL RUN1 RUN2   check that two of our own runs gave the same file
#
# MODEL is a settings file in models/, without ".conf". RUN is a new name you choose, such as run1.
#
# Exit codes of "convert": 0 whole file matches   3 only tensors match   1 a tensor differs   2 error
set -euo pipefail

PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHECKER="$PROJECT/tools/ggufcheck.py"
RUNTIME="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/verisame"
PODMAN=(podman --cgroup-manager=cgroupfs --root "$PROJECT/.podman/storage"
        --runroot "$RUNTIME/run" --tmpdir "$RUNTIME/tmp")
LOW=(nice -n 19 ionice -c 3)

die() { echo "ERROR: $*" >&2; exit 2; }
usage() { sed -n '2,10s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"; exit 2; }


# A logging failure is an execution error, never a comparison verdict.
compare_logged() {
  local log="$1"; shift
  local statuses
  python3 "$CHECKER" compare "$@" 2>&1 | tee "$log" || {
    statuses=("${PIPESTATUS[@]}")
    [ "${statuses[1]}" -eq 0 ] || return 2
    case "${statuses[0]}" in
      0|1|2|3) return "${statuses[0]}" ;;
      *) return 2 ;;
    esac
  }
}

setup() {
  local hash path f lock expected
  mkdir -p "$WORK"/{original,image}
  rm -f "$WORK/image/id.txt"

  echo "== 1/3 Download the original model $ORIG_REPO at revision $ORIG_REVISION"
  for f in $ORIG_FILES; do
    # Reuse only files verified against a recorded or predefined hash.
    expected="$(printf '%s\n' "$ORIG_SHA256SUMS" | awk -v path="original/$f" '$2 == path {print $1}')"
    if [ -z "$expected" ] && [ -f "$WORK/SHA256SUMS.original" ]; then
      expected="$(awk -v path="original/$f" '$2 == path {print $1}' "$WORK/SHA256SUMS.original")"
    fi
    if [ -n "$expected" ] && printf '%s  %s\n' "$expected" "$WORK/original/$f" | sha256sum --check --status; then
      echo "$f: verified, already here"; continue
    fi
    # A failed transfer leaves only .part; a retry starts a fresh transfer.
    curl --fail --location --proto '=https' --output "$WORK/original/$f.part" \
      "https://huggingface.co/$ORIG_REPO/resolve/$ORIG_REVISION/$f" || die "download failed: $f"
    [ -s "$WORK/original/$f.part" ] || die "empty download: $f"
    if [ -n "$expected" ]; then
      printf '%s  %s\n' "$expected" "$WORK/original/$f.part" | sha256sum --check --status \
        || die "wrong download hash: $f"
    fi
    mv "$WORK/original/$f.part" "$WORK/original/$f"
  done

  echo "== 2/3 Check the files"
  printf '%s\n' "$ORIG_SHA256SUMS" > "$WORK/SHA256SUMS.published"
  ( cd "$WORK" && sha256sum --check SHA256SUMS.published ) || die "wrong hash: delete the file named above and run setup again"
  ( cd "$WORK"; for f in $ORIG_FILES; do sha256sum "original/$f" || exit 2; done ) > "$WORK/SHA256SUMS.original"
  echo "TARGET $TARGET_SHA256" ; echo "$TARGET_SHA256  $WORK/$TARGET" | sha256sum --check \
    || die "the publisher's file is missing or wrong: $TARGET (run verify-gguf.sh setup for that model first)"

  echo "== 3/3 Build llama.cpp $LLAMA_TAG's converter in a container"
  [ -n "${UBUNTU_SNAPSHOT:-}" ] || die "UBUNTU_SNAPSHOT is missing from $CONF"
  lock="$PROJECT/locks/convert-$LLAMA_TAG.txt"
  [ -s "$lock" ] || die "no Python lock file for llama.cpp $LLAMA_TAG: $lock"
  # The container build sees only this folder: the lock file, under the name Containerfile.convert expects.
  mkdir -p "$WORK/image/context"
  cp "$lock" "$WORK/image/context/requirements.lock"
  "${LOW[@]}" "${PODMAN[@]}" build --build-arg "LLAMA_COMMIT=$LLAMA_COMMIT" \
    --build-arg "UBUNTU_SNAPSHOT=$UBUNTU_SNAPSHOT" --iidfile "$WORK/image/id.new" \
    --tag "localhost/gguf-convert:$LLAMA_TAG" --file "$PROJECT/Containerfile.convert" "$WORK/image/context" 2>&1 \
    | tee "$WORK/image/build.log" || die "image build failed, see $WORK/image/build.log"
  "${PODMAN[@]}" run --rm --pull=never --network=none "$(cat "$WORK/image/id.new")" cat /environment.txt \
    > "$WORK/image/environment.txt" || die "could not read the build details"
  grep -qxF "llama.cpp commit: $LLAMA_COMMIT" "$WORK/image/environment.txt" || die "wrong llama.cpp commit"
  mv "$WORK/image/id.new" "$WORK/image/id.txt"
  echo "setup done"
}

convert() {
  local dir="$WORK/$1" code=0
  [[ "$1" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || die "bad RUN name"
  [ -s "$WORK/image/id.txt" ] || die "run setup first"
  [ -e "$dir" ] && die "$dir already exists: choose a new RUN name"
  ( cd "$WORK" && sha256sum --check --quiet SHA256SUMS.original ) || die "the original files changed since setup"
  mkdir -p "$dir"
  echo "== Convert (no network, original mounted read-only)"
  "${LOW[@]}" "${PODMAN[@]}" run --rm --pull=never --network=none \
    -v "$WORK/original:$ORIG_DIR:ro,Z" -v "$dir:/out:Z" "$(cat "$WORK/image/id.txt")" \
    /venv/bin/python /src/convert_hf_to_gguf.py "$ORIG_DIR" --outtype bf16 --outfile "/out/$OUT_NAME" 2>&1 \
    | tee "$dir/convert.log" || die "conversion failed, see $dir/convert.log"
  [ -s "$dir/$OUT_NAME" ] || die "conversion made no file, see $dir/convert.log"
  sha256sum "$dir/$OUT_NAME" "$WORK/$TARGET" | tee "$dir/SHA256SUMS"
  echo "== Compare with the publisher's file"
  compare_logged "$dir/compare.txt" "$WORK/$TARGET" "$dir/$OUT_NAME" || code=$?
  case "$code" in
    0) echo "RESULT: whole file matches" ;;
    3) echo "RESULT: every tensor matches; metadata or layout differs (listed above)" ;;
    1) echo "RESULT: at least one tensor differs" ;;
    *) echo "RESULT: error, no verdict" ;;
  esac
  return "$code"
}

same() {
  sha256sum "$WORK/$1/$OUT_NAME" "$WORK/$2/$OUT_NAME" || die "a converted file is missing"
  if cmp --silent "$WORK/$1/$OUT_NAME" "$WORK/$2/$OUT_NAME"; then echo "SAME"
  else echo "DIFFERENT, our own conversion is not repeatable yet"; return 1; fi
}

[ $# -ge 2 ] || usage
[[ "$2" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || die "bad MODEL name"
CONF="$PROJECT/models/$2.conf"
[ -f "$CONF" ] || die "no settings file: $CONF"
# shellcheck source=/dev/null
. "$CONF"
WORK="$PROJECT/runs/$WORK_NAME"

case "$1:$#" in
  setup:2)   setup ;;
  convert:3) convert "$3" ;;
  same:4)    same "$3" "$4" ;;
  *)         usage ;;
esac
