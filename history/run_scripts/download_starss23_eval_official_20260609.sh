#!/usr/bin/env bash
set -euo pipefail

OUT_ROOT="${OUT_ROOT:-/home/yishuoyang/dataset/decase_challenge/STARSS23_eval_official}"
ZIP_DIR="${ZIP_DIR:-${OUT_ROOT}/zips}"
ZENODO_IP="${ZENODO_IP:-137.138.52.235}"
LOG="${LOG:-${OUT_ROOT}/download_curl_resolve_20260609.log}"

mkdir -p "${ZIP_DIR}"
cd "${ZIP_DIR}"

download_one() {
  local name="$1"
  local url="https://zenodo.org/records/7880637/files/${name}?download=1"
  echo "[DOWNLOAD] $(date '+%F %T') ${name}"
  curl -L --fail --retry 10 --retry-delay 20 --continue-at - \
    --resolve "zenodo.org:443:${ZENODO_IP}" \
    -o "${name}" \
    "${url}"
}

{
  echo "[START] $(date '+%F %T')"
  echo "[OUT_ROOT] ${OUT_ROOT}"
  echo "[ZENODO_IP] ${ZENODO_IP}"
  download_one "mic_eval.zip"
  download_one "video_eval.zip"
  echo "[DONE] $(date '+%F %T')"
  ls -lh "${ZIP_DIR}"/mic_eval.zip "${ZIP_DIR}"/video_eval.zip
} 2>&1 | tee -a "${LOG}"
