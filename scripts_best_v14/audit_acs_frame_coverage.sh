#!/usr/bin/env bash
set -euo pipefail

ACS_ROOT="${1:-${DCASE2026_ACS_ROOT:-/home/dcase_task3/data/why/STAIRS26_ACS_20260426}}"

if [[ ! -d "${ACS_ROOT}" ]]; then
  echo "[ERROR] ACS root not found: ${ACS_ROOT}" >&2
  exit 2
fi

audio_list="$(mktemp)"
frame_list="$(mktemp)"
label_list="$(mktemp)"
cleanup() {
  rm -f "${audio_list}" "${frame_list}" "${label_list}"
}
trap cleanup EXIT

find "${ACS_ROOT}/eigen_dev" -mindepth 2 -maxdepth 2 \( -type f -o -type l \) -name '*.wav' \
  -printf '%P\n' | sed 's/\.wav$//' | sort > "${audio_list}"
find "${ACS_ROOT}/frames_dev" -mindepth 2 -maxdepth 2 \( -type d -o -type l \) \
  -printf '%P\n' | sort > "${frame_list}"
find "${ACS_ROOT}/labels_dev" -mindepth 2 -maxdepth 2 \( -type f -o -type l \) -name '*.json' \
  -printf '%P\n' | sed 's/_std\.json$//; s/\.json$//' | sort > "${label_list}"

echo "acs_root=${ACS_ROOT}"
echo "audio_count=$(wc -l < "${audio_list}")"
echo "frame_dir_count=$(wc -l < "${frame_list}")"
echo "label_count=$(wc -l < "${label_list}")"

echo "audio_without_frame_dir=$(comm -23 "${audio_list}" "${frame_list}" | wc -l)"
comm -23 "${audio_list}" "${frame_list}" | sed -n '1,200p'

echo "audio_without_label=$(comm -23 "${audio_list}" "${label_list}" | wc -l)"
comm -23 "${audio_list}" "${label_list}" | sed -n '1,80p'

echo "label_without_audio=$(comm -23 "${label_list}" "${audio_list}" | wc -l)"
comm -23 "${label_list}" "${audio_list}" | sed -n '1,80p'

echo "label_without_frame_dir=$(comm -23 "${label_list}" "${frame_list}" | wc -l)"
comm -23 "${label_list}" "${frame_list}" | sed -n '1,200p'

echo "frame_without_audio=$(comm -13 "${audio_list}" "${frame_list}" | wc -l)"
comm -13 "${audio_list}" "${frame_list}" | sed -n '1,120p'

echo "by_split_audio"
cut -d/ -f1 "${audio_list}" | uniq -c

echo "by_split_frame"
cut -d/ -f1 "${frame_list}" | uniq -c

echo "by_split_label"
cut -d/ -f1 "${label_list}" | uniq -c
