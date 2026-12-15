#!/usr/bin/env bash
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
test -f /etc/apt/sources.list.d/ubuntu.sources
sources=$(mktemp --suffix=.sources)
trap 'rm -f "$sources"' EXIT
# Some hosted runners received the 76 MB dependency set extremely slowly from Azure's mirror.
sed 's|http://azure.archive.ubuntu.com/ubuntu|https://archive.ubuntu.com/ubuntu|g' \
  /etc/apt/sources.list.d/ubuntu.sources > "$sources"
options=(
  -o Acquire::Retries=2
  -o Acquire::http::Timeout=30
  -o Acquire::https::Timeout=30
  -o DPkg::Lock::Timeout=60
  -o "Dir::Etc::sourcelist=$sources"
  -o Dir::Etc::sourceparts=-
)
# Only Ubuntu archives are needed; unrelated runner package feeds must not block video jobs.
sudo --preserve-env=DEBIAN_FRONTEND timeout 180 apt-get "${options[@]}" update
sudo --preserve-env=DEBIAN_FRONTEND timeout 300 apt-get "${options[@]}" install \
  -y --no-install-recommends ffmpeg fonts-noto-core
ffmpeg -version
fc-match 'Noto Sans Devanagari'
