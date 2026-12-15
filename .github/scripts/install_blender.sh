#!/usr/bin/env bash
set -euo pipefail

destination="${1:-$HOME/blender}"
archive="$(mktemp --suffix=.tar.xz)"
trap 'rm -f -- "$archive"' EXIT
filename="blender-4.5.0-linux-x64.tar.xz"
checksum="1188b95cc12321c770b631939f7c25a096910b6f884a990bf9c0f62d52b38aec"
verified=false

for base in \
  "https://download.blender.org/release/Blender4.5" \
  "https://mirrors.dotsrc.org/blender/release/Blender4.5" \
  "https://mirrors.ocf.berkeley.edu/blender/release/Blender4.5"; do
  if curl --fail --location --retry 1 --retry-max-time 60 \
    --connect-timeout 20 --max-time 180 "$base/$filename" -o "$archive"; then
    if echo "$checksum  $archive" | sha256sum --check; then
      verified=true
      break
    fi
    echo "::warning::Blender archive checksum mismatch from $base; trying next mirror."
  else
    echo "::warning::Blender archive download failed from $base; trying next mirror."
  fi
done

if [ "$verified" != true ]; then
  echo "::error::No Blender source supplied the expected checksum-verified archive."
  exit 1
fi

mkdir -p "$destination"
tar -xJf "$archive" --strip-components=1 -C "$destination"
