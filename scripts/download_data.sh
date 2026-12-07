#!/usr/bin/env bash
# Download raw datasets into data/raw and verify checksums.
# KuaiRand-Pure (CC BY-SA 4.0) and Amazon Beauty 5-core are already committed to this repo;
# MovieLens-1M is NOT redistributed here (its license forbids redistribution), so fetch it with this script.
set -euo pipefail
cd "$(dirname "$0")/../data/raw"

fetch() {  # fetch <dest> <md5> <url> [<fallback-url>...]
  local dest=$1 md5=$2; shift 2
  if [[ -f $dest ]] && echo "$md5  $dest" | md5sum -c --quiet 2>/dev/null; then echo "ok  $dest"; return; fi
  mkdir -p "$(dirname "$dest")"
  for url in "$@"; do
    echo "get $dest <- $url"
    if curl -fL --retry 3 -o "$dest.part" "$url" && echo "$md5  $dest.part" | md5sum -c --quiet; then
      mv "$dest.part" "$dest"; echo "ok  $dest"; return
    fi
  done
  echo "FAILED $dest" >&2; return 1
}

# MovieLens-1M: official GroupLens release (Zenodo record 14467693 is a byte-identical mirror, same md5)
fetch ml-1m/ml-1m.zip c4d9eecfca2ab87c1945afe126590906 \
  https://files.grouplens.org/datasets/movielens/ml-1m.zip \
  "https://zenodo.org/records/14467693/files/ml-1m.zip?download=1"
# KuaiRand-Pure (https://kuairand.com, Zenodo record 10439422)
fetch kuairand-pure/KuaiRand-Pure.tar.gz 0820331067a3784d9691136f772b35a7 \
  "https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz?download=1"
# Amazon Beauty (McAuley et al. 2014/2015) 5-core reviews
fetch amazon-beauty/reviews_Beauty_5.json.gz 5d2ccdcd86641efcfbae344317c10829 \
  https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz
# Full Beauty metadata (95 MB, optional: a copy filtered to the 12,101 5-core items is committed)
if [[ ${FULL_META:-0} == 1 ]]; then
  fetch amazon-beauty/meta_Beauty.json.gz f018e35b6c0d58f9737f0556af0cfb1e \
    https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/meta_Beauty.json.gz
fi
