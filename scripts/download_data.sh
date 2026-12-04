#!/usr/bin/env bash
# Spider 2.0-lite local SQLite subset: questions/gold from GitHub + the SQLite DBs (~450 MB zip).
# Not needed if data/spider2 was already copied in (it was, from CS621-GraphRAG-Test).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
[ -d data/spider2 ] || git clone --depth 1 https://github.com/xlang-ai/Spider2.git data/spider2
DB_DIR=data/spider2/spider2-lite/resource/databases/spider2-localdb
if [ ! -f "$DB_DIR/f1.sqlite" ]; then
  mkdir -p "$DB_DIR"
  gdown 1coEVsCZq-Xvj9p2TnhBFoFTsY-UoYGmG -O data/local_sqlite.zip
  unzip -q -o data/local_sqlite.zip -d "$DB_DIR"
  rm -f data/local_sqlite.zip
  find "$DB_DIR" -name '._*' -delete
  rm -rf "$DB_DIR/__MACOSX"
fi
echo "Spider 2.0-lite ready at data/spider2/spider2-lite"
