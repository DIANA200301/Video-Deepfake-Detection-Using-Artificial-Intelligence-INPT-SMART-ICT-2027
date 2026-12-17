#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -f "$work/empty.mp4"; rmdir "$work"' EXIT
ffmpeg -loglevel error -f lavfi -i color=c=black:s=128x128:d=1:r=10 -c:v mpeg4 "$work/empty.mp4"
node tests/e2e.cjs "$work/empty.mp4"
