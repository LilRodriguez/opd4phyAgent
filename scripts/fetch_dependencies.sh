#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mkdir -p "$ROOT/deps"
fetch() {
 local name=$1 url=$2 revision=$3
 if [ ! -d "$ROOT/deps/$name/.git" ]; then git clone --no-checkout "$url" "$ROOT/deps/$name"; fi
 git -C "$ROOT/deps/$name" checkout --detach "$revision"
}
fetch verl https://github.com/verl-project/verl.git 8df5baeed0f5ecdd7f870d83bc3d79194816e2a9
if git -C "$ROOT/deps/verl" apply --check "$ROOT/patches/verl-memory.patch"; then
 git -C "$ROOT/deps/verl" apply "$ROOT/patches/verl-memory.patch"
else
 git -C "$ROOT/deps/verl" apply --reverse --check "$ROOT/patches/verl-memory.patch"
fi
fetch RPent https://github.com/RLinf/RPent.git 0e406bb96d670d0c18a4cea9a6ea047119661d19
fetch LIBERO https://github.com/Lifelong-Robot-Learning/LIBERO.git 8f1084e3132a39270c3a13ebe37270a43ece2a01
