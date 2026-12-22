#!/usr/bin/env bash
# Run once before sam3_server.py. Reuses build/ if the library is already there.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

if [ ! -f build/libsam3.so ]; then
  git submodule update --init --recursive
  cuda=OFF; command -v nvcc >/dev/null && cuda=ON
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DSAM3_CUDA=$cuda -DSAM3_BUILD_EXAMPLES=OFF
  cmake --build build -j "$(nproc)"
fi
g++ -O2 -std=c++14 -shared -fPIC -DSAM3_SHARED sam3_shim.cpp -I. -Iggml/include \
  -Lbuild -lsam3 -Wl,-rpath,'$ORIGIN' -o build/libsam3shim.so
echo "Done."
