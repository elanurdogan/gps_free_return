#!/usr/bin/env bash
# Test dünyasını başlatır. Varsayılan: grafik arayüzüyle. --headless: arayüzsüz (yalnızca sunucu + kamera).
cd "$(dirname "$0")/.."
export GZ_SIM_RESOURCE_PATH="$PWD/models${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}"
if [ "${1:-}" = "--headless" ]; then
  exec gz sim -s -r --headless-rendering -v 2 worlds/test_world.sdf
else
  exec gz sim -r -v 2 worlds/test_world.sdf
fi
