#!/usr/bin/env bash
# 打包 macOS 發佈資料夾與 ZIP(預設輸出到 ~/Downloads)。
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
# 版號的唯一來源;pyproject.toml 以 dynamic version 讀同一行。
version="$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "${project_root}/src/dino_bot/__init__.py")"
if [[ -z "${version}" ]]; then
  echo "找不到版號:src/dino_bot/__init__.py 的 __version__" >&2
  exit 1
fi
output_root="${1:-${HOME}/Downloads}"
package_root="${output_root}/DinoMutantBot-v${version}-macOS"
package_app="${package_root}/app"

rm -rf "${package_root}" "${package_root}.zip"
mkdir -p "${package_app}/scripts"

cp -a \
  "${project_root}/main.py" \
  "${project_root}/capture.py" \
  "${project_root}/detector.py" \
  "${project_root}/planner.py" \
  "${project_root}/action.py" \
  "${project_root}/verify.py" \
  "${project_root}/config.py" \
  "${project_root}/pyproject.toml" \
  "${project_root}/README.md" \
  "${project_root}/src" \
  "${project_root}/assets" \
  "${package_app}/"
# macOS 包的預設設定即 Mac 版設定(BlueStacks Air 的 ADB 5555)。
cp -a "${project_root}/config-mac.json" "${package_app}/config.json"

# 多實例清單與各實例的 root。每個實例要有自己的 config 與素材,logs、資料庫與
# 截圖才會分開;實例 config 只放覆寫值,其餘自動疊加 app/config.json。
cp -a "${project_root}/instances.json" "${package_root}/instances.json"
package_s9="${package_root}/instances/s9"
mkdir -p "${package_s9}"
cp -a "${project_root}/instances/s9/config-mac.json" "${package_s9}/config.json"
cp -a "${project_root}/assets" "${package_s9}/assets"
package_s13="${package_root}/instances/s13"
mkdir -p "${package_s13}"
cp -a "${project_root}/instances/s13/config-mac.json" "${package_s13}/config.json"
cp -a "${project_root}/assets" "${package_s13}/assets"

cp -a \
  "${project_root}/scripts/macos/install-macos-runtime.sh" \
  "${project_root}/scripts/macos/control-macos.py" \
  "${project_root}/scripts/macos/run-macos.sh" \
  "${package_app}/scripts/"

cp -a "${project_root}/scripts/macos/start-bot.command" "${package_root}/start-bot.command"
cp -a "${project_root}/scripts/macos/stop-bot.command" "${package_root}/stop-bot.command"
cp -a "${project_root}/使用教學.md" "${package_root}/使用教學.md"
cp -a "${project_root}/新手啟動指南.md" "${package_root}/新手啟動指南.md"
cp -a "${project_root}/CHANGELOG.md" "${package_root}/CHANGELOG.md"

# 儀表板啟動器(套件版:venv 建在 app/.venv,第一次啟動會自動安裝)。
cat >"${package_root}/start-dashboard.command" <<'LAUNCHER'
#!/bin/bash
set -euo pipefail
runtime_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
app_root="${runtime_root}/app"
runtime_python="${app_root}/.venv/bin/python"

if ! "${app_root}/scripts/install-macos-runtime.sh" --check >/dev/null 2>&1; then
  echo "macOS 執行環境尚未完成安裝或缺少套件，正在安裝／修復……"
  "${app_root}/scripts/install-macos-runtime.sh"
fi

cd "${app_root}"
echo "猛龍計畫儀表板正在啟動：http://127.0.0.1:8780"
echo "(關閉本視窗或按 Ctrl+C 即停止儀表板)"
exec "${runtime_python}" "${app_root}/main.py" \
  --config "${app_root}/config.json" dashboard --port 8780 --open-browser
LAUNCHER
chmod +x "${package_root}/start-dashboard.command"

find "${package_root}" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
# Editable installs leave generated metadata beside src; regenerate it on
# installation rather than shipping the development environment's old version.
find "${package_root}" -name "*.egg-info" -type d -prune -exec rm -rf {} + 2>/dev/null || true
# 一個 venv 內部記的是絕對路徑,複製到新版資料夾就失效:python 還在,但
# cv2 匯入失敗、連 pip 都不見了,啟動器又因為 .venv 存在而跳過重建。
# 一律移除,讓啟動器照它原本的設計去偵測並重新安裝。
find "${package_root}" -name ".venv" -type d -prune -exec rm -rf {} + 2>/dev/null || true
find "${package_root}" -name ".DS_Store" -delete 2>/dev/null || true

if command -v zip >/dev/null 2>&1; then
  (cd "${output_root}" && zip -qr "DinoMutantBot-v${version}-macOS.zip" "DinoMutantBot-v${version}-macOS")
elif command -v python3 >/dev/null 2>&1; then
  (cd "${output_root}" && python3 -m zipfile -c "DinoMutantBot-v${version}-macOS.zip" "DinoMutantBot-v${version}-macOS")
else
  echo "Neither zip nor python3 is available to create the release archive." >&2
  exit 1
fi
echo "已打包:${package_root}"
echo "已打包:${package_root}.zip"
