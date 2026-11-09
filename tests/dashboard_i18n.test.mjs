import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import vm from "node:vm";

const assets = new URL("../src/dino_bot/dashboard_assets/", import.meta.url);
const code = readFileSync(new URL("i18n.js", assets), "utf8");
const catalogue = JSON.parse(code.match(/const japanese = (\{[\s\S]*?\});\n/)[1]);

function load({ browserLanguage = "zh-TW", saved = null, blockedStorage = false } = {}) {
  const storage = new Map(saved ? [["dino-dashboard-language", saved]] : []);
  const document = {
    documentElement: {},
    querySelectorAll: () => [],
    getElementById: () => ({}),
  };
  const context = vm.createContext({
    navigator: { language: browserLanguage }, document, Event,
    localStorage: {
      getItem(key) { if (blockedStorage) throw Error("blocked"); return storage.get(key); },
      setItem(key, value) { if (blockedStorage) throw Error("blocked"); storage.set(key, value); },
    },
    window: { dispatchEvent() {} },
  });
  vm.runInContext(code, context);
  return { i18n: context.window.DinoI18n, document, storage };
}

test("browser default, saved preference, persistence, and unavailable storage", () => {
  assert.equal(load({ browserLanguage: "ja-JP" }).i18n.locale, "ja");
  assert.equal(load({ browserLanguage: "en-US" }).i18n.locale, "zh-TW");
  assert.equal(load({ browserLanguage: "ja-JP", saved: "zh-TW" }).i18n.locale, "zh-TW");
  const { i18n, document, storage } = load();
  i18n.setLanguage("ja");
  assert.equal(document.documentElement.lang, "ja");
  assert.equal(storage.get("dino-dashboard-language"), "ja");
  assert.equal(i18n.t("培育控制中心"), "育成コントロールセンター");
  i18n.setLanguage("zh-TW");
  assert.equal(document.documentElement.lang, "zh-Hant");
  assert.equal(i18n.t("培育控制中心"), "培育控制中心");
  const privateMode = load({ browserLanguage: "ja-JP", blockedStorage: true });
  assert.equal(privateMode.i18n.locale, "ja");
  assert.doesNotThrow(() => privateMode.i18n.setLanguage("zh-TW"));
});

test("all static strings, dynamic keys, and interpolation placeholders have translations", () => {
  const html = readFileSync(new URL("index.html", assets), "utf8");
  const script = readFileSync(new URL("dashboard.js", assets), "utf8");
  const keys = [
    ...Array.from(html.matchAll(/data-i18n(?:-[\w-]+)?="([^"]+)"/g), (match) => match[1]),
    ...Array.from(script.matchAll(/\bt\("([^"]+)"/g), (match) => match[1]),
  ];
  for (const name of ["eventNames", "customWorkflowStageLabels", "statusStageLabels"]) {
    const block = script.match(new RegExp(`const ${name} = \\{([\\s\\S]*?)\\};`))[1];
    keys.push(...Array.from(block.matchAll(/:\s*"([^"]+)"/g), (match) => match[1]));
  }
  for (const key of keys) assert.ok(Object.hasOwn(catalogue, key), `Missing Japanese: ${key}`);
  for (const [source, translation] of Object.entries(catalogue)) {
    const placeholders = (value) => [...value.matchAll(/\{(\w+)\}/g)].map((match) => match[1]).sort();
    assert.deepEqual(placeholders(translation), placeholders(source), source);
    assert.ok(translation.trim(), `Empty translation: ${source}`);
  }
});

test("messages retain user data and unknown details while translating system text", () => {
  const { i18n } = load({ browserLanguage: "ja" });
  assert.equal(i18n.message("冷卻期間狩獵"), "クールダウン中に狩猟");
  assert.equal(i18n.message("低耗能計時等待，下次收蛋"), "省電力タイマーで待機中。次回：卵回収");
  assert.equal(i18n.message("正在啟動 hatch-hunt；等待 Port 8765 status API 驗證"),
    "hatch-hunt を起動中。ポート 8765 のステータス API 検証を待っています");
  assert.equal(i18n.message("找到 1 台:127.0.0.1:5555"), "デバイスが1台見つかりました：127.0.0.1:5555");
  assert.equal(i18n.message("game_stop_failed"), "ゲームを停止できませんでした");
  assert.equal(i18n.message("status port 8765 is already assigned"), "ステータスポート 8765 は割り当て済みです");
  assert.equal(i18n.message("new diagnostic details"), "new diagnostic details");
  assert.equal(i18n.message(undefined), "");
  const name = "攻擊 <script> $& {time}";
  assert.equal(i18n.t("已儲存實例：{name}", { name }), `インスタンスを保存しました：${name}`);
  assert.equal(i18n.message(`${name} 的遊戲與 Bot 已關閉`), `${name} のゲームと Bot を停止しました`);
  assert.equal(i18n.t("unknown key"), "unknown key");
  assert.equal(i18n.t("__proto__"), "__proto__");
});
