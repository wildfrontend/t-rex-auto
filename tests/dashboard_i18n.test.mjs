import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import vm from "node:vm";

const assets = new URL("../src/dino_bot/dashboard_assets/", import.meta.url);
const code = readFileSync(new URL("i18n.js", assets), "utf8");
const catalogues = {
  ja: JSON.parse(code.match(/const japanese = (\{[\s\S]*?\});\n/)[1]),
  ko: JSON.parse(code.match(/const korean = (\{[\s\S]*?\});\n/)[1]),
};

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
  assert.equal(load({ browserLanguage: "ko-KR" }).i18n.locale, "ko");
  assert.equal(load({ browserLanguage: "en-US" }).i18n.locale, "zh-TW");
  assert.equal(load({ browserLanguage: "ja-JP", saved: "zh-TW" }).i18n.locale, "zh-TW");
  assert.equal(load({ browserLanguage: "ja-JP", saved: "ko" }).i18n.locale, "ko");
  const { i18n, document, storage } = load();
  i18n.setLanguage("ja");
  assert.equal(document.documentElement.lang, "ja");
  assert.equal(storage.get("dino-dashboard-language"), "ja");
  assert.equal(i18n.t("培育控制中心"), "育成コントロールセンター");
  i18n.setLanguage("ko");
  assert.equal(document.documentElement.lang, "ko");
  assert.equal(storage.get("dino-dashboard-language"), "ko");
  assert.equal(i18n.t("培育控制中心"), "육성 제어 센터");
  i18n.setLanguage("zh-TW");
  assert.equal(document.documentElement.lang, "zh-Hant");
  assert.equal(i18n.t("培育控制中心"), "培育控制中心");
  const privateMode = load({ browserLanguage: "ja-JP", blockedStorage: true });
  assert.equal(privateMode.i18n.locale, "ja");
  assert.doesNotThrow(() => privateMode.i18n.setLanguage("zh-TW"));
  const koreanPrivateMode = load({ browserLanguage: "ko-KR", blockedStorage: true });
  assert.equal(koreanPrivateMode.i18n.locale, "ko");
  assert.doesNotThrow(() => koreanPrivateMode.i18n.setLanguage("ja"));
});

for (const [locale, catalogue] of Object.entries(catalogues)) {
  test(`${locale}: all static strings, dynamic keys, and interpolation placeholders have translations`, () => {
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
    assert.match(html, new RegExp(`<option value="${locale}">`));
    assert.deepEqual(Object.keys(catalogue).sort(), Object.keys(catalogues.ja).sort());
    for (const key of keys) assert.ok(Object.hasOwn(catalogue, key), `Missing ${locale}: ${key}`);
    for (const [source, translation] of Object.entries(catalogue)) {
      const placeholders = (value) => [...value.matchAll(/\{(\w+)\}/g)].map((match) => match[1]).sort();
      assert.deepEqual(placeholders(translation), placeholders(source), source);
      assert.ok(translation.trim(), `Empty translation: ${source}`);
    }
  });
}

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

test("Korean translates nested API messages and preserves user data", () => {
  const { i18n } = load({ browserLanguage: "ko-KR" });
  assert.equal(i18n.message("冷卻期間狩獵"), "쿨타임 동안 사냥");
  assert.equal(i18n.message("低耗能計時等待，下次收蛋"), "절전 타이머 대기 중, 다음 작업: 알 수집");
  assert.equal(i18n.message("正在啟動 custom-workflow；等待 Port 8765 status API 驗證"),
    "custom-workflow 시작 중, 포트 8765의 상태 API 검증 대기 중");
  assert.equal(i18n.message("找到 1 台:127.0.0.1:5555"), "기기 1대를 찾았습니다: 127.0.0.1:5555");
  assert.equal(i18n.message("game_stop_failed"), "게임 종료 실패");
  assert.equal(i18n.message("status port 8765 is already assigned"), "상태 포트 8765: 이미 할당됨");
  assert.equal(i18n.message("Bot 啟動要求仍在處理中：尚無詳細狀態"),
    "Bot 시작 요청을 처리 중입니다: 상세 상태 정보 없음");
  assert.equal(i18n.message("action not verified: hatch_cooldown_boost_ready; retry later"),
    "가속 작업 hatch_cooldown_boost_ready 검증에 실패했습니다. 나중에 다시 시도합니다");
  const name = "攻擊 <script> $& {time}";
  assert.equal(i18n.t("已儲存實例：{name}", { name }), `인스턴스 저장 완료: ${name}`);
  assert.equal(i18n.message(`${name} 的遊戲與 Bot 已關閉`), `${name}의 게임과 Bot을 종료했습니다`);
  assert.equal(i18n.message("new diagnostic details"), "new diagnostic details");
  assert.equal(i18n.message(undefined), "");
  assert.equal(i18n.t("unknown key"), "unknown key");
  assert.equal(i18n.t("__proto__"), "__proto__");
});
