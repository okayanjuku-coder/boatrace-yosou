// 競艇予想ブックマークレット本体。
// ボートレース公式サイトのページ上で実行すると、そのブラウザで必要なページだけを
// 1秒以上の間隔をあけて読み込み、内容を予想アプリに送って結果を画面に表示する。
(async () => {
  const me = document.currentScript;
  const src = new URL(me.src);
  const API = src.origin;
  const KEY = src.searchParams.get("key") || "";
  const WINDOW = src.searchParams.get("window") || "45";

  const box = document.getElementById("boatpred-box") || document.createElement("div");
  box.id = "boatpred-box";
  box.style.cssText = "position:fixed;z-index:2147483647;top:8px;left:8px;right:8px;max-height:92vh;overflow:auto;" +
    "background:#fff;color:#1d2430;border:2px solid #0f766e;border-radius:10px;padding:12px;font:14px/1.6 system-ui,sans-serif;box-shadow:0 4px 20px rgba(0,0,0,.25)";
  document.body.appendChild(box);
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const show = (html) => { box.innerHTML = '<div style="text-align:right"><button id="boatpred-close">閉じる</button></div>' + html;
    document.getElementById("boatpred-close").onclick = () => box.remove(); };

  if (!/(^|\.)boatrace\.jp$/.test(location.hostname)) {
    show("<b>ボートレース公式サイト(boatrace.jp)のページを開いてから実行してください。</b>");
    return;
  }

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  // ページから必要な部分(表と気象情報)だけを取り出して送る
  const page = async (path) => {
    await sleep(1000);
    const res = await fetch(path, { credentials: "same-origin" });
    if (!res.ok) throw new Error(`${path} を開けませんでした (${res.status})`);
    const doc = new DOMParser().parseFromString(await res.text(), "text/html");
    return "<html><body>" + [...doc.querySelectorAll("div.table1, .weather1, .heading2_title")]
      .map((e) => e.outerHTML).join("\n") + "</body></html>";
  };
  const post = async (path, body) => {
    const res = await fetch(`${API}${path}?key=${encodeURIComponent(KEY)}`, {
      method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || data.error || `予想アプリのエラー (${res.status})`);
    return data;
  };
  const hd = new Date().toLocaleString("sv-SE", { timeZone: "Asia/Tokyo" }).slice(0, 10).replace(/-/g, "");

  try {
    show("本日のレース一覧を読み込んでいます…");
    const plan = await post("/api/plan", { index_html: await page(`/owpc/pc/race/index?hd=${hd}`), window: Number(WINDOW) });

    const results = [];
    for (const r of plan.pending_results || []) {
      show(`前に予想したレースの結果を確認しています… ${r.jcd}場 ${r.rno}R`);
      results.push({ ...r, raceresult: await page(`/owpc/pc/race/raceresult?rno=${r.rno}&jcd=${r.jcd}&hd=${r.hd}`) });
    }
    const stats = results.length ? await post("/api/settle", { results }) : null;

    if (!plan.races.length) {
      show(`<b>今から${esc(WINDOW)}分以内に締切のレースはありません。</b>`);
      return;
    }
    const races = [];
    for (const [i, r] of plan.races.entries()) {
      show(`読み込み中 ${i + 1}/${plan.races.length}: ${esc(r.venue)} ${r.rno}R`);
      const q = `rno=${r.rno}&jcd=${r.jcd}&hd=${hd}`;
      races.push({ jcd: r.jcd, rno: r.rno,
        racelist: await page(`/owpc/pc/race/racelist?${q}`),
        beforeinfo: await page(`/owpc/pc/race/beforeinfo?${q}`),
        odds2tf: await page(`/owpc/pc/race/odds2tf?${q}`),
        odds3f: await page(`/owpc/pc/race/odds3f?${q}`) });
    }
    show("予想を計算しています…");
    const out = await post("/api/analyze", { hd, races });

    let html = `<h3 style="margin:0 0 6px">競艇予想(1日${out.daily_budget}円まで)</h3>`;
    html += `<p id="boatpred-summary" style="font-weight:700;background:#f0fdfa;padding:8px;border-radius:8px">${esc(out.summary)}</p>`;
    for (const r of out.races) {
      html += `<div style="border-top:1px solid #e5e7eb;padding:6px 0"><b>${esc(r.venue)} ${r.rno}R</b> 締切 ${esc(r.deadline || "")}` +
        ` <span style="color:#fff;background:${r.decision === "買う" ? "#0f766e" : "#9ca3af"};border-radius:999px;padding:0 8px">${esc(r.decision || "見送り")}</span>`;
      if (r.error) html += `<div>${esc(r.error)}</div>`;
      if (r.decision === "買う") html += r.picks.map((p) =>
        `<div>・${esc(p.label)} ${esc(p.combo)} ${p.stake}円(オッズ${p.odds} / 的中${(p.prob * 100).toFixed(1)}% / 期待値${p.ev.toFixed(2)})</div>`).join("");
      else if (r.note) html += `<div style="color:#6b7280">${esc(r.note)}</div>`;
      if (r.boats) html += `<div style="color:#6b7280;font-size:12px">1着確率: ` +
        r.boats.map((b) => `${b.boat}号艇 ${(b.win_prob * 100).toFixed(0)}%`).join(" / ") + "</div>";
      html += "</div>";
    }
    if (stats && stats.total_stake) html += `<p>おすすめどおりの成績: 購入${stats.total_stake}円 → 払戻${stats.total_payout}円(回収率${(stats.roi * 100).toFixed(1)}%)</p>`;
    html += `<p style="color:#6b7280;font-size:12px">${esc(out.disclaimer)}</p>`;
    show(html);
  } catch (e) {
    show(`<b>うまくいきませんでした:</b> ${esc(e.message)}`);
  }
})();
