const $ = id => document.getElementById(id);
async function load() {
  try {
    const { rows, stats } = await api("/api/history");
    const t = $("tiles"); t.replaceChildren();
    const acc = stats.graded ? Math.round(stats.correct / stats.graded * 100) + "%" : "—";
    [["Analyses", stats.total], ["Malignant results", stats.malignant], ["Uncertain results", stats.uncertain], ["Agreement with dataset", acc]]
      .forEach(([l, v]) => t.append(el("div", { class: "tile" }, el("b", {}, v), el("span", {}, l))));
    const body = $("rows"); body.replaceChildren();
    if (!rows.length) body.append(el("tr", {}, el("td", { colspan: 6, class: "muted" }, "Nothing yet — run an analysis on the Predict page.")));
    rows.forEach(r => body.append(el("tr", {},
      el("td", {}, fmtTime(r.ts)),
      el("td", {}, r.source === "sample" ? "Test sample " + r.sample_no : "Manual entry"),
      el("td", {}, el("span", { class: "pill " + (r.prediction === "Malignant" ? "m" : "b") }, r.prediction), r.uncertain ? el("span", { class: "muted small" }, "  uncertain") : null),
      el("td", {}, pct(r.p_malignant)),
      el("td", {}, r.dataset_label ? el("span", { class: "pill " + (r.dataset_label === r.prediction ? "n" : "m") }, r.dataset_label + (r.dataset_label === r.prediction ? " ✓" : " ✗")) : "—"),
      el("td", {}, el("button", { class: "ghost", "aria-label": "Delete run " + r.id, onclick: () => del(r.id) }, "Delete")))));
  } catch (e) { toast(e.message, true); }
}
async function del(id) { try { await api("/api/history/" + id, { method: "DELETE" }); load(); } catch (e) { toast(e.message, true); } }
$("clear").onclick = async () => { if (!confirm("Delete the whole history?")) return; try { const r = await api("/api/history", { method: "DELETE" }); toast(r.deleted + " rows deleted"); load(); } catch (e) { toast(e.message, true); } };
$("csv").onclick = async () => {
  try { const blob = await (await api("/api/history.csv")).blob(); const a = el("a", { href: URL.createObjectURL(blob), download: "prediction_history.csv" }); document.body.append(a); a.click(); a.remove(); }
  catch (e) { toast(e.message, true); }
};
load();
