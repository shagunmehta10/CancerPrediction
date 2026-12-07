const $ = id => document.getElementById(id);
let schema = null, loadedIdx = null, names = [];

async function init() {
  try { schema = await api("/api/schema"); } catch (e) { toast(e.message, true); return; }
  const sel = $("sample");
  for (let i = 0; i < schema.n_samples; i++) sel.append(el("option", { value: i }, "Test sample " + (i + 1)));
  const box = $("groups");
  schema.groups.forEach((g, gi) => {
    const fields = el("div", { class: "fields" });
    g.fields.forEach(f => {
      names.push(f.name);
      fields.append(el("div", {},
        el("label", { for: f.name, title: f.help }, f.label),
        el("input", { type: "number", id: f.name, step: "any", min: "0", inputmode: "decimal", oninput: onEdit }),
        el("div", { class: "hint" }, "typical " + (+f.min.toPrecision(3)) + " – " + (+f.max.toPrecision(3)))));
    });
    box.append(el("details", { class: "group", open: gi === 0 ? "" : null }, el("summary", {}, g.title), fields));
  });
  updateFilled();
}
const values = () => Object.fromEntries(names.map(n => [n, $(n).value]));
function updateFilled() {
  const n = names.filter(k => $(k).value !== "").length; $("filled").textContent = n + " / " + names.length + " values filled";
}
function onEdit(e) { loadedIdx = e.isTrusted ? null : loadedIdx; e.target.classList.remove("bad"); updateFilled(); }
function setValues(obj) { names.forEach(n => { $(n).value = obj[n]; $(n).classList.remove("bad"); }); updateFilled(); }

async function loadSample(i) {
  try { const r = await api("/api/sample/" + i); setValues(r.features); loadedIdx = i; $("sample").value = i; $("result").hidden = true; $("placeholder").hidden = false; toast("Loaded test sample " + (i + 1)); }
  catch (e) { toast(e.message, true); }
}
$("load").onclick = () => { const v = $("sample").value; v === "" ? toast("Choose a sample first", true) : loadSample(+v); };
$("random").onclick = () => loadSample(Math.floor(Math.random() * schema.n_samples));
$("fillAvg").onclick = () => { schema.groups.forEach(g => g.fields.forEach(f => ($(f.name).value = +f.mean.toPrecision(4)))); loadedIdx = null; $("sample").value = ""; updateFilled(); };
$("reset").onclick = () => { names.forEach(n => { $(n).value = ""; $(n).classList.remove("bad"); }); loadedIdx = null; $("sample").value = ""; $("result").hidden = true; $("placeholder").hidden = false; updateFilled(); };

$("analyze").onclick = async () => {
  const v = values(), missing = names.filter(n => v[n] === "");
  names.forEach(n => $(n).classList.toggle("bad", v[n] === ""));
  if (missing.length) {
    document.querySelectorAll("details.group").forEach(d => (d.open = true));
    toast(missing.length + " value(s) still empty — load a sample or fill them in.", true); return;
  }
  const btn = $("analyze"); btn.disabled = true; btn.textContent = "Analyzing…";
  try {
    const r = await api("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ features: v, sample_index: loadedIdx }) });
    show(r);
  } catch (e) { toast(e.message, true); }
  btn.disabled = false; btn.textContent = "Analyze";
};

function show(r) {
  $("placeholder").hidden = true; const out = $("result"); out.hidden = false; out.replaceChildren();
  const mal = r.prediction === "Malignant", pm = r.p_malignant * 100;
  out.append(
    el("div", { class: "muted small" }, "Model result"),
    el("div", { class: "verdict " + (mal ? "malignant" : "benign") }, mal ? "Malignant pattern" : "Benign pattern"),
    el("p", { class: "muted small" }, "A statistical pattern match on 30 numbers — not a diagnosis."),
    el("div", { class: "gauge", role: "img", "aria-label": "Probability of malignancy " + pct(r.p_malignant) },
      el("div", { class: "band", title: "Uncertain zone (35–65%)" }),
      el("div", { class: "pin", style: "left:0" }, pct(r.p_malignant))),
    el("div", { class: "gauge-ends" }, el("span", {}, "Benign"), el("span", {}, "dashed = uncertain zone"), el("span", {}, "Malignant")),
    el("div", { class: "probs" },
      el("div", { class: "prob b" }, el("b", {}, pct(r.p_benign)), "Benign probability"),
      el("div", { class: "prob m" }, el("b", {}, pct(r.p_malignant)), "Malignant probability")));
  requestAnimationFrame(() => (out.querySelector(".pin").style.left = Math.min(97, Math.max(3, pm)) + "%"));
  if (r.uncertain) out.append(el("div", { class: "callout" }, "The model is close to 50/50 here, so this result is weak evidence either way."));
  r.warnings.forEach(w => out.append(el("div", { class: "callout" }, "⚠ " + w)));
  if (r.dataset_label) {
    const ok = r.dataset_label === r.prediction;
    out.append(el("div", { class: "callout", style: "background:" + (ok ? "#e7e5fa;color:#2c2486" : "#fde4ec;color:#a3173f") },
      "The dataset's recorded label for test sample " + r.sample_no + " is ", el("b", {}, r.dataset_label), ok ? " — the model agrees." : " — the model got this one wrong."));
  }
  const mx = Math.max(...r.drivers.map(d => Math.abs(d.contribution)), 0.01);
  out.append(el("h3", { style: "margin-top:20px" }, "What pushed the result"),
    el("p", { class: "muted small", style: "margin:2px 0 8px" }, "Bars to the right push toward malignant, to the left toward benign."),
    ...r.drivers.map(d => el("div", { class: "driver" },
      el("div", {}, el("b", {}, d.label), el("span", { class: "muted" }, " = " + +d.value.toPrecision(4))),
      el("div", { class: "track", title: "log-odds contribution " + d.contribution }, el("i", { class: d.direction === "malignant" ? "m" : "b", style: "width:" + (Math.abs(d.contribution) / mx * 50) + "%" })))));
  out.append(el("p", { class: "muted small", style: "margin-top:14px" }, "Saved to ", el("a", { href: "/history" }, "history"), " as #" + r.id + "."));
}
init();
