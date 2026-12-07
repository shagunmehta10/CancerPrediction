(async () => {
  try {
    const d = await api("/api/model"), m = d.metrics, c = m.confusion;
    const t = document.getElementById("tiles");
    [["Accuracy", pct(m.accuracy)], ["Sensitivity (recall)", pct(m.recall)], ["Specificity", pct(m.specificity)], ["Precision", pct(m.precision)], ["ROC AUC", m.roc_auc.toFixed(3)], ["5-fold CV accuracy", pct(m.cv_accuracy_mean) + " ± " + (m.cv_accuracy_std * 100).toFixed(1)]]
      .forEach(([l, v]) => t.append(el("div", { class: "tile" }, el("b", {}, v), el("span", {}, l))));
    const cm = document.getElementById("cm");
    const cell = (n, l, cls) => el("div", { class: cls }, el("b", {}, n), l);
    cm.append(el("div", { class: "h" }, ""), el("div", { class: "h" }, "Predicted benign"), el("div", { class: "h" }, "Predicted malignant"),
      el("div", { class: "h" }, "Actually benign"), cell(c.tn, "correct", "good"), cell(c.fp, "false alarm", "miss"),
      el("div", { class: "h" }, "Actually malignant"), cell(c.fn, "missed cancer", "miss"), cell(c.tp, "correct", "good"));
    document.getElementById("cmNote").textContent = "Trained " + fmtTime(d.trained_at) + " · scikit-learn " + d.sklearn_version + " · " + m.n_train + " training / " + m.n_test + " test cases (" + m.n_malignant_test + " malignant).";
    document.getElementById("fnTxt").textContent = c.fn + " of " + (c.fn + c.tp);
  } catch (e) { toast(e.message, true); }
})();
