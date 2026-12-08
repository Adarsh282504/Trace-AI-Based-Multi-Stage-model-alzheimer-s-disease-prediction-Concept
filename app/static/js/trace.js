/* Trace UI behaviour. Positions are set through the CSS object model, which the strict CSP allows. */
(function () {
  "use strict";
  var pct = function (v) { return Math.max(0, Math.min(1, v)) * 100 + "%"; };

  // Score ruler: shaded borderline zone, screening line, and the patient's mark.
  document.querySelectorAll(".ruler").forEach(function (r) {
    var score = parseFloat(r.dataset.score), thr = parseFloat(r.dataset.thr), half = parseFloat(r.dataset.half);
    var zone = r.querySelector(".ruler-zone"), line = r.querySelector(".ruler-line"), mark = r.querySelector(".ruler-mark");
    zone.style.left = pct(thr - half);
    zone.style.width = (Math.min(1, thr + half) - Math.max(0, thr - half)) * 100 + "%";
    line.style.left = pct(thr);
    requestAnimationFrame(function () { mark.style.left = pct(score); });
  });

  // Diverging factor bars.
  document.querySelectorAll(".diverge").forEach(function (d) {
    var delta = parseFloat(d.dataset.delta), max = parseFloat(d.dataset.max) || 1;
    d.querySelector("i").style.width = (Math.abs(delta) / max) * 50 + "%";
  });

  // Assessment form: fill gauge, enable submit at the minimum, soft range hints.
  var form = document.querySelector("form[data-total]");
  if (!form) return;
  var total = +form.dataset.total, need = +form.dataset.min;
  var segs = form.querySelectorAll(".seg"), countEl = form.querySelector("[data-filled]"),
      needEl = form.querySelector("[data-need]"), buttons = form.querySelectorAll("[data-submit]");
  var names = {};
  form.querySelectorAll("input[name], select[name]").forEach(function (el) {
    if (el.name !== "csrf_token") names[el.name] = true;
  });

  function isFilled(name) {
    var els = form.querySelectorAll('[name="' + name + '"]');
    if (!els.length) return false;
    if (els[0].type === "radio") {
      var c = form.querySelector('[name="' + name + '"]:checked');
      return !!c && c.value !== "";
    }
    return els[0].value.trim() !== "";
  }
  function refresh() {
    var filled = Object.keys(names).filter(isFilled).length;
    countEl.textContent = filled;
    segs.forEach(function (s, i) { s.classList.toggle("on", i < filled); });
    var ok = filled >= need;
    needEl.textContent = ok ? "Enough for a score." : (need - filled) + " more needed for a score.";
    buttons.forEach(function (b) { b.disabled = !ok; });
  }
  function soft(el) {
    var note = form.querySelector('[data-soft-for="' + el.name + '"]');
    if (!note || el.type !== "number") return;
    var v = parseFloat(el.value), lo = parseFloat(el.dataset.min), hi = parseFloat(el.dataset.max);
    if (!isNaN(v) && (v < lo || v > hi)) {
      note.textContent = "Outside the training range (" + lo + " to " + hi + "). The score will be less reliable.";
      note.hidden = false;
    } else { note.hidden = true; }
  }
  form.addEventListener("input", function (e) { soft(e.target); refresh(); });
  form.addEventListener("change", refresh);
  form.querySelectorAll('input[type="number"]').forEach(soft);
  refresh();
})();
