/* PATES App charts: a reusable inline-SVG time-series chart and a sparkline. */
(function () {
  "use strict";
  const ns = (window.PATES = window.PATES || {});
  const SVG_NS = "http://www.w3.org/2000/svg";

  function svg(tag, attrs, text) {
    const node = document.createElementNS(SVG_NS, tag);
    Object.entries(attrs || {}).forEach(([k, v]) => node.setAttribute(k, String(v)));
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function niceTicks(max, count) {
    const top = max > 0 ? max : 1;
    const raw = top / count;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw * 0.999) || raw;
    const ticks = [];
    for (let v = 0; v <= top + step * 0.999; v += step) ticks.push(Number(v.toPrecision(12)));
    return ticks;
  }

  /**
   * Y-axis ticks: the axis top is max * 1.05 and the step (1, 2, 2.5 or 5 x 10^k)
   * gives 4-6 ticks (including 0) with the least space above the highest tick.
   */
  function yScale(max, maxTicks) {
    const most = maxTicks || 6;
    const least = Math.min(4, most - 1);
    const top = (max > 0 ? max : 1) * 1.05;
    let best = null;
    const k0 = Math.floor(Math.log10(top));
    for (let k = k0 - 2; k <= k0 + 1; k += 1) {
      [1, 2, 2.5, 5].forEach((m) => {
        const step = m * Math.pow(10, k);
        const n = Math.floor(top / step + 1e-9) + 1;
        const gap = top - (n - 1) * step;
        if (n >= least && n <= most && (!best || gap < best.gap - 1e-12)) best = { step, n, gap };
      });
    }
    if (!best) return { top, ticks: niceTicks(top, 4).filter((v) => v <= top) };
    const ticks = [];
    for (let i = 0; i < best.n; i += 1) ticks.push(Number((i * best.step).toPrecision(12)));
    return { top, ticks };
  }

  /** Block-aggregate a series: mean, or max when `how` is "max"; nulls are skipped. */
  function aggregate(values, block, how) {
    if (block <= 1) return values.slice();
    const out = [];
    for (let i = 0; i < values.length; i += block) {
      let acc = how === "max" ? -Infinity : 0;
      let n = 0;
      for (let j = i; j < Math.min(i + block, values.length); j += 1) {
        const v = values[j];
        if (v === null || v === undefined) continue;
        acc = how === "max" ? Math.max(acc, v) : acc + v;
        n += 1;
      }
      out.push(n ? (how === "max" ? acc : acc / n) : null);
    }
    return out;
  }

  /** Small grey trend line (no axes) resampled to about `points` points. */
  function sparkline(values, points) {
    const root = svg("svg", { class: "spark", viewBox: "0 0 100 28", preserveAspectRatio: "none", "aria-hidden": "true" });
    const clean = (values || []).filter((v) => v !== null);
    if (clean.length < 2) return root;
    const block = Math.max(1, Math.ceil(values.length / (points || 24)));
    const data = aggregate(values, block, "mean");
    const max = Math.max(...data.filter((v) => v !== null), 1e-12);
    let d = "";
    data.forEach((v, i) => {
      if (v === null) return;
      const x = (i / Math.max(1, data.length - 1)) * 100;
      const y = 26 - (v / max) * 24;
      d += (d ? "L" : "M") + x.toFixed(1) + " " + y.toFixed(1);
    });
    root.appendChild(svg("path", { d }));
    return root;
  }

  /**
   * Draw one time-series chart into `box` and return {setCursor, index}.
   * Lines take CSS colour expressions so a theme switch needs no redraw.
   */
  function timeSeries(box, o) {
    box.replaceChildren();
    const title = document.createElement("p");
    title.className = "chart-title";
    title.textContent = o.title;
    box.appendChild(title);
    const W = Math.max(320, box.clientWidth || 720);
    const H = o.height;
    const m = { l: 56, r: 16, t: 20, b: o.showX ? 40 : 24 };
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;
    const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": o.title });
    box.appendChild(root);
    const time = o.time || [];
    const visible = (o.lines || []).filter((l) => !o.hidden.has(l.key));
    if (!o.lines || !time.length) {
      root.appendChild(svg("text", { x: W / 2, y: H / 2, "text-anchor": "middle", class: "empty-text" }, o.emptyText));
      return { setCursor() {}, setMarker() {}, size: 0 };
    }
    let ymax = o.refLine ? o.refLine.value : 0;
    visible.forEach((l) => l.values.forEach((v) => { if (v !== null && v > ymax) ymax = v; }));
    const ys = yScale(ymax, o.maxTicks);
    const yt = ys.ticks;
    const ytop = ys.top;
    const xmax = o.xMax;
    const xt = niceTicks(xmax, Math.max(3, Math.round(pw / 110))).filter((v) => v <= xmax + 1e-9);
    const X = (v) => m.l + (v / xmax) * pw;
    const Y = (v) => m.t + ph - (v / ytop) * ph;

    yt.forEach((v) => {
      root.appendChild(svg("line", { x1: m.l, x2: m.l + pw, y1: Y(v), y2: Y(v), class: v === 0 ? "base" : "grid" }));
      root.appendChild(svg("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, o.tick(v)));
    });
    xt.forEach((v) => root.appendChild(svg("text", { x: X(v), y: m.t + ph + 16, "text-anchor": "middle" }, o.tick(v))));
    if (o.showX) {
      root.appendChild(svg("text", { x: m.l + pw / 2, y: H - 4, "text-anchor": "middle" }, o.xTitle));
    }
    if (o.vline && o.vline.x > 0 && o.vline.x < xmax) {
      const x = X(o.vline.x);
      root.appendChild(svg("line", { x1: x, x2: x, y1: m.t - 14, y2: m.t + ph, class: "ref" }));
      root.appendChild(svg("text", { x: x - 4, y: m.t - 6, "text-anchor": "end", class: "ref-label" }, o.vline.label));
    }
    if (o.refLine) {
      root.appendChild(svg("line", { x1: m.l, x2: m.l + pw, y1: Y(o.refLine.value), y2: Y(o.refLine.value), class: "ref" }));
      root.appendChild(svg("text", { x: m.l + pw, y: Y(o.refLine.value) - 5, "text-anchor": "end", class: "ref-label" }, o.refLine.label));
    }
    visible.forEach((l) => {
      let d = "";
      let pen = false;
      let first = null;
      let last = null;
      l.values.forEach((v, i) => {
        if (v === null) { pen = false; return; }
        d += (pen ? "L" : "M") + X(time[i]).toFixed(1) + " " + Y(v).toFixed(1);
        pen = true;
        if (first === null) first = i;
        last = i;
      });
      if (l.area && first !== null) {
        const area = svg("path", { d: `${d}L${X(time[last]).toFixed(1)} ${Y(0)}L${X(time[first]).toFixed(1)} ${Y(0)}Z` });
        area.style.fill = l.color;
        area.style.fillOpacity = "0.1";
        root.appendChild(area);
      }
      const path = svg("path", { d, class: "line" });
      path.style.stroke = l.color;
      if (l.dash) path.style.strokeDasharray = "6 4";
      root.appendChild(path);
    });

    const cursor = svg("line", { y1: m.t, y2: m.t + ph, class: "cursor", visibility: "hidden" });
    const marker = svg("line", { y1: m.t, y2: m.t + ph, class: "marker", visibility: "hidden" });
    const overlay = svg("rect", { x: m.l, y: m.t, width: pw, height: ph, fill: "transparent", class: "overlay" });
    root.appendChild(marker);
    root.appendChild(cursor);
    root.appendChild(overlay);
    root.setAttribute("tabindex", "0");
    const tip = document.createElement("div");
    tip.className = "tooltip";
    tip.hidden = true;
    box.appendChild(tip);
    let current = null;

    function setCursor(i, showTip) {
      current = i;
      if (i === null || i === undefined) {
        cursor.setAttribute("visibility", "hidden");
        tip.hidden = true;
        return;
      }
      const x = X(time[i]);
      cursor.setAttribute("x1", x);
      cursor.setAttribute("x2", x);
      cursor.setAttribute("visibility", "visible");
      if (!showTip) { tip.hidden = true; return; }
      const head = document.createElement("div");
      head.className = "tt-time";
      head.textContent = o.timeLabel(time[i]);
      const rows = [head];
      visible.forEach((l) => {
        const row = document.createElement("div");
        row.className = "tt-row";
        const sw = document.createElement("span");
        sw.className = l.dash ? "swatch dash" : "swatch";
        sw.style[l.dash ? "borderTopColor" : "background"] = l.color;
        const name = document.createElement("span");
        name.textContent = l.label;
        const val = document.createElement("span");
        val.className = "tt-val";
        val.textContent = o.value(l.values[i]);
        row.append(sw, name, val);
        rows.push(row);
      });
      (o.extra ? o.extra(i) : []).forEach(([label, value], k) => {
        const row = document.createElement("div");
        row.className = "tt-row" + (k === 0 ? " tt-sep" : "");
        const name = document.createElement("span");
        name.textContent = label;
        const val = document.createElement("span");
        val.className = "tt-val";
        val.textContent = value;
        row.append(name, val);
        rows.push(row);
      });
      tip.replaceChildren(...rows);
      tip.hidden = false;
      const scale = root.getBoundingClientRect().width / W || 1;
      const px = x * scale;
      const boxW = box.clientWidth;
      const left = px + 14 + tip.offsetWidth > boxW ? px - 14 - tip.offsetWidth : px + 14;
      tip.style.left = Math.max(0, left) + "px";
      tip.style.top = title.offsetHeight + m.t + 4 + "px";
    }

    /** Fixed time marker (hours) driven by the network slider; null hides it. */
    function setMarker(h) {
      if (h === null || h === undefined) { marker.setAttribute("visibility", "hidden"); return; }
      const x = X(Math.min(xmax, Math.max(0, h)));
      marker.setAttribute("x1", x);
      marker.setAttribute("x2", x);
      marker.setAttribute("visibility", "visible");
    }

    function hoursAt(clientX) {
      const rect = root.getBoundingClientRect();
      return (((clientX - rect.left) * (W / rect.width) - m.l) / pw) * xmax;
    }

    function nearest(clientX) {
      const t = hoursAt(clientX);
      let lo = 0;
      let hi = time.length - 1;
      while (hi - lo > 1) {
        const mid = (lo + hi) >> 1;
        if (time[mid] < t) lo = mid; else hi = mid;
      }
      return Math.abs(time[lo] - t) <= Math.abs(time[hi] - t) ? lo : hi;
    }

    overlay.addEventListener("mousemove", (ev) => o.onCursor(nearest(ev.clientX), box));
    overlay.addEventListener("mouseleave", () => o.onCursor(null, box));
    if (o.onPick) overlay.addEventListener("click", (ev) => o.onPick(hoursAt(ev.clientX)));
    root.addEventListener("keydown", (ev) => {
      if (ev.key !== "ArrowRight" && ev.key !== "ArrowLeft") return;
      ev.preventDefault();
      const stepBy = (ev.shiftKey ? 10 : 1) * (ev.key === "ArrowRight" ? 1 : -1);
      const base = current === null ? (stepBy > 0 ? -1 : time.length) : current;
      o.onCursor(Math.min(time.length - 1, Math.max(0, base + stepBy)), box);
    });
    root.addEventListener("blur", () => o.onCursor(null, box));
    return { setCursor, setMarker, size: time.length };
  }

  ns.charts = { timeSeries, sparkline, aggregate, yScale };
})();
