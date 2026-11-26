/* PATES App network view: links coloured by state, stations with occupancy and queues. */
(function () {
  "use strict";
  const ns = (window.PATES = window.PATES || {});
  const SVG_NS = "http://www.w3.org/2000/svg";
  const MAX_SVG_LINKS = 3000;
  const ARROW_LIMIT = 600;
  const FLOW_LIMIT = 150;
  const FLOW_SPEED_PX = 36;

  function svg(tag, attrs, text) {
    const node = document.createElementNS(SVG_NS, tag);
    Object.entries(attrs || {}).forEach(([k, v]) => node.setAttribute(k, String(v)));
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function hexToRgb(hex) {
    const h = hex.trim().replace("#", "");
    return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16));
  }

  /** Read the five-step sequential ramp of the active theme. */
  function readRamp() {
    const style = window.getComputedStyle(document.documentElement);
    return [0, 1, 2, 3, 4].map((i) => hexToRgb(style.getPropertyValue("--ramp-" + i) || "#888888"));
  }

  function rampColor(ramp, v) {
    const x = Math.min(1, Math.max(0, v)) * (ramp.length - 1);
    const i = Math.min(ramp.length - 2, Math.floor(x));
    const f = x - i;
    const c = ramp[i].map((a, k) => Math.round(a + (ramp[i + 1][k] - a) * f));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  }

  /** Metric value in [0, 1] for link `j` in frame `f`, or null when unknown. */
  function metricValue(data, metric, f, j) {
    const fr = data.frames;
    const lk = data.links[j];
    if (metric === "occupancy") {
      if (!fr.vehicles || !lk.jam_vehicles) return null;
      return fr.vehicles[f][j] / lk.jam_vehicles;
    }
    if (metric === "speed") {
      if (!fr.speed_kmh || !lk.free_speed_kmh) return null;
      return 1 - fr.speed_kmh[f][j] / lk.free_speed_kmh;
    }
    if (!fr.outflow_veh || !lk.capacity_vehph) return null;
    return fr.outflow_veh[f][j] / (fr.interval_s / 3600) / lk.capacity_vehph;
  }

  /** Colour-scale top for a metric: the run-wide 90th percentile of non-zero values rounded up to 1, 2, 2.5 or 5 x 10^k (capped at 1 except flow). */
  function domain(data, metric) {
    const fr = data.frames;
    if (!fr.vehicles) return { top: 1, clipped: false };
    const vals = [];
    for (let f = 0; f < fr.vehicles.length; f += 1) {
      for (let j = 0; j < data.links.length; j += 1) {
        const v = metricValue(data, metric, f, j);
        if (v !== null && v > 1e-4) vals.push(v);
      }
    }
    if (!vals.length) return { top: 1, clipped: false };
    vals.sort((a, b) => a - b);
    const max = vals[Math.min(vals.length - 1, Math.floor(0.9 * vals.length))];
    const p = Math.pow(10, Math.floor(Math.log10(max)));
    const top = [1, 2, 2.5, 5, 10].map((k) => k * p).find((v) => v >= max * (1 - 1e-9));
    const t = metric === "flow" ? top : Math.min(1, top);
    return { top: t, clipped: vals[vals.length - 1] > t };
  }

  /** Queue badge text: whole vehicles, 1.2K style from 1,000. */
  function badgeText(q) {
    if (q < 999.5) return String(Math.round(q));
    const k = q / 1000;
    return (k < 99.95 ? k.toFixed(1).replace(/\.0$/, "") : String(Math.round(k))) + "K";
  }

  function message(box, title, body, code) {
    const wrap = document.createElement("div");
    wrap.className = "net-message";
    const h = document.createElement("p");
    h.className = "net-message-title";
    h.textContent = title;
    const p = document.createElement("p");
    p.textContent = body;
    wrap.append(h, p);
    if (code) {
      const pre = document.createElement("pre");
      pre.textContent = code;
      wrap.appendChild(pre);
    }
    box.appendChild(wrap);
  }

  /**
   * Draw the network into `box` once; `update(frame, metric)` then changes only
   * colours, arcs and badge text.
   */
  function create(box, data, o) {
    box.replaceChildren();
    const stub = { update() {}, refreshTheme() {}, setPlaying() {}, ok: false };
    if (data.layout === "none" || !data.nodes.length) {
      message(box, o.t("net_none_title"), o.t("net_none"), "scenarios:\n  <scenario>:\n    network:\n      nodes:\n        n1: [118.78, 32.04]\n        n2: [118.80, 32.05]");
      return stub;
    }
    if (data.links.length > MAX_SVG_LINKS) {
      message(box, o.t("net_big_title"), o.t("net_big", { n: data.links.length }));
      return stub;
    }
    const W = Math.max(320, box.clientWidth || 720);
    const H = o.height;
    const pad = 24;
    const xs = data.nodes.map((n) => n.x);
    const ys = data.nodes.map((n) => n.y);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const topPad = pad + 30;
    const scale = Math.min((W - 2 * pad) / Math.max(x1 - x0, 1e-6), (H - pad - topPad) / Math.max(y1 - y0, 1e-6));
    const ox = (W - (x1 - x0) * scale) / 2;
    const oy = topPad + (H - pad - topPad - (y1 - y0) * scale) / 2;
    const pos = {};
    data.nodes.forEach((n) => { pos[n.id] = [ox + (n.x - x0) * scale, oy + (n.y - y0) * scale]; });

    const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, height: H, class: "net-svg", role: "img", "aria-label": o.t("network") });
    root.setAttribute("tabindex", "0");
    const gLinks = svg("g", { class: "net-links" });
    const gFlow = svg("g", { class: "net-flow" });
    const gArrows = svg("g", { class: "net-arrows" });
    const gNodes = svg("g", { class: "net-nodes" });
    const gLabels = svg("g", { class: "net-labels" });
    const gStations = svg("g", { class: "net-stations" });
    const halo = svg("line", { class: "net-halo", visibility: "hidden" });
    root.append(halo, gLinks, gFlow, gArrows, gNodes, gLabels, gStations);
    const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const flowOn = !reduced && !!data.frames.outflow_veh && data.links.length <= FLOW_LIMIT;
    box.appendChild(root);

    const dense = data.links.length > ARROW_LIMIT;
    const pairs = new Set(data.links.map((l) => l.from + "\u0000" + l.to));
    const segs = [];
    const lines = data.links.map((lk, j) => {
      const a = pos[lk.from];
      const b = pos[lk.to];
      if (!a || !b) return null;
      const w = dense ? 1.5 : Math.min(6, Math.max(2, 1 + Number(lk.lanes || 1)));
      let dx = b[0] - a[0], dy = b[1] - a[1];
      const len = Math.hypot(dx, dy) || 1;
      dx /= len; dy /= len;
      const off = pairs.has(lk.to + "\u0000" + lk.from) ? w / 2 + 1 : 0;
      const p = [a[0] - dy * off, a[1] + dx * off, b[0] - dy * off, b[1] + dx * off];
      segs.push(p);
      const line = svg("line", { x1: p[0], y1: p[1], x2: p[2], y2: p[3], class: "net-link", "stroke-width": w, "data-j": j });
      gLinks.appendChild(line);
      if (!dense && len > 48) {
        const mx = (p[0] + p[2]) / 2, my = (p[1] + p[3]) / 2;
        const ang = (Math.atan2(dy, dx) * 180) / Math.PI;
        gArrows.appendChild(svg("path", { d: "M-3.5 -3L3 0L-3.5 3Z", transform: `translate(${mx - dy * (w / 2 + 5)} ${my + dx * (w / 2 + 5)}) rotate(${ang})` }));
      }
      let flow = null;
      if (flowOn) {
        flow = svg("line", { x1: p[0], y1: p[1], x2: p[2], y2: p[3], "stroke-width": Math.max(1, w * 0.4), visibility: "hidden" });
        gFlow.appendChild(flow);
      }
      return { line, w, p, flow, ratio: 0, offset: 0 };
    });

    data.nodes.forEach((n) => gNodes.appendChild(svg("circle", { cx: pos[n.id][0], cy: pos[n.id][1], r: 3 })));

    const sqrtP = data.stations.map((s) => Math.sqrt(Math.max(1, s.plugs)));
    const pMin = Math.min(...sqrtP), pMax = Math.max(...sqrtP);
    const boxes = [];
    const stations = data.stations.map((st, i) => {
      const at = pos[st.node];
      if (!at) return null;
      const size = pMax > pMin ? 16 + (14 * (sqrtP[i] - pMin)) / (pMax - pMin) : 22;
      const cx = at[0], cy = at[1] - size / 2 - 7;
      const r = size / 2 + 5;
      const g = svg("g", { class: "net-station", transform: `translate(${cx} ${cy})`, "data-s": i });
      const ring = svg("circle", { r: r + 3, class: "net-ring", visibility: "hidden" });
      const track = svg("circle", { r, class: "net-track" });
      const arc = svg("circle", { r, class: "net-arc", transform: "rotate(-90)", "stroke-dasharray": `0 ${2 * Math.PI * r}` });
      const rect = svg("rect", { x: -size / 2, y: -size / 2, width: size, height: size, rx: size / 4, class: "net-icon" });
      const bolt = svg("path", { d: "M15.5 6.5 11 15h4l-2 7 6.5-9.5h-4l2-6z", class: "net-bolt", transform: `scale(${size / 24}) translate(-15.25 -14.25)` });
      const badge = svg("g", { class: "net-badge", transform: `translate(${size / 2 + 2} ${-size / 2 - 2})`, visibility: "hidden" });
      const badgeRect = svg("rect", { x: -2, y: -9, height: 14, rx: 7, width: 20 });
      const badgeText = svg("text", { x: 12, y: 2 }, "0");
      badge.append(badgeRect, ...[2.5, 5.5, 8.5].map((x) => svg("circle", { cx: x, cy: -2, r: 1.1 })), badgeText);
      g.append(ring, track, arc, rect, bolt, badge);
      gStations.appendChild(g);
      boxes.push([cx - r, cy - r - 10, cx + r + 22, cy + r]);
      return { g, ring, arc, r, badge, badgeRect, badgeText, cx, cy, at };
    });
    if (data.stations.length <= 12) {
      stations.forEach((s, i) => {
        if (!s) return;
        const id = data.stations[i].id;
        const half = id.length * 3.3;
        const own = boxes[i];
        const spots = [s.at[1] + 16, s.cy - s.r - 14];
        const y = spots.find((ty) => !boxes.some((b) => b !== own && overlap(b, [s.cx - half, ty - 10, s.cx + half, ty + 3])));
        if (y === undefined) return;
        gLabels.appendChild(svg("text", { x: s.cx, y, "text-anchor": "middle", class: "net-station-label" }, id));
        boxes.push([s.cx - half, y - 10, s.cx + half, y + 3]);
      });
    }

    if (data.nodes.length <= 40) {
      const stationNodes = new Set(data.stations.map((s) => s.node));
      data.nodes.forEach((n) => {
        if (stationNodes.has(n.id)) return;
        const [x, y] = pos[n.id];
        const bb = [x + 5, y - 15, x + 5 + n.id.length * 6.2, y - 4];
        const hit = segs.some((p) => segRect(p, bb)) || boxes.some((b) => overlap(b, bb));
        if (hit) return;
        boxes.push(bb);
        gLabels.appendChild(svg("text", { x: x + 5, y: y - 6, class: "net-node-label" }, n.id));
      });
    }

    const notes = [];
    if (data.layout === "schematic") notes.push(o.t("net_schematic"));
    if (!data.frames.vehicles) notes.push(o.t("net_no_links"));
    notes.forEach((text, k) => root.appendChild(svg("text", { x: 12, y: H - 10 - 16 * k, class: "net-note" }, text)));

    const tip = document.createElement("div");
    tip.className = "tooltip net-tip";
    tip.hidden = true;
    box.appendChild(tip);

    let ramp = readRamp();
    let frame = 0;
    let metric = "occupancy";
    let hover = null;
    const tops = {};
    const top = (m) => (tops[m] === undefined ? (tops[m] = domain(data, m)) : tops[m]);

    function update(f, m) {
      frame = f;
      metric = m || metric;
      lines.forEach((l, j) => {
        if (!l) return;
        const v = metricValue(data, metric, frame, j);
        l.line.style.stroke = v === null || v <= 1e-4 ? "var(--axis)" : rampColor(ramp, v / top(metric).top);
        if (l.flow) {
          l.ratio = Math.min(1.5, Math.max(0, metricValue(data, "flow", frame, j) || 0));
          l.flow.setAttribute("visibility", l.ratio > 1e-3 ? "visible" : "hidden");
        }
      });
      const fr = data.frames;
      stations.forEach((s, i) => {
        if (!s) return;
        const st = data.stations[i];
        const load = fr.station_load_kw ? fr.station_load_kw[frame][i] : 0;
        const occ = Math.min(1, Math.max(0, load / Math.max(1e-9, st.plugs * data.plug_power_kw)));
        const c = 2 * Math.PI * s.r;
        s.arc.setAttribute("stroke-dasharray", `${(occ * c).toFixed(2)} ${c.toFixed(2)}`);
        s.arc.setAttribute("visibility", occ > 0.005 ? "visible" : "hidden");
        const q = fr.station_queue ? fr.station_queue[frame][i] : 0;
        const show = q > 0.5;
        s.badge.setAttribute("visibility", show ? "visible" : "hidden");
        if (show) {
          const text = badgeText(q);
          s.badgeText.textContent = text;
          s.badgeRect.setAttribute("width", 18 + text.length * 6);
        }
      });
      if (hover) showTip(hover);
    }

    let raf = null;
    let last = 0;
    /** Moving dashes along links with flow while playing; still when paused. */
    function setPlaying(on) {
      if (!flowOn) return;
      if (!on) { window.cancelAnimationFrame(raf); raf = null; return; }
      if (raf) return;
      last = performance.now();
      const step = (now) => {
        const dt = Math.min(0.1, (now - last) / 1000);
        last = now;
        lines.forEach((l) => {
          if (!l || l.ratio <= 1e-3) return;
          l.offset = (l.offset + dt * FLOW_SPEED_PX * l.ratio) % 1000;
          l.flow.style.strokeDashoffset = String(-l.offset);
        });
        raf = window.requestAnimationFrame(step);
      };
      raf = window.requestAnimationFrame(step);
    }

    function linkTip(j) {
      const lk = data.links[j];
      const fr = data.frames;
      const rows = [[o.t("tt_link"), lk.id]];
      if (fr.vehicles) {
        rows.push([o.t("tt_veh"), o.fmt(fr.vehicles[frame][j], 1) + " " + o.t("u_veh")]);
        rows.push([o.t("m_occ"), o.fmt(100 * metricValue(data, "occupancy", frame, j), 1) + "%"]);
        rows.push([o.t("m_speed"), o.fmt(fr.speed_kmh[frame][j], 1) + " km/h"]);
        rows.push([o.t("m_flow"), o.fmt(fr.outflow_veh[frame][j] / (fr.interval_s / 3600), 0) + " veh/h"]);
      } else {
        rows.push(["", o.t("net_no_links")]);
      }
      return rows;
    }

    function stationTip(i) {
      const st = data.stations[i];
      const fr = data.frames;
      const load = fr.station_load_kw ? fr.station_load_kw[frame][i] : null;
      return [[o.t("c_id"), st.id], [o.t("c_plugs"), o.fmt(st.plugs, 0)],
        [o.t("tt_power"), load === null ? "—" : o.fmt(load, 0) + " kW"],
        [o.t("m_occ"), load === null ? "—" : o.fmt((100 * load) / (st.plugs * data.plug_power_kw), 0) + "%"],
        [o.t("tt_queue"), fr.station_queue ? o.fmt(fr.station_queue[frame][i], 1) + " " + o.t("u_veh") : "—"],
        [o.t("tt_charge_links"), st.charge_link_ids.join(", ")]];
    }

    function showTip(h) {
      const rows = h.kind === "link" ? linkTip(h.index) : stationTip(h.index);
      tip.replaceChildren(...rows.map(([k, v]) => {
        const row = document.createElement("div");
        row.className = "tt-row";
        const a = document.createElement("span");
        a.textContent = k;
        a.className = "tt-key";
        const b = document.createElement("span");
        b.className = "tt-val";
        b.textContent = v;
        row.append(a, b);
        return row;
      }));
      tip.hidden = false;
      const rect = root.getBoundingClientRect();
      const k = rect.width / W || 1;
      const left = h.x * k + 14 + tip.offsetWidth > box.clientWidth ? h.x * k - 14 - tip.offsetWidth : h.x * k + 14;
      tip.style.left = Math.max(0, left) + "px";
      tip.style.top = Math.max(0, Math.min(h.y * k - 10, box.clientHeight - tip.offsetHeight)) + "px";
    }

    function clearHover() {
      if (hover && hover.kind === "station" && stations[hover.index]) stations[hover.index].ring.setAttribute("visibility", "hidden");
      halo.setAttribute("visibility", "hidden");
      hover = null;
      tip.hidden = true;
    }

    root.addEventListener("mousemove", (ev) => {
      const target = ev.target.closest("[data-j], [data-s]");
      if (!target) { clearHover(); return; }
      const rect = root.getBoundingClientRect();
      const k = W / rect.width;
      const x = (ev.clientX - rect.left) * k;
      const y = (ev.clientY - rect.top) * k;
      const isLink = target.hasAttribute("data-j");
      const index = Number(target.getAttribute(isLink ? "data-j" : "data-s"));
      if (!hover || hover.kind !== (isLink ? "link" : "station") || hover.index !== index) {
        clearHover();
        if (isLink) {
          const l = lines[index];
          ["x1", "y1", "x2", "y2"].forEach((a, n) => halo.setAttribute(a, l.p[n]));
          halo.setAttribute("stroke-width", l.w + 4);
          halo.setAttribute("visibility", "visible");
          gLinks.appendChild(l.line);
          gLinks.insertBefore(halo, l.line);
        } else {
          stations[index].ring.setAttribute("visibility", "visible");
        }
      }
      hover = { kind: isLink ? "link" : "station", index, x, y };
      showTip(hover);
    });
    root.addEventListener("mouseleave", clearHover);
    root.addEventListener("keydown", (ev) => o.onKey(ev));

    return {
      ok: true,
      update,
      setPlaying,
      refreshTheme() { ramp = readRamp(); update(frame, metric); },
      top,
    };
  }

  function overlap(a, b) {
    return a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];
  }

  /** Whether segment p = [x1, y1, x2, y2] crosses rectangle b = [x0, y0, x1, y1]. */
  function segRect(p, b) {
    const steps = 12;
    for (let i = 0; i <= steps; i += 1) {
      const x = p[0] + ((p[2] - p[0]) * i) / steps;
      const y = p[1] + ((p[3] - p[1]) * i) / steps;
      if (x >= b[0] - 2 && x <= b[2] + 2 && y >= b[1] - 2 && y <= b[3] + 2) return true;
    }
    return false;
  }

  ns.network = { create, rampColor, readRamp };
})();
