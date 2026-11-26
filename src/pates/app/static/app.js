/* PATES App front end: plain DOM, inline SVG, no external resources. */
(function () {
  "use strict";
  const ns = window.PATES;
  const I18N = ns.I18N;
  const charts = ns.charts;
  const network = ns.network;
  const METRICS = [["occupancy", "m_occ", "lg_occ"], ["speed", "m_speed", "lg_speed"], ["flow", "m_flow", "lg_flow"]];
  const SPEEDS = [1, 2, 4];
  const FPS = 12;
  const MIN_SKELETON_MS = 400;
  const DONE_LABEL_MS = 1500;
  const reducedMotion = () => window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const sleep = (ms) => new Promise((resolve) => { window.setTimeout(resolve, ms); });
  const RESOLUTIONS = [0, 5, 15, 60];
  const MAX_STATION_LINES = 7;
  const SERVICE = ["plug_power_kw", "battery_kwh", "trigger_soc", "target_soc", "efficiency"];
  const COLUMNS = [["index", "c_index"], ["id", "c_id"], ["plugs", "c_plugs"], ["energy_kwh", "c_energy"],
    ["peak_kw", "c_peak"], ["peak_time_h", "c_peak_t"], ["peak_queue_veh", "c_queue_col"], ["utilisation", "c_util"]];
  const DOWNLOAD_ORDER = ["bundle.zip", "station_load.csv", "station_summary.csv", "summary.json", "per_station.npz", "per_link.npz"];
  const params = new URLSearchParams(window.location.search);

  const state = {
    lang: "en", meta: null, source: "example", example: null, exampleInfo: {}, inputs: null, inspect: null,
    files: { config: null, stations: null }, steps: null, running: false, timer: null, result: null, jobId: null,
    hidden: new Set(), resolution: 0, sort: { key: "index", dir: 1 }, filter: "", cursors: [],
    net: { view: null, frame: 0, metric: "occupancy", speed: 2, timer: null, hold: null, buttonKey: null, ref: { power: 0, queue: 0 } },
    runCount: 0, runInfo: null, runSig: null, doneTimer: null,
  };
  const $ = (id) => document.getElementById(id);

  function t(key, vars) {
    const plural = vars && vars.n === 1 ? key + "_1" : null;
    if (plural && (I18N[state.lang] || I18N.en)[plural] !== undefined) key = plural;
    let text = (I18N[state.lang] || I18N.en)[key];
    if (text === undefined) text = I18N.en[key] === undefined ? key : I18N.en[key];
    Object.keys(vars || {}).forEach((k) => { text = text.split("{" + k + "}").join(String(vars[k])); });
    return text;
  }

  function el(tag, attrs, children) {
    const node = document.createElement(tag);
    Object.entries(attrs || {}).forEach(([k, v]) => {
      if (k === "text") node.textContent = v;
      else if (k === "className") node.className = v;
      else node.setAttribute(k, v);
    });
    (children || []).forEach((c) => node.append(c));
    return node;
  }

  function icon(name) {
    const s = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    s.setAttribute("class", "ico");
    s.setAttribute("aria-hidden", "true");
    const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
    use.setAttribute("href", "#i-" + name);
    s.appendChild(use);
    return s;
  }

  const locale = () => (state.lang === "zh" ? "zh-CN" : "en-US");
  /**
   * Format a number for display. Values below 1e-6 of `ref` (the largest magnitude of the same
   * quantity) or below 1e-9, and values that round to zero at `digits`, print as a plain 0.
   */
  function fmt(v, digits, ref) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    if (typeof v !== "number") return String(v);
    const a = Math.abs(v);
    if (a < Math.max(1e-9, Math.abs(ref || 0) * 1e-6)) return "0";
    if (digits !== undefined && a < 0.5 * 10 ** -digits) return "0";
    if (a >= 1e9 || (digits === undefined && a < 1e-3)) return v.toExponential(2);
    return v.toLocaleString(locale(), { maximumFractionDigits: digits === undefined ? 2 : digits });
  }
  const peakAbs = (values) => (values || []).reduce((m, v) => Math.max(m, Math.abs(v || 0)), 0);
  function compact(v) {
    if (v === null || v === undefined) return "—";
    const a = Math.abs(v);
    if (a >= 1e6) return fmt(v / 1e6, 1) + "M";
    if (a >= 1e4) return fmt(v / 1e3, a >= 1e5 ? 0 : 1) + "K";
    return fmt(v, a >= 100 ? 0 : 1);
  }
  const tick = (v) => (Math.abs(v) >= 1e4 ? fmt(v / 1e3, 0) + "K" : fmt(v, 2));

  async function api(path, body) {
    let response;
    try {
      response = await fetch(path, body === undefined ? {} : {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
      });
    } catch (err) {
      throw new Error(t("err_network"));
    }
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || response.status + " " + response.statusText);
    return data;
  }

  function store(key, value) {
    try { window.localStorage.setItem(key, value); } catch (err) { /* storage unavailable */ }
  }
  function recall(key) {
    try { return window.localStorage.getItem(key); } catch (err) { return null; }
  }

  /* ---------- language and theme ---------- */
  function applyLanguage() {
    document.documentElement.lang = state.lang === "zh" ? "zh-CN" : "en";
    document.querySelectorAll("[data-i18n]").forEach((n) => { n.textContent = t(n.dataset.i18n); });
    document.querySelectorAll("[data-lang]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.lang === state.lang)));
    $("demand_range").setAttribute("aria-label", t("demand_scale"));
    $("plug_range").setAttribute("aria-label", t("plug_scale"));
    $("filter").placeholder = t("filter");
    $("filter").setAttribute("aria-label", t("filter"));
    updateThemeButton();
    updateBackends();
    renderExamples();
    updateSummaries();
    if (state.running) $("run-label").textContent = t("running", { s: "…" });
    if (state.result) renderResult();
    playButton(!!state.net.timer);
  }

  function currentTheme() {
    const forced = document.documentElement.dataset.theme;
    if (forced) return forced;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  function updateThemeButton() {
    const dark = currentTheme() === "dark";
    const btn = $("theme");
    btn.replaceChildren(icon(dark ? "sun" : "moon"));
    btn.setAttribute("aria-label", t(dark ? "theme_light" : "theme_dark"));
    btn.title = t(dark ? "theme_light" : "theme_dark");
  }
  function setTheme(theme) {
    document.documentElement.dataset.theme = theme;
    store("pates-app-theme", theme);
    updateThemeButton();
    if (state.net.view) state.net.view.refreshTheme();
    renderNetLegend();
  }

  /* ---------- inputs ---------- */
  function showInspectError(message) {
    $("inspect-error").textContent = message || "";
    $("inspect-error").hidden = !message;
  }

  function currentScenario() {
    if (!state.inspect) return null;
    return state.inspect.scenarios.find((s) => s.name === $("scenario").value) || state.inspect.scenarios[0];
  }
  const dtMinutes = () => Number($("dt_minutes").value) || (currentScenario() || {}).dt_minutes || 1;

  function setSteps(steps) {
    state.steps = Math.max(1, Math.round(steps));
    $("steps-note").textContent = t("steps_note", { n: fmt(state.steps, 0), d: fmt(dtMinutes() * 60, 2) });
    updateSummaries();
  }

  function fillScenarioDefaults() {
    const sc = currentScenario();
    if (!sc) return;
    $("dt_minutes").value = sc.dt_minutes;
    $("num_soc_bins").value = sc.num_soc_bins;
    $("drain_steps").value = sc.default_steps;
    $("hours").value = Number((sc.default_steps * sc.dt_minutes / 60).toPrecision(6));
    setSteps(sc.default_steps);
  }

  function fillDefaults() {
    if (!state.inspect) return;
    fillScenarioDefaults();
    ["demand", "plug"].forEach((k) => { $(k + "_scale").value = 1; $(k + "_range").value = 1; });
    SERVICE.forEach((k) => { $(k).value = state.inspect.service[k]; });
    updateSoc();
    updateSummaries();
  }

  function updateSoc() {
    const trig = Math.min(1, Math.max(0, Number($("trigger_soc").value) || 0));
    const targ = Math.min(1, Math.max(0, Number($("target_soc").value) || 0));
    $("soc-zone").style.width = trig * 100 + "%";
    $("soc-trigger").style.left = trig * 100 + "%";
    $("soc-target").style.left = targ * 100 + "%";
  }

  function updateSummaries() {
    const info = state.inspect;
    if (info) {
      const plugs = info.stations.reduce((a, s) => a + s.plugs, 0);
      const name = state.source === "example" ? state.example : (state.files.config || {}).name;
      $("sum1").textContent = t("sum1", { name: name || "", s: info.stations.length, p: fmt(plugs, 0) });
    } else {
      $("sum1").textContent = "";
    }
    const backend = (document.querySelector("input[name=backend]:checked") || {}).value || "cpu";
    $("sum2").textContent = t("sum2", { h: fmt(Number($("hours").value) || 0, 2), b: backend.toUpperCase() });
    $("sum3").textContent = t("sum3", { d: $("demand_scale").value || "1", p: $("plug_scale").value || "1",
      t: $("trigger_soc").value || "–", g: $("target_soc").value || "–" });
    checkDirty();
  }

  /** Everything a run submits; equal signatures mean identical runs. */
  function inputSignature() {
    return state.inputs ? JSON.stringify([state.inputs, collectParams()]) : null;
  }

  /** Flag form edits that the shown result does not reflect yet. */
  function checkDirty() {
    const dirty = !!(state.result && state.runSig && !state.running && inputSignature() !== state.runSig);
    $("dirty").hidden = !dirty;
    $("run").classList.toggle("dirty", dirty);
  }

  function setInspect(result) {
    if (!result.ok) {
      state.inspect = null;
      showInspectError(result.error);
      updateSummaries();
      return false;
    }
    showInspectError("");
    state.inspect = result;
    $("scenario").replaceChildren(...result.scenarios.map((s) => el("option", { value: s.name, text: s.name })));
    fillDefaults();
    return true;
  }

  function renderExamples() {
    const list = $("example-list");
    if (!state.meta) return;
    list.replaceChildren(...state.meta.examples.map((ex) => {
      const info = state.exampleInfo[ex.name];
      const tags = info ? [t("tag_routes", { n: info.scenarios[0].num_paths }), t("tag_stations", { n: info.stations.length }),
        t("tag_plugs", { n: fmt(info.stations.reduce((a, s) => a + s.plugs, 0), 0) })] : [];
      const desc = (state.lang === "zh" && I18N.zh["ex_" + ex.name]) || ex.description;
      const card = el("button", { type: "button", className: "example", "aria-pressed": String(ex.name === state.example) }, [
        el("span", { className: "example-name", text: ex.name }), el("span", { className: "example-desc", text: desc, title: desc }),
        el("span", { className: "tags" }, tags.map((x) => el("span", { className: "tag", text: x }))),
      ]);
      card.addEventListener("click", () => selectExample(ex.name));
      return card;
    }));
  }

  async function selectExample(name) {
    state.example = name;
    state.inputs = { example: name };
    try {
      const info = await api("/api/inspect", { example: name });
      state.exampleInfo[name] = info;
      if (state.source === "example") setInspect(info);
    } catch (err) {
      showInspectError(err.message);
    }
    renderExamples();
  }

  function readFile(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(reader.error || new Error("read failed"));
      reader.readAsText(file);
    });
  }

  function setPill(kind, status) {
    const pill = $("drop-" + kind).querySelector(".file-pill");
    const file = state.files[kind];
    pill.hidden = !file;
    if (!file) return;
    pill.className = "file-pill" + (status ? " " + status : "");
    const name = el("span", { text: file.name, title: file.name });
    pill.replaceChildren(...(status ? [icon(status === "ok" ? "check" : "x"), name] : [name]));
  }

  async function loadUploads() {
    state.inputs = null;
    state.inspect = null;
    showInspectError("");
    setPill("config", null);
    setPill("stations", null);
    const { config, stations } = state.files;
    updateSummaries();
    if (!config || !stations) { showInspectError(config || stations ? t("upload_need") : ""); return; }
    try {
      const [ct, st] = await Promise.all([readFile(config), readFile(stations)]);
      const inputs = { config_text: ct, config_name: config.name, stations_text: st, stations_name: stations.name };
      const result = await api("/api/inspect", inputs);
      const bad = result.ok ? "" : result.error;
      const stationBad = bad && (bad.indexOf(stations.name) >= 0 || bad.indexOf("Station") === 0);
      setPill("config", bad && !stationBad ? "bad" : "ok");
      setPill("stations", stationBad ? "bad" : bad ? null : "ok");
      if (setInspect(result)) state.inputs = inputs;
    } catch (err) {
      showInspectError(err.message);
    }
  }

  function bindDrop(kind) {
    const zone = $("drop-" + kind);
    const input = $("file-" + kind);
    input.addEventListener("change", () => { state.files[kind] = input.files[0] || null; loadUploads(); });
    zone.addEventListener("dragover", (ev) => { ev.preventDefault(); zone.classList.add("over"); });
    zone.addEventListener("dragleave", () => zone.classList.remove("over"));
    zone.addEventListener("drop", (ev) => {
      ev.preventDefault();
      zone.classList.remove("over");
      if (ev.dataTransfer.files.length) { state.files[kind] = ev.dataTransfer.files[0]; loadUploads(); }
    });
  }

  function setSource(source) {
    state.source = source;
    $("example-box").hidden = source !== "example";
    $("upload-box").hidden = source !== "upload";
    if (source === "example") selectExample(state.example); else loadUploads();
  }

  function updateBackends() {
    const available = state.meta ? state.meta.backends : ["cpu"];
    document.querySelectorAll("input[name=backend]").forEach((r) => {
      const ok = available.indexOf(r.value) >= 0;
      r.disabled = !ok;
      r.parentElement.title = ok ? "" : t("backend_off");
    });
  }

  function collectParams() {
    const backend = document.querySelector("input[name=backend]:checked").value;
    const out = { scenario: $("scenario").value, backend, steps: state.steps === null ? "" : String(state.steps) };
    if (backend !== "cpu") out.device = $("device").value.trim();
    ["drain_steps", "dt_minutes", "num_soc_bins", "demand_scale", "plug_scale"].concat(SERVICE)
      .forEach((k) => { out[k] = $(k).value.trim(); });
    return out;
  }

  /* ---------- running ---------- */
  function setRunning(running) {
    state.running = running;
    $("run").disabled = running;
    $("run-example").disabled = running;
    $("run").classList.toggle("busy", running);
    window.clearInterval(state.timer);
    if (running) {
      const started = performance.now();
      const tickLabel = () => { $("run-label").textContent = t("running", { s: ((performance.now() - started) / 1000).toFixed(1) }); };
      tickLabel();
      state.timer = window.setInterval(tickLabel, 200);
    } else {
      $("run-label").textContent = t("run");
    }
  }

  /** Briefly show "Done · 0.13 s" on the run button, then the normal label. */
  function showDone(seconds) {
    window.clearTimeout(state.doneTimer);
    $("run-label").textContent = t("done_label", { s: fmt(seconds, 2) });
    $("run").classList.add("done");
    state.doneTimer = window.setTimeout(() => {
      $("run").classList.remove("done");
      if (!state.running) $("run-label").textContent = t("run");
    }, DONE_LABEL_MS);
  }

  function pad2(n) { return String(n).padStart(2, "0"); }

  function showError(message) {
    const box = $("error");
    box.replaceChildren(icon("alert"), el("span", { text: message || "" }));
    box.hidden = !message;
  }

  function showView(view) {
    $("empty").hidden = view !== "empty";
    $("skeleton").hidden = view !== "skeleton";
    $("result").hidden = view !== "result";
  }

  async function run() {
    if (state.running) return;
    showError("");
    if (!state.inputs) { showError(t("upload_need")); return; }
    window.clearTimeout(state.doneTimer);
    $("run").classList.remove("done");
    const sig = inputSignature();
    const same = sig === state.runSig && state.runCount > 0;
    setRunning(true);
    checkDirty();
    const previous = state.result ? "result" : "empty";
    showView("skeleton");
    const started = performance.now();
    try {
      const { job_id: jobId } = await api("/api/run", Object.assign({}, state.inputs, { params: collectParams() }));
      let job;
      do { job = await api("/api/job/" + jobId + "?wait=5"); } while (job.status === "running");
      await sleep(MIN_SKELETON_MS - (performance.now() - started));
      setRunning(false);
      if (job.status !== "done") throw new Error(job.error);
      const now = new Date();
      state.runCount += 1;
      state.runInfo = { n: state.runCount, time: `${pad2(now.getHours())}:${pad2(now.getMinutes())}:${pad2(now.getSeconds())}`, same };
      state.runSig = sig;
      showJob(jobId, job.result);
      if (!reducedMotion() && !params.has("demo")) playFromStart();
      showDone(job.result.kpis.wall_time_s || 0);
      flashResult();
      if (window.matchMedia && window.matchMedia("(max-width: 900px)").matches) {
        document.querySelector(".results").scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "start" });
      }
    } catch (err) {
      setRunning(false);
      showView(previous);
      showError(err.message);
    }
  }

  /** Put a finished job's parameters back into the form; return false if some cannot be shown. */
  function fillFromParams(p) {
    let same = Boolean(state.inspect && p);
    if (!same) return false;
    if (state.inspect.scenarios.some((sc) => sc.name === p.scenario)) {
      $("scenario").value = p.scenario;
    } else {
      same = false;
    }
    const radio = document.querySelector(`input[name=backend][value="${p.backend}"]`);
    if (radio && !radio.disabled) radio.checked = true; else same = false;
    $("dt_minutes").value = p.dt_minutes;
    $("num_soc_bins").value = p.num_soc_bins;
    $("drain_steps").value = p.drain_steps;
    $("hours").value = Number((p.steps * p.dt_minutes / 60).toPrecision(6));
    setSteps(p.steps);
    ["demand", "plug"].forEach((k) => { $(k + "_scale").value = p[k + "_scale"]; $(k + "_range").value = p[k + "_scale"]; });
    SERVICE.forEach((k) => { $(k).value = p[k]; });
    updateSoc();
    updateSummaries();
    return same;
  }

  /** Restart the short highlight on the headline numbers (skipped with reduced motion). */
  function flashResult() {
    const box = $("result");
    box.classList.remove("flash");
    if (reducedMotion() || params.has("demo")) return;
    void box.offsetWidth;
    box.classList.add("flash");
  }

  /** Frame with the largest total station queue (0 when nobody queues). */
  function peakQueueFrame(net) {
    const rows = net && net.frames && net.frames.station_queue;
    if (!rows) return 0;
    let best = 0;
    let top = 0;
    rows.forEach((row, f) => {
      const q = row.reduce((a, b) => a + (b || 0), 0);
      if (q > top) { top = q; best = f; }
    });
    return best;
  }

  function showJob(jobId, result, fromUrl) {
    state.formDiffers = fromUrl ? !fillFromParams(result.params) : false;
    if (fromUrl) { state.runInfo = null; state.runSig = state.formDiffers ? null : inputSignature(); }
    stopPlay();
    state.net.frame = peakQueueFrame(result.network);
    state.jobId = jobId;
    state.result = result;
    state.hidden.clear();
    state.resolution = 0;
    state.filter = "";
    $("filter").value = "";
    showView("result");
    renderResult();
  }

  /* ---------- results ---------- */
  function renderHead(res) {
    const k = res.kpis;
    $("res-title").textContent = (res.params && res.params.scenario) || "";
    $("res-chips").replaceChildren(
      el("span", { className: "chip", text: String(k.backend || "").toUpperCase() }),
      el("span", { className: "chip", text: t("chip_steps", { n: fmt(k.total_steps, 0), d: fmt(k.epoch_s, 0) }) }),
      el("span", { className: "chip", text: t("chip_time", { s: fmt(k.wall_time_s, 2) }) }),
    );
    if (state.formDiffers) $("res-chips").appendChild(el("span", { className: "chip warn", text: t("differ") }));
    if (state.runInfo) {
      $("res-chips").appendChild(el("span", { className: "chip run-no", text: t("run_no", { n: state.runInfo.n, time: state.runInfo.time }) }));
      if (state.runInfo.same) $("res-chips").appendChild(el("span", { className: "chip", title: t("same_tip"), text: t("same_inputs") }));
    }
    const r = k.vehicle_residual;
    const ok = r !== null && Math.abs(r) <= 1e-6;
    const extra = [];
    if (k.vehicle_origin_queue > 0.5) {
      extra.push(el("span", { className: "chip", title: t("origin_tip"), text: t("origin_wait", { n: compact(k.vehicle_origin_queue) }) }));
    }
    if (k.vehicle_clipped) {
      extra.push(el("span", { className: "chip warn", title: t("clipped_tip") }, [icon("alert"), t("clipped", { n: k.vehicle_clipped.toExponential(1) })]));
    }
    $("status").replaceChildren(el("div", { className: "status-row" }, [
      el("span", { className: "badge " + (ok ? "ok" : "warn") }, [icon(ok ? "check" : "alert"), t(ok ? "ok_badge" : "warn_badge")]),
      el("small", { text: t("residual", { r: r === null ? "—" : r.toExponential(1) }) }),
    ]), ...(extra.length ? [el("div", { className: "status-row" }, extra)] : []));
    const files = DOWNLOAD_ORDER.filter((f) => (res.files || []).indexOf(f) >= 0);
    $("dl-menu").replaceChildren(...files.map((name) => el("a", {
      href: "/api/job/" + state.jobId + "/download?file=" + encodeURIComponent(name), download: name, role: "menuitem",
    }, [icon("download"), name])));
  }

  function kpiCard(label, value, unit, sub, spark, title) {
    const card = el("div", { className: "card kpi" }, [
      el("div", { className: "kpi-label", text: label }),
      el("div", { className: "kpi-value" }, [el("span", { className: "kpi-num", text: value }), el("span", { className: "kpi-unit", text: unit })]),
      el("div", { className: "kpi-sub", text: sub }),
    ]);
    if (spark) card.appendChild(charts.sparkline(spark, 24));
    if (title) card.title = title;
    return card;
  }

  function renderKpis(res) {
    const k = res.kpis;
    const s = res.series;
    const total = (key) => (s[key] ? s[key].total : null);
    const at = (h) => fmt(h, 2);
    const cap = res.capacity_kw;
    let acc = 0;
    const cumulative = total("load_kw") && total("load_kw").map((v) => (acc += v || 0));
    const peakSub = k.peak_power_kw === null ? t("missing")
      : cap ? t("k_peak_sub", { t: at(k.peak_power_time_h), c: fmt(100 * k.peak_power_kw / cap, 0) }) : t("k_peak_sub2", { t: at(k.peak_power_time_h) });
    $("kpis").replaceChildren(
      kpiCard(t("k_energy"), compact(k.energy_kwh), "kWh", t("k_energy_sub", { n: res.stations.length }), cumulative, t("t_energy")),
      kpiCard(t("k_peak"), compact(k.peak_power_kw), "kW", peakSub, total("load_kw")),
      kpiCard(t("k_queue"), compact(k.peak_queue_veh), t("u_veh"), k.peak_queue_veh === null ? t("missing")
        : (k.peak_queue_time_h === undefined || k.peak_queue_time_h === null ? "" : t("k_queue_sub", { t: at(k.peak_queue_time_h) })),
      total("queue_veh"), k.peak_queue_veh === null ? t("missing") : ""),
      kpiCard(t("k_arrivals"), compact(k.arrivals_veh), t("u_veh"), k.arrivals_veh === null ? t("missing") : t("k_arrivals_sub"),
        total("arrival_rate_vehph"), k.arrivals_veh === null ? t("missing") : ""),
    );
  }

  function displayStepMin(s) {
    return (s.display_block_steps * state.result.kpis.epoch_s) / 60;
  }

  function renderResolution() {
    const s = state.result.series;
    const base = displayStepMin(s);
    $("res-group").replaceChildren(...RESOLUTIONS.map((m) => {
      const ok = m === 0 || (m >= base && Math.abs(m / base - Math.round(m / base)) < 1e-9);
      const input = el("input", { type: "radio", name: "res", value: String(m) });
      input.checked = state.resolution === m;
      input.disabled = !ok;
      input.addEventListener("change", () => { state.resolution = m; renderCharts(); });
      const label = el("label", {}, [input, el("span", { text: m === 0 ? t("res_model") : m < 60 ? m + " min" : "1 h" })]);
      if (!ok) label.title = t("res_off");
      return label;
    }));
  }

  /** Total plus the (up to) 7 highest-energy stations; colour slot follows station_index. */
  function seriesLines(data, s) {
    if (!data) return null;
    const lines = [{ key: "total", label: t("total"), values: data.total, color: "var(--s1)", area: true }];
    if (s.stations_total <= 1) return lines;
    const energy = {};
    state.result.stations.forEach((r) => { energy[r.index] = r.energy_kwh || 0; });
    const drawn = data.stations.slice().sort((a, b) => energy[b.index] - energy[a.index]).slice(0, MAX_STATION_LINES)
      .sort((a, b) => a.index - b.index);
    const used = new Set();
    drawn.forEach((st) => {
      const slot = 2 + (st.index % MAX_STATION_LINES);
      const dash = used.has(slot);
      used.add(slot);
      lines.push({ key: "s" + st.index, label: dash ? t("dashed", { id: st.id }) : st.id, values: st.values,
        color: `var(--s${slot})`, dash });
    });
    return lines;
  }

  function renderCharts() {
    const res = state.result;
    const s = res.series;
    const block = state.resolution ? Math.round(state.resolution / displayStepMin(s)) : 1;
    const time = charts.aggregate(s.time_h, block, "mean");
    const xMax = (s.full_steps * res.kpis.epoch_s) / 3600;
    const agg = (lines, how) => lines && lines.map((l) => Object.assign({}, l, { values: charts.aggregate(l.values, block, how) }));
    const load = agg(seriesLines(s.load_kw, s), "mean");
    const queue = agg(seriesLines(s.queue_veh, s), "max");
    const arr = agg(seriesLines(s.arrival_rate_vehph, s), "mean");
    const legendLines = load || queue || arr || [];
    $("legend").replaceChildren(...(legendLines.length > 1 ? legendLines.map((l) => {
      const sw = el("span", { className: l.dash ? "swatch dash" : "swatch" });
      sw.style[l.dash ? "borderTopColor" : "background"] = l.color;
      const btn = el("button", { type: "button", "aria-pressed": String(!state.hidden.has(l.key)), title: l.label }, [sw, el("span", { text: l.label })]);
      btn.addEventListener("click", () => {
        if (state.hidden.has(l.key)) state.hidden.delete(l.key); else state.hidden.add(l.key);
        renderCharts();
      });
      return btn;
    }) : []));
    const vline = res.demand_end_h ? { x: res.demand_end_h, label: t("demand_ends") } : null;
    const common = {
      time, xMax, hidden: state.hidden, tick, vline, xTitle: t("time_h"),
      timeLabel: (h) => t("time_h") + " " + fmt(h, 2), onCursor: moveCursor, onPick: pickTime,
    };
    const totals = [[load, "tt_load", "kW", 0], [queue, "tt_queue", t("u_veh"), 1], [arr, "tt_arr", "veh/h", 0]];
    const extra = (k) => (i) => totals.filter((x, n) => n !== k && x[0])
      .map(([lines, key, unit, d]) => [t(key), fmt(lines[0].values[i], d, peakAbs(lines[0].values)) + " " + unit]);
    const chartRef = (lines) => (lines || []).reduce((m, l) => Math.max(m, peakAbs(l.values)), 0);
    const specs = [
      ["chart-load", load, t("c_load"), 280, "kW", res.capacity_kw ? { value: res.capacity_kw, label: t("installed", { v: fmt(res.capacity_kw, 0) }) } : null],
      ["chart-queue", queue, t("c_queue"), 160, t("u_veh"), null],
      ["chart-arrivals", arr, t("c_arrivals"), 160, "veh/h", null],
    ];
    state.cursors = specs.map(([id, lines, title, height, unit, ref], i) => {
      const box = $(id);
      const chart = charts.timeSeries(box, Object.assign({}, common, {
        title, lines, height: height + (i === specs.length - 1 ? 26 : 0), refLine: ref, showX: i === specs.length - 1,
        maxTicks: height < 200 ? 4 : 6,
        emptyText: lines ? t("no_data") : t("not_available"), value: (v) => fmt(v, 1, chartRef(lines)) + " " + unit, extra: extra(i),
      }));
      return { box, chart };
    });
    const notes = [];
    if (block > 1 || s.display_block_steps > 1) notes.push(t("block_note", { m: fmt(displayStepMin(s) * block, 2) }));
    $("chart-note").textContent = notes.join(" ");
    $("legend-note").hidden = s.stations_total <= MAX_STATION_LINES;
    $("legend-note").textContent = t("top_note", { n: s.stations_total });
    syncMarker();
  }

  function moveCursor(i, source) {
    state.cursors.forEach(({ box, chart }) => chart.setCursor(i, box === source));
  }

  /* ---------- network view ---------- */
  function netFrames() {
    const n = state.result && state.result.network;
    return n && n.frames && n.frames.t_h ? n.frames.t_h.length : 0;
  }

  function segment(box, name, items, current, onPick) {
    box.replaceChildren(...items.map(([value, text]) => {
      const input = el("input", { type: "radio", name, value: String(value) });
      input.checked = value === current;
      input.addEventListener("change", () => onPick(value));
      return el("label", {}, [input, el("span", { text })]);
    }));
  }

  function renderNetLegend() {
    const net = state.result && state.result.network;
    if (!net || !state.net.view || !state.net.view.ok) { $("net-legend").replaceChildren(); return; }
    const m = METRICS.find((x) => x[0] === state.net.metric);
    const ramp = network.readRamp();
    const bar = el("span", { className: "bar" });
    bar.style.background = `linear-gradient(90deg, ${ramp.map((c) => `rgb(${c.join(",")})`).join(", ")})`;
    const dots = el("span", { className: "badge-key" }, [el("i"), el("i"), el("i")]);
    const keys = [el("span", { className: "key" }, [el("i"), el("span", { text: t("lg_arc") })]),
      el("span", { className: "key" }, [dots, el("span", { text: t("lg_badge") })])];
    if (!net.frames.vehicles) { $("net-legend").replaceChildren(...keys); return; }
    const d = state.net.view.top(m[0]);
    const top = (d.clipped ? "≥" : "") + fmt(100 * d.top, 0) + "%";
    $("net-legend").replaceChildren(el("span", { text: t(m[2]) }), el("span", { text: "0%" }), bar, el("span", { text: top }), ...keys);
  }

  function renderNetwork() {
    const resume = !!state.net.timer;
    stopPlay();
    const net = state.result.network;
    const T = netFrames();
    $("net-card").hidden = !net;
    state.net.view = null;
    if (!net) { playButton(false); return; }
    state.net.ref = { power: peakAbs(frameTotals(net.frames.station_load_kw)), queue: peakAbs(frameTotals(net.frames.station_queue)) };
    state.net.frame = Math.min(state.net.frame, Math.max(0, T - 1));
    segment($("net-metric"), "net-metric", METRICS.map((x) => [x[0], t(x[1])]), state.net.metric, (v) => {
      state.net.metric = v;
      renderNetLegend();
      setFrame(state.net.frame);
    });
    $("net-metric").hidden = true;
    segment($("net-speed"), "net-speed", SPEEDS.map((v) => [v, v + "×"]), state.net.speed, (v) => {
      state.net.speed = v;
      if (state.net.timer) { stopPlay(); togglePlay(); }
    });
    const narrow = window.innerWidth < 700;
    state.net.view = network.create($("net-box"), net, {
      t, fmt, compact, height: narrow ? 300 : 420, onKey: netKey,
    });
    $("net-controls").hidden = !state.net.view.ok || !T;
    $("net-metric").hidden = !state.net.view.ok || !net.frames.vehicles;
    $("net-slider").max = String(Math.max(0, T - 1));
    $("net-slider").setAttribute("aria-label", t("net_time"));
    renderNetLegend();
    setFrame(state.net.frame);
    if (resume) togglePlay(); else playButton(false);
  }

  function setFrame(f) {
    const T = netFrames();
    if (!T || !state.net.view) return;
    const frame = Math.min(T - 1, Math.max(0, Math.round(f)));
    state.net.frame = frame;
    state.net.view.update(frame, state.net.metric);
    $("net-slider").value = String(frame);
    const fr = state.result.network.frames;
    $("net-time").textContent = fmt(fr.t_h[frame], 2) + " h";
    const sum = (rows) => (rows ? rows[frame].reduce((a, b) => a + (b || 0), 0) : null);
    const power = sum(fr.station_load_kw);
    const queue = sum(fr.station_queue);
    $("net-readout").replaceChildren(
      el("span", {}, [t("net_power"), el("b", { text: power === null ? "—" : fmt(power, 0, state.net.ref.power) + " kW" })]),
      el("span", {}, [t("net_queue"), el("b", { text: queue === null ? "—" : fmt(queue, 1, state.net.ref.queue) + " " + t("u_veh") })]));
    playButton(!!state.net.timer);
    syncMarker();
  }

  function syncMarker() {
    const T = netFrames();
    const h = T && state.net.view && state.net.view.ok ? state.result.network.frames.t_h[state.net.frame] : null;
    state.cursors.forEach(({ chart }) => chart.setMarker(h));
  }

  function pickTime(h) {
    const th = state.result.network && state.result.network.frames.t_h;
    if (!th || !th.length) return;
    let best = 0;
    th.forEach((v, i) => { if (Math.abs(v - h) < Math.abs(th[best] - h)) best = i; });
    stopPlay();
    setFrame(best);
  }

  /** Sync both play buttons: pause while playing, replay at the last frame, play otherwise. */
  function playButton(playing) {
    const T = netFrames();
    const usable = !!(T > 1 && state.net.view && state.net.view.ok);
    const mode = playing ? "pause" : usable && state.net.frame >= T - 1 ? "replay" : "play";
    // Rebuild the buttons only when their state changes: replacing the icon on
    // every frame would remove the element under the pointer mid-click.
    const key = [mode, usable, t(mode)].join("|");
    if (key === state.net.buttonKey) return;
    state.net.buttonKey = key;
    $("net-play").replaceChildren(icon(mode));
    $("net-play").setAttribute("aria-label", t(mode));
    $("net-play").title = t(mode);
    $("net-play").disabled = !usable;
    $("play-main").replaceChildren(icon(mode), el("span", { text: t(mode) }));
    $("play-main").title = t(mode === "play" ? "play_tip" : mode);
    $("play-main").disabled = !usable;
  }

  /** Total of a [T][S] table per frame, for the readout floors. */
  function frameTotals(rows) {
    return rows ? rows.map((row) => row.reduce((a, b) => a + (b || 0), 0)) : [];
  }

  function stopPlay() {
    window.clearInterval(state.net.timer);
    state.net.timer = null;
    if (state.net.view) state.net.view.setPlaying(false);
    playButton(false);
  }

  function togglePlay() {
    if (state.net.timer) { stopPlay(); return; }
    const T = netFrames();
    if (!T) return;
    if (T < 2 || !state.net.view || !state.net.view.ok) return;
    if (state.net.frame >= T - 1) setFrame(0);
    state.net.view.setPlaying(true);
    state.net.timer = window.setInterval(() => {
      if (state.net.frame === state.net.hold) return;
      if (state.net.frame >= T - 1) { stopPlay(); return; }
      setFrame(state.net.frame + 1);
    }, 1000 / (FPS * state.net.speed));
    playButton(true);
  }

  /** Play the network evolution once from the first frame, as after a finished run. */
  function playFromStart() {
    stopPlay();
    if (!netFrames()) return;
    setFrame(0);
    togglePlay();
  }

  function netKey(ev) {
    if (ev.key === " " && ev.target.tagName !== "BUTTON") {
      ev.preventDefault();
      togglePlay();
    } else if ((ev.key === "ArrowRight" || ev.key === "ArrowLeft") && ev.target.id !== "net-slider") {
      ev.preventDefault();
      stopPlay();
      setFrame(state.net.frame + (ev.key === "ArrowRight" ? 1 : -1));
    }
  }

  function barCell(value, fraction, digits) {
    const bar = el("span", { className: "bar" }, [el("i")]);
    bar.firstChild.style.width = Math.max(0, Math.min(1, fraction || 0)) * 100 + "%";
    return el("span", { className: "bar-cell" }, [bar, el("span", { text: fmt(value, digits) })]);
  }

  function renderTable() {
    const res = state.result;
    const head = $("station-table").tHead.rows[0];
    head.replaceChildren(...COLUMNS.map(([key, label]) => {
      const th = el("th", { scope: "col", className: key === "id" ? "col-name" : "" });
      if (state.sort.key === key) th.setAttribute("aria-sort", state.sort.dir > 0 ? "ascending" : "descending");
      if (key === "energy_kwh") th.title = t("t_energy");
      const btn = el("button", { type: "button", text: t(label) });
      btn.addEventListener("click", () => {
        state.sort = { key, dir: state.sort.key === key ? -state.sort.dir : (key === "id" || key === "index" ? 1 : -1) };
        renderTable();
      });
      th.appendChild(btn);
      return th;
    }));
    const totalEnergy = res.stations.reduce((a, r) => a + (r.energy_kwh || 0), 0);
    const many = res.stations.length > 12;
    $("filter").hidden = !many;
    $("table-wrap").classList.toggle("tall", many);
    const needle = state.filter.trim().toLowerCase();
    const { key, dir } = state.sort;
    const rows = res.stations.filter((r) => !needle || r.id.toLowerCase().indexOf(needle) >= 0).sort((a, b) => {
      const av = a[key];
      const bv = b[key];
      if (av === null || av === undefined) return 1;
      if (bv === null || bv === undefined) return -1;
      return (typeof av === "string" ? av.localeCompare(bv) : av - bv) * dir;
    });
    $("station-table").tBodies[0].replaceChildren(...rows.map((r) => el("tr", {}, [
      el("td", { text: String(r.index) }),
      el("th", { scope: "row", className: "col-name head", text: r.id, title: r.id }),
      el("td", { text: fmt(r.plugs, 0) }),
      el("td", {}, [barCell(r.energy_kwh, totalEnergy ? r.energy_kwh / totalEnergy : 0, 1)]),
      el("td", { text: fmt(r.peak_kw, 1) }),
      el("td", { text: fmt(r.peak_time_h, 2) }),
      el("td", { text: fmt(r.peak_queue_veh, 2) }),
      el("td", {}, r.utilisation === null ? ["—"] : [barCell(r.utilisation, r.utilisation, 3)]),
    ])));
  }

  function renderKv(table, obj) {
    table.replaceChildren(...Object.entries(obj || {}).map(([k, v]) => el("tr", {}, [
      el("td", { text: k }), el("td", { text: v === null ? "null" : String(v) }),
    ])));
  }

  function renderResult() {
    const res = state.result;
    renderHead(res);
    renderKpis(res);
    renderResolution();
    renderCharts();
    renderNetwork();
    renderTable();
    checkDirty();
    renderKv($("params-list"), res.params);
    renderKv($("report-list"), res.station_report);
  }

  /* ---------- start-up ---------- */
  function bind() {
    document.querySelectorAll("[data-lang]").forEach((b) => b.addEventListener("click", () => {
      state.lang = b.dataset.lang;
      store("pates-app-lang", state.lang);
      applyLanguage();
    }));
    $("theme").addEventListener("click", () => setTheme(currentTheme() === "dark" ? "light" : "dark"));
    document.querySelectorAll("input[name=source]").forEach((r) => r.addEventListener("change", () => setSource(r.value)));
    bindDrop("config");
    bindDrop("stations");
    $("scenario").addEventListener("change", fillScenarioDefaults);
    $("hours").addEventListener("input", () => setSteps((Number($("hours").value) || 0) * 60 / dtMinutes()));
    $("dt_minutes").addEventListener("input", () => setSteps((Number($("hours").value) || 0) * 60 / dtMinutes()));
    document.querySelectorAll("input[name=backend]").forEach((r) => r.addEventListener("change", () => {
      $("device-box").hidden = r.value === "cpu";
      updateSummaries();
    }));
    ["demand", "plug"].forEach((k) => {
      $(k + "_range").addEventListener("input", () => { $(k + "_scale").value = $(k + "_range").value; updateSummaries(); });
      $(k + "_scale").addEventListener("input", () => { $(k + "_range").value = $(k + "_scale").value; updateSummaries(); });
    });
    ["trigger_soc", "target_soc"].forEach((k) => $(k).addEventListener("input", () => { updateSoc(); updateSummaries(); }));
    $("reset").addEventListener("click", (ev) => { ev.preventDefault(); ev.stopPropagation(); fillDefaults(); });
    $("form").addEventListener("submit", (ev) => { ev.preventDefault(); run(); });
    ["input", "change"].forEach((type) => $("form").addEventListener(type, () => window.setTimeout(checkDirty, 0)));
    $("run-example").addEventListener("click", () => {
      document.querySelector("input[name=source][value=example]").checked = true;
      state.source = "example";
      $("example-box").hidden = false;
      $("upload-box").hidden = true;
      selectExample(state.example).then(run);
    });
    $("dl-btn").addEventListener("click", () => {
      const open = $("dl-menu").hidden;
      $("dl-menu").hidden = !open;
      $("dl-btn").setAttribute("aria-expanded", String(open));
      if (open) { const first = $("dl-menu").querySelector("a"); if (first) first.focus(); }
    });
    document.addEventListener("click", (ev) => {
      if (!ev.target.closest(".menu")) { $("dl-menu").hidden = true; $("dl-btn").setAttribute("aria-expanded", "false"); }
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && !$("dl-menu").hidden) { $("dl-menu").hidden = true; $("dl-btn").focus(); }
    });
    $("net-play").addEventListener("click", togglePlay);
    $("play-main").addEventListener("click", togglePlay);
    $("net-slider").addEventListener("input", () => { stopPlay(); setFrame(Number($("net-slider").value)); });
    $("net-card").addEventListener("keydown", (ev) => { if (!ev.target.closest(".net-svg")) netKey(ev); });
    $("filter").addEventListener("input", () => { state.filter = $("filter").value; renderTable(); });
    let timer = null;
    window.addEventListener("resize", () => {
      window.clearTimeout(timer);
      timer = window.setTimeout(() => { if (state.result) { renderCharts(); renderNetwork(); } }, 150);
    });
    if (window.matchMedia) {
      window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
        updateThemeButton();
        if (state.net.view) state.net.view.refreshTheme();
        renderNetLegend();
      });
    }
  }

  async function init() {
    const lang = [params.get("lang"), recall("pates-app-lang")].find((l) => l && l in I18N);
    state.lang = lang || "en";
    const theme = [params.get("theme"), recall("pates-app-theme")].find((x) => x === "dark" || x === "light");
    if (theme) document.documentElement.dataset.theme = theme;
    bind();
    applyLanguage();
    showView("empty");
    playButton(false);
    try {
      state.meta = await api("/api/meta");
    } catch (err) {
      showError(err.message);
      return;
    }
    $("version").textContent = "v" + state.meta.version;
    $("footer-version").textContent = "· PATES " + state.meta.version;
    updateBackends();
    await selectExample(state.meta.examples[0].name);
    const job = params.get("job");
    if (job && /^[0-9a-f]{12}$/.test(job)) {
      try {
        const data = await api("/api/job/" + job + "?wait=5");
        if (data.status === "done") showJob(job, data.result, true); else if (data.error) showError(data.error);
      } catch (err) {
        showError(err.message);
      }
    } else if (params.get("autorun") === "1") {
      await run();
    }
    demo(params.get("demo"));
  }

  /**
   * Self-check: press a button the way a pointer does (down, two playback frames, up, click on the
   * node under the pointer if the pressed node is still in the page), then report whether
   * playback stopped within 300 ms.
   */
  async function pressButton(button) {
    button.scrollIntoView({ block: "center" });
    const r = button.getBoundingClientRect();
    const at = { bubbles: true, cancelable: true, clientX: r.left + r.width / 2, clientY: r.top + r.height / 2, button: 0 };
    const down = document.elementFromPoint(at.clientX, at.clientY);
    down.dispatchEvent(new PointerEvent("pointerdown", at));
    down.dispatchEvent(new MouseEvent("mousedown", at));
    const pressed = state.net.frame;
    while (state.net.timer && state.net.frame < pressed + 2) await sleep(10);
    const up = document.elementFromPoint(at.clientX, at.clientY);
    up.dispatchEvent(new PointerEvent("pointerup", at));
    up.dispatchEvent(new MouseEvent("mouseup", at));
    const kept = down.isConnected && up === down;
    if (down.isConnected) up.dispatchEvent(new MouseEvent("click", at));
    const f0 = state.net.frame;
    await sleep(300);
    return `target=${down === button ? "button" : down.tagName} kept=${kept} frame ${f0}->${state.net.frame}` +
      ` playing=${!!state.net.timer} icon=${button.querySelector("use").getAttribute("href")} title=${button.title}`;
  }

  function setDemo(id, value) {
    $(id).value = value;
    $(id).dispatchEvent(new Event("input", { bubbles: true }));
  }

  /** Self-check views for screenshots: pin the crosshair, open the download menu, show a network frame or replay runs. */
  async function demo(kind) {
    if (!state.result) return;
    if (kind === "hover" && state.cursors.length) {
      const chart = state.cursors[0];
      moveCursor(Math.floor(chart.chart.size * 0.4), chart.box);
    } else if (kind === "menu") {
      $("dl-btn").click();
    } else if (kind === "same" || kind === "changed") {
      if (kind === "changed") setDemo("demand_scale", "2");
      await run();
    } else if (kind === "dirty") {
      setDemo("demand_scale", "2");
    } else if (kind === "play" && netFrames()) {
      const n = Number(params.get("n"));
      state.net.hold = Number.isFinite(n) && n > 0 ? Math.min(n, netFrames() - 1) : null;
      playFromStart();
    } else if (kind === "end" && netFrames()) {
      playFromStart();
    } else if (kind === "pause" && netFrames()) {
      const out = [];
      for (const id of ["net-play", "play-main"]) {
        playFromStart();
        while (state.net.timer && state.net.frame < 20) await sleep(20);
        try { out.push(id + ": " + (await pressButton($(id)))); } catch (err) { out.push(id + ": " + err); }
      }
      document.documentElement.dataset.selfcheck = out.join("; ");
    } else if (kind === "replay" && netFrames()) {
      stopPlay();
      setFrame(netFrames() - 1);
      const before = state.net.frame;
      const icon0 = $("net-play").title;
      state.net.hold = 3;
      $("net-play").click();
      document.documentElement.dataset.selfcheck = `before=${before} title=${icon0} after=${state.net.frame} playing=${!!state.net.timer}`;
    } else if (kind === "frame" && netFrames()) {
      const metric = params.get("metric");
      if (METRICS.some((x) => x[0] === metric)) { state.net.metric = metric; renderNetwork(); }
      setFrame((Number(params.get("f")) || 0) * (netFrames() - 1));
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
