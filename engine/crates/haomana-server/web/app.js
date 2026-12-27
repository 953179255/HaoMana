/* HaoMana web console — live data from /api/telemetry */
(function () {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const root = document.documentElement;

  // ---------- theme ----------
  function applyTheme(theme) {
    root.dataset.theme = theme;
    $('iconSun').style.display = theme === 'dark' ? 'none' : '';
    $('iconMoon').style.display = theme === 'dark' ? '' : 'none';
    try { localStorage.setItem('haomana.theme', theme); } catch (e) {}
  }
  let theme = 'light';
  try { theme = localStorage.getItem('haomana.theme') || 'light'; } catch (e) {}
  applyTheme(theme);
  $('themeBtn').addEventListener('click', () => {
    applyTheme(root.dataset.theme === 'dark' ? 'light' : 'dark');
    drawHex();
    drawChart();
  });

  // ---------- tabs ----------
  document.querySelectorAll('#tabs .tab').forEach((b) => b.addEventListener('click', () => {
    document.querySelectorAll('#tabs .tab').forEach((x) => x.classList.remove('active'));
    b.classList.add('active');
    document.querySelectorAll('.view').forEach((v) => v.classList.remove('active'));
    $('view-' + b.dataset.view).classList.add('active');
    window.scrollTo(0, 0);
    if (b.dataset.view === 'monitor') { drawHex(); drawChart(); }
  }));

  // ---------- helpers ----------
  const fmt = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v)) ? '—' : Number(v).toFixed(d);
  const fmtInt = (v) => (v === null || v === undefined || Number.isNaN(v)) ? '—' : Math.round(Number(v)).toLocaleString('en-US');
  const gb = (bytes) => (bytes || 0) / 1073741824;
  const normPath = (p) => String(p || '').replace(/\\/g, '/').toLowerCase();
  function timeStr(ms) {
    if (!ms) return '—';
    const d = new Date(ms);
    const p = (n) => String(n).padStart(2, '0');
    return p(d.getHours()) + ':' + p(d.getMinutes()) + ':' + p(d.getSeconds());
  }
  function cssv(name) { return getComputedStyle(root).getPropertyValue(name).trim(); }
  async function postJson(url, body) {
    const r = await fetch(url, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: body === undefined ? '' : JSON.stringify(body),
    });
    let j = null;
    try { j = await r.json(); } catch (e) {}
    if (!r.ok) throw new Error((j && j.error && j.error.message) || ('HTTP ' + r.status));
    return j || {};
  }
  let toastTimer = null;
  function toast(msg, ok) {
    const box = document.createElement('div');
    box.textContent = msg;
    Object.assign(box.style, {
      position: 'fixed', right: '18px', bottom: '18px', zIndex: 99,
      background: ok ? 'var(--ok)' : 'var(--danger)', color: '#fff',
      padding: '9px 14px', borderRadius: '9px', fontSize: '12.5px',
      boxShadow: '0 4px 14px rgba(0,0,0,.18)', transition: 'opacity .2s',
    });
    document.body.appendChild(box);
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { box.style.opacity = '0'; setTimeout(() => box.remove(), 250); }, 2200);
  }

  // ---------- state ----------
  let tel = null;
  const history = []; // {t, decode, prefill}
  let chartWin = 60;
  let hexHover = -1;
  let hexGeom = null;
  let lastResidency = null; // 40 x [u32; 8]
  let lastMeta = null;
  let currentActive = null;
  let lastDecodeTps = 0;

  // ---------- telemetry poll ----------
  async function poll() {
    try {
      const r = await fetch('/api/telemetry', { cache: 'no-store' });
      if (!r.ok) throw new Error('HTTP ' + r.status);
      tel = await r.json();
      render();
    } catch (e) {
      $('topDot').className = 'dot err';
      $('topState').textContent = '服务不可达';
    }
  }

  function render() {
    const s = tel.server || {};
    const eng = tel.engine;
    const active = tel.active;
    const host = tel.host || {};
    const gpu = host.gpu || {};
    const vram = host.vram;
    const stats = tel.stats;
    const recent = tel.recent || [];

    // ----- top bar -----
    $('topAddr').textContent = ((s.lan_open && s.lan_ip) ? s.lan_ip : (s.host === '0.0.0.0' ? '127.0.0.1' : (s.host || '127.0.0.1'))) + ':' + (s.port || 8800);
    $('brandSub').textContent = (s.model || '—') + ' · 本机推理引擎';
    $('curModel').textContent = s.model || '—';

    // ----- state machine -----
    let state = 'loading', stateLabel = '加载中', cls = 'warn';
    if (s.last_error) { state = 'error'; stateLabel = '出错'; cls = 'err'; }
    else if (s.ready) {
      if (active) { state = 'busy'; stateLabel = '生成中'; cls = 'warn'; }
      else { state = 'idle'; stateLabel = '空闲'; cls = 'ok'; }
    } else if (s.engine_pid || active) { state = 'loading'; stateLabel = '加载中'; cls = 'warn'; }
    else { state = 'unloaded'; stateLabel = '已卸载'; cls = ''; }
    $('stateText').textContent = stateLabel;
    $('stateDot').className = 'dot ' + (state === 'idle' || state === 'busy' ? 'ok' : (state === 'error' ? 'err' : 'busy'));
    $('statePill').className = 'pill ' + (state === 'error' ? 'err' : (state === 'idle' ? 'ok' : 'warn'));
    const topState = { busy: '生成中', idle: '模型已加载', loading: '加载中…', unloaded: '模型未加载', error: '引擎出错' }[state];
    $('topState').textContent = topState;
    $('topDot').className = 'dot ' + (state === 'error' ? 'err' : (state === 'loading' ? 'busy' : (state === 'unloaded' ? '' : 'ok')));
    $('mtpPill').textContent = 'MTP ' + ((eng && eng.mtp_enabled) || s.mtp ? '开启' : '关闭');
    $('mtpPill').className = 'pill ' + (((eng && eng.mtp_enabled) || s.mtp) ? 'accent' : '');

    // status description + progress
    const cap = eng ? eng.ctx_capacity : 0;
    if (state === 'error') {
      $('statusDesc').textContent = '引擎错误：' + s.last_error;
      $('progressBar').style.width = '0%';
    } else if (state === 'loading') {
      $('statusDesc').textContent = active
        ? '模型加载中，请求排队等待…（' + (s.model_path || '') + '）'
        : '正在加载模型到显存（' + (s.model_path || '') + '）…';
      $('progressBar').style.width = '35%';
    } else if (state === 'unloaded') {
      $('statusDesc').textContent = '模型未加载。到“模型”页选择模型后点“重新加载”。';
      $('progressBar').style.width = '0%';
    } else if (active) {
      const out = active.out || 0, maxTok = active.max_tokens || 0;
      let el = (active.elapsed_ms || 0) / 1000;
      if (active.status === 'prefill' && el === 0 && active.started_ms) {
        el = Math.max(0, (Date.now() - active.started_ms) / 1000);
      }
      if (active.status === 'prefill') {
        $('statusDesc').textContent = '预填充中 · 本请求已耗时 ' + el.toFixed(1) + ' s';
        $('progressBar').style.width = '4%';
      } else {
        $('statusDesc').textContent = '正在解码 · 第 ' + out + ' 个输出 token' + (maxTok ? ' / 上限 ' + maxTok : '') + ' · 本请求已耗时 ' + el.toFixed(1) + ' s';
        const pct = maxTok ? Math.min(100, out / maxTok * 100) : Math.min(100, (out * 1.8));
        $('progressBar').style.width = pct.toFixed(1) + '%';
      }
    } else {
      $('statusDesc').textContent = '模型已加载，等待请求。上下文容量 ' + fmtInt(cap) + ' tokens。';
      $('progressBar').style.width = '0%';
    }
    $('queueInfo').textContent = active
      ? '1 个活跃请求 · ' + ((active.queued || 0) + ' 个排队')
      : '0 个活跃请求';

    // ----- speed -----
    let decode = 0, prefill = 0;
    if (active) {
      const out = active.out || 0;
      const elapsed = active.elapsed_ms || 0;
      const ttft = active.ttft_ms || 0;
      const decMs = elapsed - ttft;
      if (out > 0 && decMs > 0) decode = out / (decMs / 1000);
      if (active.prefill_ms > 0) {
        const pre = (active.prompt || 0) - (active.reused || 0);
        prefill = pre > 0 ? pre / (active.prefill_ms / 1000) : (active.prompt || 0) / (active.prefill_ms / 1000);
      }
      currentActive = active;
    }
    if (stats && stats.tok_s) {
      if (!active) decode = stats.tok_s;
    }
    if (stats) {
      if (prefill === 0 && stats.tokens && stats.token_ms) {
        // stats has no prefill time; use latest recent record instead
      }
    }
    if (!active && recent.length) {
      const r0 = recent[0];
      if (!decode) decode = r0.tok_s || 0;
      if (!prefill && r0.prefill_ms > 0) {
        const pre = (r0.prompt || 0) - (r0.reused || 0);
        prefill = pre > 0 ? pre / (r0.prefill_ms / 1000) : 0;
      }
    }
    $('kDecode').textContent = decode > 0 ? fmt(decode, 1) : '—';
    $('kPrefill').textContent = prefill > 0 ? fmt(prefill, 0) : '—';
    if (active) lastDecodeTps = decode;

    // history samples (1 per second)
    const now = Date.now();
    if (!history.length || now - history[history.length - 1].t >= 900) {
      history.push({ t: now, decode: active ? decode : 0, prefill: active ? prefill : 0 });
      while (history.length > 320) history.shift();
    }
    drawSpark();
    drawChart();

    // ----- GPU -----
    $('kGpuUtil').textContent = (gpu.util_pct === null || gpu.util_pct === undefined) ? '—' : fmt(gpu.util_pct, 0);
    $('kGpuTemp').textContent = (gpu.temp_c === null || gpu.temp_c === undefined) ? '—' : fmt(gpu.temp_c, 0);
    $('kGpuMhz').textContent = (gpu.clock_mhz === null || gpu.clock_mhz === undefined) ? '—' : fmtInt(gpu.clock_mhz) + ' MHz';

    // ----- VRAM -----
    const totalBytes = (eng && eng.vram_total_bytes) || (vram && vram.total) || 0;
    const usedBytes = (eng && eng.vram_used_bytes) || (vram && vram.used) || 0;
    const procBudget = (eng && eng.vram_proc_budget_bytes) || (vram && vram.process_budget) || 0;
    const budgetBytes = (eng && eng.vram_budget_bytes) || 0;
    const denseBytes = (eng && eng.dense_bytes) || 0;
    const cacheBytes = eng ? (eng.slot_bytes || 0) * (eng.cache_slots || 0) : 0;
    $('kVramUsed').textContent = totalBytes ? fmt(gb(usedBytes), 2) : '—';
    $('kVramTotal').textContent = totalBytes ? '/ ' + fmt(gb(totalBytes), 1) + ' GB' : '/ — GB';
    $('kVramBudget').textContent = budgetBytes ? ('预算上限 ' + fmt(budgetBytes / 1048576, 0) + ' MiB') : '预算 —';
    $('kVramCache').textContent = cacheBytes ? fmt(gb(cacheBytes), 2) : '—';
    const otherBytes = Math.max(0, usedBytes - denseBytes - cacheBytes);
    const denom = Math.max(denseBytes + cacheBytes + otherBytes, 1);
    const pDense = denseBytes / denom * 100, pCache = cacheBytes / denom * 100;
    const pOther = otherBytes / denom * 100;
    $('vramDense').style.width = pDense.toFixed(1) + '%';
    $('vramCache').style.width = pCache.toFixed(1) + '%';
    $('vramOther').style.width = pOther.toFixed(1) + '%';
    $('vramLegend').innerHTML =
      '<span><i style="background:var(--chart-1)"></i>稠密 ' + fmt(gb(denseBytes), 2) + '</span>' +
      '<span><i style="background:var(--ok)"></i>专家缓存 ' + fmt(gb(cacheBytes), 2) + '</span>' +
      '<span><i style="background:var(--warn)"></i>其余 ' + fmt(gb(otherBytes), 2) + '</span>';

    // ----- expert cache -----
    let resident = 0;
    if (eng && eng.residency) {
      for (const layer of eng.residency) for (const w of layer) resident += popcount32(w);
    }
    const totalExperts = eng ? (eng.n_layer || 40) * (eng.n_expert || 256) : 10240;
    const hits = eng ? (eng.cache_hits || 0) : 0;
    const misses = eng ? (eng.cache_misses || 0) : 0;
    const hitRate = (hits + misses) > 0 ? hits / (hits + misses) * 100 : (stats && stats.hit_rate ? stats.hit_rate * 100 : null);
    $('kHit').textContent = hitRate === null ? '—' : fmt(hitRate, 1);
    $('hitMeter').style.width = (hitRate || 0).toFixed(1) + '%';
    $('kResident').textContent = fmtInt(resident);
    $('kSlots').textContent = eng ? '/ ' + fmtInt(totalExperts) : '/ —';
    const missMb = stats && stats.miss_mb_per_tok !== undefined ? stats.miss_mb_per_tok : (recent[0] && recent[0].miss_mb_per_tok);
    $('kMiss').textContent = (stats && stats.miss_mb_per_tok !== undefined) ? (fmt(stats.miss_mb_per_tok, 1) + ' MB / token') : '未命中 —';
    $('missMb').textContent = missMb !== undefined && missMb !== null ? fmt(missMb, 1) + ' MB/tok' : '—';
    if (eng) {
      const pool = (eng.pool_end || 0) - (eng.pool_start || 0);
      const perLayer = eng.n_layer ? Math.round((eng.pool_start || 0) / eng.n_layer) : 0;
      $('poolInfo').textContent = '每层 ' + perLayer + ' 槽 + 共享池 ' + fmtInt(pool) + ' 槽';
    } else {
      $('poolInfo').textContent = '池内共享 —';
    }

    // ----- system -----
    const ramUsed = gb(host.ram_used), ramTotal = gb(host.ram_total);
    $('kRam').textContent = host.ram_total ? fmt(ramUsed, 1) : '—';
    $('kRamTotal').textContent = host.ram_total ? '/ ' + fmt(ramTotal, 0) + ' GB' : '/ — GB';
    $('kCpu').textContent = (host.cpu_pct === null || host.cpu_pct === undefined) ? '—' : fmt(host.cpu_pct, 0);
    $('kPid').textContent = s.engine_pid ? ('haomana-native · PID ' + s.engine_pid) : '—';
    $('kRestarts').textContent = s.restarts !== undefined ? String(s.restarts) : '—';

    // ----- context & spec -----
    const ctxCap = cap || s.ctx || 0;
    $('ctxPill').textContent = 'ctx ' + fmtInt(ctxCap);
    let pos = 0;
    if (active) pos = (active.pos || 0) + (active.out || 0);
    else if (recent.length) pos = (recent[0].pos || 0) + (recent[0].out || 0);
    const pctCtx = ctxCap ? Math.min(100, pos / ctxCap * 100) : 0;
    const circ = 301.6;
    $('ctxRing').setAttribute('stroke-dashoffset', String(circ * (1 - pctCtx / 100)));
    $('ctxPct').textContent = ctxCap ? fmt(pctCtx, 0) + '%' : '—';
    $('ctxNum').textContent = fmtInt(pos) + ' / ' + fmtInt(ctxCap);
    const lastReq = active || recent[0];
    $('rPrompt').textContent = lastReq && lastReq.prompt ? (fmtInt(lastReq.prompt) + ' token') : '—';
    $('rReused').textContent = lastReq ? (fmtInt(lastReq.reused || 0) + ' token' + ((lastReq.reused || 0) === 0 ? '（新会话）' : '')) : '—';
    const mtpOn = eng ? !!eng.mtp_enabled : !!s.mtp;
    $('rMtp').textContent = mtpOn ? '开启' : '关闭';
    $('rMode').textContent = active && active.mode ? (active.mode === 'mtp' ? 'MTP 投机' : '普通解码') : '—';
    if (lastReq && lastReq.prefill_ms > 0) {
      const preTok = (lastReq.prompt || 0) - (lastReq.reused || 0);
      const pTps = preTok > 0 ? preTok / (lastReq.prefill_ms / 1000) : 0;
      $('rPrefill').textContent = fmt(lastReq.prefill_ms / 1000, 2) + ' s' + (pTps > 0 ? ' · ' + fmt(pTps, 0) + ' tok/s' : '');
    } else {
      $('rPrefill').textContent = '—';
    }
    const tokMs = (stats && stats.token_ms) || (lastReq && lastReq.token_ms) || (lastReq && lastReq.decode_ms && lastReq.out ? lastReq.decode_ms / lastReq.out : 0);
    const rTps = (stats && stats.tok_s) || (lastReq && lastReq.tok_s) || 0;
    $('rDecode').textContent = tokMs > 0 ? (fmt(tokMs, 1) + ' ms/tok · ' + fmt(rTps, 1) + ' tok/s') : (rTps > 0 ? fmt(rTps, 1) + ' tok/s' : '—');
    const mMb = stats && stats.miss_mb_per_tok !== undefined ? stats.miss_mb_per_tok : (lastReq && lastReq.miss_mb_per_tok);
    $('rMiss').textContent = (mMb !== undefined && mMb !== null) ? (fmt(mMb, 1) + ' MB / token') : '—';

    // ----- expert residency (plan B honeycomb) -----
    lastResidency = eng ? eng.residency : null;
    lastMeta = eng || null;
    if (eng) {
      $('hexSub').textContent = (eng.n_layer || 40) + ' 层 × ' + (eng.n_expert || 256) + ' 专家 · 每格 = 同层连续 16 个专家，色块深浅 = 组内驻留数（最多 16）';
      $('hexTotal').textContent = '显存驻留 ' + fmtInt(resident) + ' / ' + fmtInt(totalExperts) + ' · ' + fmt(totalExperts ? resident / totalExperts * 100 : 0, 1) + '%';
      $('hexHit').textContent = '命中率 ' + (hitRate === null ? '—' : fmt(hitRate, 1) + '%');
      $('hexState').textContent = '已加载';
      $('sideSlots').textContent = fmtInt(eng.cache_slots);
      $('sideUsed').textContent = fmtInt(resident);
      $('sideRes').textContent = fmtInt(resident) + ' / ' + fmtInt(totalExperts);
      const pool = (eng.pool_end || 0) - (eng.pool_start || 0);
      $('sidePool').textContent = fmtInt(pool) + ' 槽';
    } else {
      $('hexSub').textContent = '40 层 × 256 专家 · 模型未加载';
      $('hexTotal').textContent = '显存驻留 — / —';
      $('hexHit').textContent = '命中率 —';
      $('hexState').textContent = '未加载';
      $('sideSlots').textContent = '—';
      $('sideUsed').textContent = '—';
      $('sideRes').textContent = '—';
      $('sidePool').textContent = '—';
    }
    drawHex();

    // ----- recent requests -----
    const rows = [];
    if (active) {
      const out = active.out || 0;
      const elapsed = active.elapsed_ms || 0;
      const ttft = active.ttft_ms || 0;
      const tps = (out > 0 && elapsed > ttft) ? out / ((elapsed - ttft) / 1000) : 0;
      const preTok = (active.prompt || 0) - (active.reused || 0);
      const pTps = active.prefill_ms > 0 && preTok > 0 ? preTok / (active.prefill_ms / 1000) : 0;
      rows.push(
        '<tr><td>' + timeStr(active.started_ms) + '</td><td><span class="warntxt">● ' + (active.status === 'prefill' ? '预填充' : '生成中') + '</span></td>' +
        '<td class="num">' + fmtInt(active.prompt || 0) + '</td><td class="num">' + fmtInt(active.reused || 0) + '</td><td class="num">' + fmtInt(out) + '</td>' +
        '<td class="num">' + (pTps ? fmt(pTps, 0) : '—') + '</td><td class="num">' + (tps ? fmt(tps, 1) : '—') + '</td><td class="num">' + fmt(elapsed / 1000, 1) + ' s</td></tr>'
      );
    }
    for (const r of recent.slice(0, 6)) {
      const dur = r.finished_ms && r.started_ms ? (r.finished_ms - r.started_ms) / 1000 : (r.elapsed_ms || 0) / 1000;
      const st = r.status === 'done' ? '<span class="oktxt">● 完成</span>' : (r.status === 'cancelled' ? '<span class="muted">○ 已取消</span>' : '<span class="warntxt">● ' + r.status + '</span>');
      const preTok = (r.prompt || 0) - (r.reused || 0);
      const pTps = r.prefill_ms > 0 && preTok > 0 ? preTok / (r.prefill_ms / 1000) : 0;
      rows.push(
        '<tr><td>' + timeStr(r.started_ms || r.finished_ms) + '</td><td>' + st + '</td>' +
        '<td class="num">' + fmtInt(r.prompt || 0) + '</td><td class="num">' + fmtInt(r.reused || 0) + '</td><td class="num">' + fmtInt(r.out || 0) + '</td>' +
        '<td class="num">' + (pTps ? fmt(pTps, 0) : '—') + '</td><td class="num">' + fmt(r.tok_s || 0, 1) + '</td><td class="num">' + fmt(dur, 1) + ' s</td></tr>'
      );
    }
    $('recentBody').innerHTML = rows.length ? rows.join('') : '<tr><td colspan="8" class="muted">暂无请求记录</td></tr>';
    $('recentSub').textContent = '会话开始以来 ' + (recent.length + (active ? 1 : 0)) + ' 条 · 显示最近 ' + Math.min(6, rows.length) + ' 条';

    // ----- log ticker -----
    const logs = tel.logs || [];
    const last = logs.length ? logs[logs.length - 1] : null;
    if (last) {
      $('logTime').textContent = timeStr(last.ts);
      $('logTag').textContent = last.tag || 'engine';
      $('logText').textContent = last.text || '';
    } else {
      $('logTime').textContent = '—';
      $('logTag').textContent = 'engine';
      $('logText').textContent = s.ready ? 'engine ready' : 'waiting for engine';
    }

    // ----- models page -----
    renderModelsPage();
    // ----- api page -----
    renderApiPage();
  }

  function popcount32(x) {
    x = x >>> 0;
    x = x - ((x >>> 1) & 0x55555555);
    x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
    return (((x + (x >>> 4)) & 0x0F0F0F0F) * 0x01010101) >>> 24;
  }

  // count of resident experts in layer l, experts [a, b)
  function countIn(l, a, b) {
    if (!lastResidency || !lastResidency[l]) return 0;
    const layer = lastResidency[l];
    let c = 0;
    for (let e = a; e < b; e++) {
      const w = layer[e >> 5] || 0;
      if ((w >>> (e & 31)) & 1) c++;
    }
    return c;
  }

  // ---------- sparkline ----------
  function drawSpark() {
    const pts = history.filter((h) => h.decode > 0).slice(-60);
    const line = $('sparkLine');
    if (pts.length < 2) { line.setAttribute('points', ''); $('sparkMeta').textContent = '—'; return; }
    const max = Math.max(...pts.map((p) => p.decode), 1) * 1.1;
    const W = 260, H = 40;
    const xy = pts.map((p, i) => {
      const x = (i / (pts.length - 1)) * W;
      const y = H - (p.decode / max) * H;
      return x.toFixed(1) + ',' + y.toFixed(1);
    });
    line.setAttribute('points', xy.join(' '));
    const peak = Math.max(...pts.map((p) => p.decode));
    const avg = pts.reduce((a, p) => a + p.decode, 0) / pts.length;
    $('sparkMeta').textContent = '峰值 ' + fmt(peak, 1) + ' · 平均 ' + fmt(avg, 1);
  }

  // ---------- throughput chart ----------
  function drawChart() {
    const svg = $('chart');
    const now = Date.now();
    const win = chartWin * 1000;
    const pts = history.filter((h) => now - h.t <= win);
    const W = 660, H = 190, L = 44, R = 650, T = 20, B = 160;
    const allDec = pts.map((p) => p.decode).filter((v) => v > 0);
    const maxDec = Math.max(60, ...allDec) * 1.15;
    const pre = pts.filter((p) => p.prefill > 0);
    const NS = 'http://www.w3.org/2000/svg';
    const g = document.createElementNS(NS, 'g');
    const el = (tag, attrs, text) => {
      const e = document.createElementNS(NS, tag);
      for (const k in attrs) e.setAttribute(k, attrs[k]);
      if (text !== undefined) e.textContent = text;
      g.appendChild(e);
      return e;
    };
    // grid
    for (let i = 0; i <= 3; i++) {
      const y = T + (B - T) * i / 3;
      el('line', { x1: L, y1: y, x2: R, y2: y, stroke: 'var(--chart-grid)', 'stroke-width': 1 });
      el('text', { x: L - 8, y: y + 4, 'text-anchor': 'end', class: 'axis' }, fmt(maxDec * (1 - i / 3), 0));
    }
    el('line', { x1: L, y1: B, x2: R, y2: B, stroke: 'var(--chart-grid)', 'stroke-width': 1 });
    // decode line
    if (pts.length >= 2) {
      const coords = pts.map((p) => {
        const x = L + (1 - (now - p.t) / win) * (R - L);
        const y = B - (p.decode / maxDec) * (B - T);
        return [x, y];
      });
      // split into runs of activity
      const runs = [];
      let cur = [];
      for (let i = 0; i < coords.length; i++) {
        if (pts[i].decode > 0) cur.push(coords[i]);
        else { if (cur.length > 1) runs.push(cur); cur = []; }
      }
      if (cur.length > 1) runs.push(cur);
      for (const run of runs) {
        const d = run.map((c, i) => (i ? 'L' : 'M') + c[0].toFixed(1) + ',' + c[1].toFixed(1)).join(' ');
        el('path', { d: d + ' L' + run[run.length - 1][0].toFixed(1) + ',' + B + ' L' + run[0][0].toFixed(1) + ',' + B + ' Z', fill: 'var(--accent-soft)', stroke: 'none' });
        el('path', { d: d, fill: 'none', stroke: 'var(--chart-1)', 'stroke-width': 2.2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' });
      }
    }
    // prefill spikes
    for (const p of pre) {
      const x = L + (1 - (now - p.t) / win) * (R - L);
      const y = B - Math.min(1, p.prefill / maxDec) * (B - T);
      el('line', { x1: x, y1: B, x2: x, y2: y, stroke: 'var(--chart-2)', 'stroke-width': 2, 'stroke-dasharray': '4 3' });
    }
    // axis labels
    el('text', { x: L, y: 178, class: 'axis' }, '-' + chartWin + 's');
    el('text', { x: R, y: 178, 'text-anchor': 'end', class: 'axis' }, '现在');
    svg.innerHTML = '';
    svg.appendChild(g);
    const curDec = pts.length ? pts[pts.length - 1].decode : 0;
    const curPre = pre.length ? pre[pre.length - 1].prefill : 0;
    $('chartNow').textContent = '当前 decode ' + (curDec ? fmt(curDec, 1) : '—') + ' · prefill ' + (curPre ? fmt(curPre, 0) : '—');
  }
  $('chartSeg').addEventListener('click', (ev) => {
    const b = ev.target.closest('button'); if (!b) return;
    chartWin = Number(b.dataset.win);
    $('chartSeg').querySelectorAll('button').forEach((x) => {
      const on = x === b;
      x.style.background = on ? 'var(--panel)' : 'transparent';
      x.style.color = on ? 'var(--accent)' : 'var(--text-2)';
      x.style.fontWeight = on ? '600' : '400';
    });
    drawChart();
  });

  // ---------- plan B honeycomb: 40 layers (x) x 16 groups (y) ----------
  function drawHex() {
    const cv = $('expertHex');
    if (!cv || !cv.clientWidth) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const W = cv.clientWidth, H = cv.clientHeight;
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
    const c = cv.getContext('2d'); c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, W, H);
    const cols = 40, rows = 16;
    const r = Math.min(W / (cols * Math.sqrt(3) + Math.sqrt(3) / 2), H / (1.5 * (rows - 1) + 2)) * 0.96;
    const stepX = Math.sqrt(3) * r, stepY = 1.5 * r;
    const ox = (W - (cols * stepX + stepX / 2)) / 2 + stepX / 2;
    const oy = (H - (1.5 * (rows - 1) * r + 2 * r)) / 2 + r;
    const ok = cssv('--ok'), faint = cssv('--line');
    const nLayer = (lastMeta && lastMeta.n_layer) || 40;
    const nExpert = (lastMeta && lastMeta.n_expert) || 256;
    const groups = Math.max(1, Math.ceil(nExpert / 16));
    let idx = 0;
    for (let row = 0; row < rows; row++) {
      for (let col = 0; col < cols; col++, idx++) {
        const x = ox + col * stepX + ((row & 1) ? stepX / 2 : 0);
        const y = oy + row * stepY;
        c.beginPath();
        for (let k = 0; k < 6; k++) {
          const ang = Math.PI / 180 * (60 * k - 30);
          const px = x + r * Math.cos(ang) * 0.86, py = y + r * Math.sin(ang) * 0.86;
          if (k === 0) c.moveTo(px, py); else c.lineTo(px, py);
        }
        c.closePath();
        const k = (col < nLayer && row < groups && lastResidency) ? countIn(col, row * 16, Math.min(row * 16 + 16, nExpert)) : 0;
        if (k > 0) {
          const a = Math.max(0.12, Math.min(1, k / 16));
          c.fillStyle = ok; c.globalAlpha = 0.15 + 0.85 * a; c.fill();
        } else {
          c.strokeStyle = faint; c.lineWidth = 1; c.stroke();
        }
      }
    }
    c.globalAlpha = 1;
    if (hexHover >= 0) {
      const row = Math.floor(hexHover / cols), col = hexHover % cols;
      const x = ox + col * stepX + ((row & 1) ? stepX / 2 : 0), y = oy + row * stepY;
      c.beginPath();
      for (let k = 0; k < 6; k++) {
        const ang = Math.PI / 180 * (60 * k - 30);
        const px = x + r * Math.cos(ang) * 0.86, py = y + r * Math.sin(ang) * 0.86;
        if (k === 0) c.moveTo(px, py); else c.lineTo(px, py);
      }
      c.closePath(); c.strokeStyle = cssv('--text'); c.lineWidth = 1.8; c.stroke();
    }
    hexGeom = { r, stepX, stepY, ox, oy, cols, rows };
  }
  function pickHex(cv, ev) {
    const g = hexGeom; if (!g) return -1;
    const rc = cv.getBoundingClientRect();
    const mx = ev.clientX - rc.left, my = ev.clientY - rc.top;
    const row = Math.round((my - g.oy) / g.stepY);
    for (let dr = -1; dr <= 1; dr++) {
      const rr = row + dr; if (rr < 0 || rr >= g.rows) continue;
      const col = Math.round((mx - g.ox - ((rr & 1) ? g.stepX / 2 : 0)) / g.stepX);
      if (col < 0 || col >= g.cols) continue;
      const cx = g.ox + col * g.stepX + ((rr & 1) ? g.stepX / 2 : 0), cy = g.oy + rr * g.stepY;
      if (Math.hypot(mx - cx, my - cy) <= g.r) return rr * g.cols + col;
    }
    return -1;
  }
  (function initHex() {
    const cv = $('expertHex');
    if (!cv) return;
    const tip = $('hexTip');
    const defTip = '悬停任意六边形查看 层 / 专家范围 / 驻留数';
    cv.addEventListener('mousemove', (ev) => {
      const idx = pickHex(cv, ev);
      if (idx !== hexHover) {
        hexHover = idx;
        drawHex();
        if (idx < 0) {
          if (tip) tip.textContent = defTip;
        } else {
          const row = Math.floor(idx / 40), col = idx % 40;
          const nExpert = (lastMeta && lastMeta.n_expert) || 256;
          const a = row * 16, b = Math.min(a + 15, nExpert - 1);
          const k = countIn(col, a, Math.min(a + 16, nExpert));
          if (tip) tip.textContent = '第 ' + col + ' 层 · 专家 ' + a + '–' + b + ' · ' + k + '/16 驻留' + (lastResidency ? '' : '（模型未加载）');
        }
      }
    });
    cv.addEventListener('mouseleave', () => {
      hexHover = -1;
      drawHex();
      if (tip) tip.textContent = defTip;
    });
    window.addEventListener('resize', () => { drawHex(); drawChart(); });
  })();

  // ---------- models page ----------
  let cfg = null;
  let modelsFolder = '';
  let modelsList = [];
  function renderModelsPage() {
    if (!tel) return;
    const s = tel.server || {};
    const eng = tel.engine;
    $('mHeroName').textContent = s.model || '—';
    const ready = !!s.ready;
    $('mHeroPill').className = 'pill ' + (ready ? 'ok' : '');
    $('mHeroDot').className = 'dot ' + (ready ? 'ok' : '');
    $('mHeroState').textContent = ready ? '运行中' : (s.last_error ? '出错' : (s.engine_pid ? '加载中' : '未加载'));
    const size = modelsList.length && modelsList.find((m) => normPath(m.file) === normPath(s.model_path));
    $('mHeroMeta').textContent = (s.model_path || '—') + (size ? ' · ' + fmt(gb(size.size_bytes), 1) + ' GB' : '') + ' · ctx ' + fmtInt(s.ctx) + (s.mtp ? ' · MTP 开' : '') + (s.last_error ? ' · ' + s.last_error : '');
    $('mRunInfo').textContent = ready ? ('运行中 · PID ' + (s.engine_pid || '—')) : (s.last_error ? '引擎错误' : '未运行');
    if (eng) {
      const dense = eng.dense_bytes || 0;
      const cache = (eng.slot_bytes || 0) * (eng.cache_slots || 0);
      const kv = Math.max(0, (eng.vram_used_bytes || 0) - dense - cache);
      $('mMem').textContent = fmt(gb(dense), 2) + ' GB 稠密 · ' + fmt(gb(cache), 2) + ' GB 专家缓存 · ' + fmt(gb(kv), 2) + ' GB 其他';
      const pool = (eng.pool_end || 0) - (eng.pool_start || 0);
      const perLayer = eng.n_layer ? Math.round((eng.pool_start || 0) / eng.n_layer) : 0;
      $('mSlots').textContent = fmtInt(eng.cache_slots) + ' 个（每层 ' + perLayer + ' + 共享池 ' + fmtInt(pool) + '）';
    } else {
      $('mMem').textContent = '—';
      $('mSlots').textContent = '—';
    }
    $('mPid').textContent = s.engine_pid ? ('haomana-native · PID ' + s.engine_pid) : '—';
    $('mCfgPath').textContent = s.settings_path || '—';
  }

  async function fetchConfig() {
    try {
      const r = await fetch('/api/config');
      cfg = await r.json();
    } catch (e) { return; }
    $('modelNameInput').value = cfg.model_name || '';
    $('apiHost').value = cfg.host || '';
    $('apiPort').value = cfg.port || '';
    $('apiModelName').value = cfg.model_name || '';
    $('apiKey').value = cfg.api_key || '';
    $('vramRange').value = cfg.vram_mb || 7000;
    $('vramVal').textContent = String(cfg.vram_mb || 7000);
    setCtxPills(cfg.ctx || 8192);
    const mtpOn = !!cfg.mtp;
    $('mtpSwitch').classList.toggle('on', mtpOn);
    $('mtpHint').textContent = mtpOn ? '开启（约 −640 缓存槽）' : '关闭（开启后约 −640 缓存槽）';
    const folder = cfg.folder || ((cfg.model || '').replace(/[\\/][^\\/]*$/, ''));
    if (folder && folder !== modelsFolder) {
      $('folderPath').textContent = folder;
      loadFolder(folder);
    } else if (!$('folderPath').textContent || $('folderPath').textContent === '—') {
      $('folderPath').textContent = folder || '—';
    }
  }

  async function loadFolder(folder) {
    modelsFolder = folder;
    $('folderPath').textContent = folder;
    $('modelList').innerHTML = '<div class="muted" style="font-size:12px;padding:8px 0">读取中…</div>';
    try {
      const r = await fetch('/api/models?folder=' + encodeURIComponent(folder));
      const j = await r.json();
      if (!r.ok) throw new Error((j && j.error && j.error.message) || 'HTTP ' + r.status);
      modelsList = j.models || [];
      renderModelList();
    } catch (e) {
      modelsList = [];
      $('modelList').innerHTML = '<div class="muted" style="font-size:12px;padding:8px 0">无法读取文件夹：' + String(e.message || e) + '</div>';
    }
  }
  function renderModelList() {
    const s = (tel && tel.server) || {};
    if (!modelsList.length) {
      $('modelList').innerHTML = '<div class="muted" style="font-size:12px;padding:8px 0">该文件夹中没有 .gguf 模型</div>';
      return;
    }
    $('modelList').innerHTML = modelsList.map((m) => {
      const running = s.ready && normPath(s.model_path) === normPath(m.file);
      const tag = running ? '<span class="pill ok">运行中</span>' : (normPath(s.model_path) === normPath(m.file) ? '<span class="pill warn">已选</span>' : '<span class="pill">未加载</span>');
      const parts = [fmt(gb(m.size_bytes), 1) + ' GB', m.trunk ? '主干' : '', m.ple ? 'PLE 分片' : '', m.mtp ? 'MTP 草稿' : ''].filter(Boolean).join(' · ');
      return '<div class="model-item">' +
        '<div class="fi"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 7h16M4 12h16M4 17h10"/></svg></div>' +
        '<div class="info"><b>' + escapeHtml(m.name) + '</b><span>' + escapeHtml(parts) + '</span></div>' +
        tag +
        '<button class="btn sm" data-load="' + encodeURIComponent(m.file) + '" data-name="' + encodeURIComponent(m.name.replace(/\.gguf$/i, '')) + '">' + (running ? '重新加载' : '加载') + '</button>' +
        '</div>';
    }).join('');
    $('modelList').querySelectorAll('button[data-load]').forEach((b) => {
      b.addEventListener('click', async () => {
        const file = decodeURIComponent(b.dataset.load);
        try {
          await postJson('/api/config', { model: file, folder: modelsFolder });
          await postJson('/api/reload', { model: file });
          toast('正在加载 ' + decodeURIComponent(b.dataset.name), true);
          setTimeout(fetchConfig, 600);
        } catch (e) { toast('加载失败：' + e.message, false); }
      });
    });
  }
  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  // ---------- models page controls ----------
  function setCtxPills(ctx) {
    const known = [4096, 8192, 16384, 32768];
    let custom = null;
    if (!known.includes(ctx)) custom = ctx;
    $('ctxPills').querySelectorAll('button').forEach((b) => {
      const v = b.dataset.ctx;
      const on = custom === null ? Number(v) === ctx : v === 'custom';
      b.classList.toggle('on', on);
    });
    $('ctxCustom').style.display = custom !== null ? '' : 'none';
    if (custom !== null) $('ctxCustom').value = String(custom);
    updateCtxHint();
  }
  function currentCtx() {
    const on = $('ctxPills').querySelector('button.on');
    if (!on) return 8192;
    if (on.dataset.ctx === 'custom') {
      const v = parseInt($('ctxCustom').value, 10);
      return (v >= 2048 && v <= 131072) ? v : 8192;
    }
    return Number(on.dataset.ctx);
  }
  function updateCtxHint() {
    const v = currentCtx();
    if (v === 4096) $('ctxHint').textContent = '4K · KV 约 0.18 GB · 专家缓存约 2620 槽';
    else if (v === 8192) $('ctxHint').textContent = '8K · KV 约 0.35 GB · 专家缓存约 2400 槽';
    else if (v === 16384) $('ctxHint').textContent = '16K · KV 约 0.70 GB · 专家缓存约 2180 槽';
    else if (v === 32768) $('ctxHint').textContent = '32K · KV 约 1.40 GB · 专家缓存约 1740 槽';
    else $('ctxHint').textContent = '自定义 ' + v + ' · KV 随长度线性增长，会相应减少专家缓存槽位';
  }
  $('ctxPills').addEventListener('click', (ev) => {
    const b = ev.target.closest('button'); if (!b) return;
    $('ctxPills').querySelectorAll('button').forEach((x) => x.classList.remove('on'));
    b.classList.add('on');
    $('ctxCustom').style.display = b.dataset.ctx === 'custom' ? '' : 'none';
    if (b.dataset.ctx === 'custom') $('ctxCustom').focus();
    updateCtxHint();
  });
  $('ctxCustom').addEventListener('input', updateCtxHint);
  $('vramRange').addEventListener('input', () => {
    $('vramVal').textContent = $('vramRange').value;
  });
  $('mtpSwitch').addEventListener('click', () => {
    const on = !$('mtpSwitch').classList.contains('on');
    $('mtpSwitch').classList.toggle('on', on);
    $('mtpHint').textContent = on ? '开启（约 −640 缓存槽）' : '关闭（开启后约 −640 缓存槽）';
  });
  $('pickFolderBtn').addEventListener('click', () => {
    const cur = $('folderPath').textContent;
    const p = window.prompt('输入模型文件夹路径（只读取该文件夹）', cur && cur !== '—' ? cur : '');
    if (p && p.trim()) loadFolder(p.trim());
  });
  $('pickGgufBtn').addEventListener('click', async () => {
    const p = window.prompt('输入 .gguf 文件完整路径（会只列出该文件所在文件夹）', '');
    if (!p || !p.trim()) return;
    const file = p.trim().replace(/\//g, '\\');
    const folder = file.replace(/\\[^\\]*$/, '');
    await loadFolder(folder);
    try {
      await postJson('/api/config', { model: file, folder });
      await postJson('/api/reload', { model: file });
      toast('正在加载所选模型', true);
      setTimeout(fetchConfig, 600);
    } catch (e) { toast('加载失败：' + e.message, false); }
  });
  $('reloadBtn').addEventListener('click', async () => {
    try {
      const body = {
        ctx: currentCtx(),
        mtp: $('mtpSwitch').classList.contains('on'),
        vram_mb: Number($('vramRange').value),
        model_name: $('modelNameInput').value.trim(),
      };
      if (cfg && cfg.model) body.model = cfg.model;
      await postJson('/api/reload', body);
      $('savedHint').style.display = 'none';
      toast('正在重新加载模型…', true);
      setTimeout(fetchConfig, 600);
    } catch (e) { toast('重新加载失败：' + e.message, false); }
  });
  $('unloadBtn').addEventListener('click', async () => {
    try {
      await postJson('/api/unload');
      toast('模型已卸载', true);
    } catch (e) { toast('卸载失败：' + e.message, false); }
  });
  $('saveParamsBtn').addEventListener('click', async () => {
    try {
      const body = {
        ctx: currentCtx(),
        mtp: $('mtpSwitch').classList.contains('on'),
        vram_mb: Number($('vramRange').value),
      };
      if (cfg && cfg.model) body.model = cfg.model;
      if (cfg && cfg.folder) body.folder = cfg.folder;
      if ($('modelNameInput').value.trim()) body.model_name = $('modelNameInput').value.trim();
      await postJson('/api/config', body);
      const h = $('savedHint');
      h.textContent = '已保存，等待重新加载后生效';
      h.style.display = 'inline-flex';
      h.classList.remove('ok');
      await fetchConfig();
    } catch (e) { toast('保存失败：' + e.message, false); }
  });
  $('resetParamsBtn').addEventListener('click', () => { fetchConfig(); $('savedHint').style.display = 'none'; });

  // ---------- api page ----------
  function renderApiPage() {
    if (!tel) return;
    const s = tel.server || {};
    const base = s.base_url || ('http://' + location.host + '/v1');
    $('epBase').textContent = base;
    // LAN address: real IP of this machine when the server listens on all
    // interfaces (or on that IP); otherwise explain how to enable it.
    if (s.lan_open && s.lan_base_url) {
      $('epLan').textContent = s.lan_base_url;
      $('epLanHint').textContent = '手机 / 其他设备（需与电脑同一局域网）填这个地址即可接入。';
    } else if (s.lan_ip && s.host !== '0.0.0.0' && s.host !== s.lan_ip) {
      $('epLan').textContent = 'http://' + s.lan_ip + ':' + s.port + '/v1';
      $('epLanHint').textContent = '当前只监听 ' + s.host + '，局域网其他设备访问不到。请用 --host 0.0.0.0 启动服务（桌面快捷方式已这样设置）。';
    } else {
      $('epLan').textContent = '未启用';
      $('epLanHint').textContent = '请用 --host 0.0.0.0 启动服务（桌面快捷方式已这样设置）。';
    }
    $('epModel').textContent = s.model || '—';
    $('epHealth').textContent = s.health_url || ('http://' + location.host + '/health');
    $('healthLine').textContent = '/health → model_resident: ' + (s.ready ? 'true' : 'false');
    $('apiPill').innerHTML = '<span class="dot ' + (s.ready ? 'ok' : '') + '"></span>' + (s.ready ? '服务运行中 · 模型已加载' : '服务运行中 · 模型未加载');
    if (!$('apiHost').value) $('apiHost').value = (s.host === '0.0.0.0' ? '0.0.0.0（所有网卡）' : (s.host || ''));
    if (!$('apiPort').value) $('apiPort').value = s.port || '';
    if (!$('apiModelName').value) $('apiModelName').value = s.model || '';
    renderCodeSample();
  }
  function renderCodeSample() {
    if (!tel) return;
    const s = tel.server || {};
    const base = s.base_url || ('http://' + location.host + '/v1');
    const model = (cfg && cfg.model_name) || s.model || 'model';
    const kind = ($('codeSeg').querySelector('button.on') || {}).dataset?.kind || 'sdk';
    if (kind === 'curl') {
      $('codeSample').textContent =
        'curl ' + base + '/chat/completions \\\n' +
        '  -H "Content-Type: application/json" \\\n' +
        '  -d \'{"model":"' + model + '","stream":true,"messages":[{"role":"user","content":"用三句话解释天空为什么是蓝色的。"}]}\'';
    } else {
      $('codeSample').textContent =
        'from openai import OpenAI\n\n' +
        'client = OpenAI(base_url="' + base + '", api_key="not-needed")\n' +
        'resp = client.chat.completions.create(\n' +
        '    model="' + model + '",\n' +
        '    messages=[{"role": "user", "content": "用三句话解释天空为什么是蓝色的。"}],\n' +
        '    stream=True,\n' +
        ')\n' +
        'for chunk in resp:\n' +
        '    print(chunk.choices[0].delta.content or "", end="", flush=True)';
    }
  }
  $('codeSeg').addEventListener('click', (ev) => {
    const b = ev.target.closest('button'); if (!b) return;
    $('codeSeg').querySelectorAll('button').forEach((x) => {
      const on = x === b;
      x.style.background = on ? 'var(--panel)' : 'transparent';
      x.style.color = on ? 'var(--accent)' : 'var(--text-2)';
      x.style.fontWeight = on ? '600' : '400';
    });
    renderCodeSample();
  });
  document.querySelectorAll('.copybtn').forEach((b) => {
    b.addEventListener('click', async () => {
      const el = $(b.dataset.copy);
      let text = el ? el.textContent : '';
      if (!text || text === '—' || text === '未启用' || text.startsWith('http://<')) {
        toast('该地址当前不可用', false);
        return;
      }
      try {
        await navigator.clipboard.writeText(text);
      } catch (e) {
        const ta = document.createElement('textarea');
        ta.value = text; document.body.appendChild(ta); ta.select();
        try { document.execCommand('copy'); } catch (e2) {}
        ta.remove();
      }
      const old = b.textContent;
      b.textContent = '已复制';
      setTimeout(() => { b.textContent = old; }, 1200);
    });
  });
  $('genKeyBtn').addEventListener('click', () => {
    const arr = new Uint8Array(24);
    (crypto || window.msCrypto).getRandomValues(arr);
    const key = 'hm-' + Array.from(arr, (x) => x.toString(16).padStart(2, '0')).join('');
    $('apiKey').value = key;
  });
  $('apiSaveBtn').addEventListener('click', async () => {
    try {
      const body = {
        model_name: $('apiModelName').value.trim(),
        api_key: $('apiKey').value.trim(),
      };
      await postJson('/api/config', body);
      const h = $('apiSavedHint');
      h.style.display = 'inline-flex';
      h.textContent = '已保存，等待重新加载后生效';
      await fetchConfig();
    } catch (e) { toast('保存失败：' + e.message, false); }
  });

  // ---------- boot ----------
  fetchConfig();
  poll();
  setInterval(poll, 1000);
  // refresh config occasionally so other pages stay in sync
  setInterval(fetchConfig, 15000);
})();
