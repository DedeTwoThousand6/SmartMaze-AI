/* SMARTMAZE AI - Simulasi robot (sprite pixel digenerate dari kode, tanpa file gambar) */
(function () {
  'use strict';

  const CFG = window.SMARTMAZE;
  if (!CFG) return;

  // ------------------------------------------------------------
  // Sprite pixel 8x8 (karakter '.' = transparan)
  // ------------------------------------------------------------
  const SPRITES = {
    floor: {
      map: ['aaaaaaaa', 'aaabaaaa', 'aaaaaaaa', 'aaaaaaba',
            'aaaaaaaa', 'abaaaaaa', 'aaaaabaa', 'aaaaaaaa'],
      pal: { a: '#24304f', b: '#2c3a60' }
    },
    wall: {
      map: ['mmmmmmmm', 'hbbbmhbb', 'bbbbmbbb', 'bbbbmbbb',
            'mmmmmmmm', 'mhbbbmhb', 'mbbbbmbb', 'mbbbbmbb'],
      pal: { m: '#3b1f1a', b: '#8b4a3a', h: '#b8664f' }
    },
    goal: {
      map: ['...yy...', '...yy...', 'yyyyyyyy', '.yyoooy.',
            '..yooy..', '.yyyyyy.', '.yy..yy.', 'yy....yy'],
      pal: { y: '#ffd34e', o: '#ff9f1c' }
    },
    robot: {
      map: ['...yy...', '..cccc..', '.ckccck.', '.cccccc.',
            'cccwwccc', 'c.cccc.c', '..cccc..', '.gg..gg.'],
      pal: { y: '#ffd34e', c: '#4ee1ff', k: '#1a1c2c', w: '#ffffff', g: '#8a8fa8' }
    }
  };

  function spriteURL(def) {
    let rects = '';
    def.map.forEach(function (row, y) {
      for (let x = 0; x < row.length; x++) {
        const color = def.pal[row[x]];
        if (color) {
          rects += "<rect x='" + x + "' y='" + y + "' width='1' height='1' fill='" + color + "'/>";
        }
      }
    });
    const svg = "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 8 8' shape-rendering='crispEdges'>" +
      rects + '</svg>';
    return 'url("data:image/svg+xml,' + encodeURIComponent(svg) + '")';
  }

  // ------------------------------------------------------------
  // Elemen DOM
  // ------------------------------------------------------------
  const $ = function (id) { return document.getElementById(id); };
  const mazeEl = $('maze');
  const robotEl = $('robot');
  const logEl = $('log');
  const speedEl = $('speed');
  const policyEl = $('togglePolicy');
  const btn = {
    start: $('btnStart'), pause: $('btnPause'),
    step: $('btnStep'), reset: $('btnReset')
  };
  const hud = {
    status: $('hudStatus'), steps: $('hudSteps'), reward: $('hudReward'),
    pos: $('hudPos'), state: $('hudState'), action: $('hudAction'), min: $('hudMin')
  };

  Object.keys(SPRITES).forEach(function (name) {
    mazeEl.style.setProperty('--spr-' + name, spriteURL(SPRITES[name]));
  });

  // ------------------------------------------------------------
  // Status simulasi
  // ------------------------------------------------------------
  const DELAYS = [900, 600, 380, 220, 100];
  const ACTION_LABELS = {
    Left: 'KIRI', Down: 'BAWAH', Right: 'KANAN', Up: 'ATAS'
  };

  let cells = [];
  let state = 0;
  let steps = 0;
  let totalReward = 0;
  let visited = new Set();
  let running = false;
  let finished = false;
  let busy = false;
  let epoch = 0;     // naik saat reset, membatalkan respons lama
  let loopId = 0;    // naik saat start/pause, mencegah loop ganda

  const obstacleSet = new Set(CFG.obstacles.map(function (p) { return p[0] + ',' + p[1]; }));

  function sleep(ms) { return new Promise(function (resolve) { setTimeout(resolve, ms); }); }
  function delay() { return DELAYS[parseInt(speedEl.value, 10) - 1]; }

  function applySpeed() {
    const move = Math.max(120, Math.min(450, Math.round(delay() * 0.6)));
    mazeEl.style.setProperty('--move-ms', move + 'ms');
  }

  // ------------------------------------------------------------
  // Membangun grid
  // ------------------------------------------------------------
  function buildGrid() {
    const frag = document.createDocumentFragment();
    cells = [];
    for (let r = 0; r < CFG.rows; r++) {
      const rowCells = [];
      for (let c = 0; c < CFG.cols; c++) {
        const el = document.createElement('div');
        el.className = 'cell';
        if (obstacleSet.has(r + ',' + c)) {
          el.classList.add('obstacle');
          el.title = 'Obstacle';
        } else {
          const arrow = document.createElement('span');
          arrow.className = 'arrow';
          arrow.textContent = (CFG.policy[r] && CFG.policy[r][c]) || '';
          el.appendChild(arrow);
        }
        if (r === CFG.start[0] && c === CFG.start[1]) {
          el.classList.add('start');
          const label = document.createElement('span');
          label.className = 'label';
          label.textContent = 'S';
          el.appendChild(label);
        }
        if (r === CFG.goal[0] && c === CFG.goal[1]) {
          const goal = document.createElement('div');
          goal.className = 'goal-sprite';
          goal.title = 'Goal';
          el.appendChild(goal);
        }
        frag.appendChild(el);
        rowCells.push(el);
      }
      cells.push(rowCells);
    }
    mazeEl.insertBefore(frag, robotEl);
  }

  function placeRobot(r, c) {
    robotEl.style.left = (c * 100 / CFG.cols) + '%';
    robotEl.style.top = (r * 100 / CFG.rows) + '%';
  }

  // ------------------------------------------------------------
  // HUD dan log
  // ------------------------------------------------------------
  function setStatus(text, kind) {
    hud.status.textContent = text.toUpperCase();
    hud.status.className = 'px-badge ' + (kind || 'info');
  }

  function updateHUD(r, c, actionName) {
    hud.steps.textContent = steps;
    hud.reward.textContent = totalReward;
    hud.pos.textContent = '(' + r + ',' + c + ')';
    hud.state.textContent = state;
    if (actionName) hud.action.textContent = ACTION_LABELS[actionName] || actionName;
  }

  function log(message, kind) {
    const line = document.createElement('div');
    line.className = 'log-line ' + (kind || '');
    line.textContent = '> ' + message;
    logEl.appendChild(line);
    logEl.scrollTop = logEl.scrollHeight;
  }

  function refreshButtons() {
    const ready = CFG.modelLoaded;
    btn.start.disabled = !ready || running || finished;
    btn.pause.disabled = !running;
    btn.step.disabled = !ready || running || finished || busy;
    btn.reset.disabled = false;
  }

  function finish(text, kind, win) {
    finished = true;
    running = false;
    setStatus(text, kind);
    log(text, kind);
    if (win) robotEl.classList.add('win');
    refreshButtons();
  }

  // ------------------------------------------------------------
  // Satu langkah robot (aksi diambil dari Q-Table oleh backend Flask)
  // ------------------------------------------------------------
  function applyStep(d) {
    steps += 1;
    totalReward += d.reward;
    const r = d.position[0];
    const c = d.position[1];
    const name = ACTION_LABELS[d.action_name] || d.action_name;

    if (d.collision) {
      robotEl.classList.add('bump');
      setTimeout(function () { robotEl.classList.remove('bump'); }, 320);
      log('Langkah ' + steps + ': ' + name + ' -> menabrak (' + d.reward + ')', 'bad');
    } else {
      placeRobot(r, c);
      cells[r][c].classList.add('visited');
      log('Langkah ' + steps + ': ' + name + ' -> (' + r + ',' + c + ') (' + d.reward + ')',
        d.done ? 'ok' : '');
    }

    state = d.new_state;
    updateHUD(r, c, d.action_name);

    if (d.done) {
      finish('Goal tercapai dalam ' + steps + ' langkah', 'ok', true);
      return;
    }
    if (visited.has(state)) {
      finish('Terjebak loop, kebijakan tidak sampai Goal', 'bad', false);
      return;
    }
    visited.add(state);
    if (steps >= CFG.maxSteps) {
      finish('Batas langkah tercapai', 'warn', false);
    }
  }

  async function doStep() {
    if (busy || finished) return;
    const myEpoch = epoch;
    busy = true;
    refreshButtons();
    try {
      const res = await fetch(CFG.stepUrl, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ state: state })
      });
      const data = await res.json();
      if (myEpoch !== epoch) return;
      if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
      applyStep(data);
    } catch (err) {
      if (myEpoch === epoch) {
        running = false;
        setStatus('Error', 'bad');
        log('Error: ' + err.message, 'bad');
      }
    } finally {
      if (myEpoch === epoch) {
        busy = false;
        refreshButtons();
      }
    }
  }

  // ------------------------------------------------------------
  // Kontrol
  // ------------------------------------------------------------
  async function runLoop() {
    const myLoop = ++loopId;
    const myEpoch = epoch;
    while (running && !finished && myLoop === loopId && myEpoch === epoch) {
      await doStep();
      if (!running || finished || myLoop !== loopId || myEpoch !== epoch) break;
      await sleep(delay());
    }
    if (myLoop === loopId && myEpoch === epoch) {
      running = false;
      refreshButtons();
    }
  }

  function start() {
    if (running || finished || !CFG.modelLoaded) return;
    running = true;
    setStatus('Berjalan', 'info');
    refreshButtons();
    runLoop();
  }

  function pause() {
    if (!running) return;
    running = false;
    loopId += 1;
    setStatus('Dijeda', 'warn');
    refreshButtons();
  }

  function stepOnce() {
    if (running || finished || !CFG.modelLoaded) return;
    setStatus('Mode step', 'info');
    doStep();
  }

  function reset() {
    epoch += 1;
    loopId += 1;
    running = false;
    busy = false;
    finished = false;
    state = CFG.start[0] * CFG.cols + CFG.start[1];
    steps = 0;
    totalReward = 0;
    visited = new Set([state]);
    cells.forEach(function (row) {
      row.forEach(function (el) { el.classList.remove('visited'); });
    });
    robotEl.classList.remove('win', 'bump');
    placeRobot(CFG.start[0], CFG.start[1]);
    logEl.innerHTML = '';
    hud.action.textContent = '-';
    updateHUD(CFG.start[0], CFG.start[1], null);
    if (CFG.modelLoaded) {
      setStatus('Siap', 'info');
      log('Robot siap di Start. Tekan START atau STEP.');
    } else {
      setStatus('Model belum dimuat', 'bad');
      log('Q-Table belum ada. Jalankan notebook training terlebih dahulu.', 'bad');
    }
    refreshButtons();
  }

  // ------------------------------------------------------------
  // Inisialisasi
  // ------------------------------------------------------------
  buildGrid();
  hud.min.textContent = CFG.optimalSteps;
  applySpeed();

  btn.start.addEventListener('click', start);
  btn.pause.addEventListener('click', pause);
  btn.step.addEventListener('click', stepOnce);
  btn.reset.addEventListener('click', reset);
  speedEl.addEventListener('input', applySpeed);
  policyEl.addEventListener('change', function () {
    mazeEl.classList.toggle('show-policy', policyEl.checked);
  });

  reset();
})();