// Draws FLOW_VIEWS (flow-data.js) as an SVG and runs the controls. Text goes in through textContent.
(() => {
  const byId = id => document.getElementById(id);
  const canvas = byId('flow-canvas'), root = byId('flow');
  const W = 1000, H = 600, BW = 170, BH = 66;
  let view = FLOW_VIEWS[0], step = -1, picked = null, timer = null;
  let box = {x: 0, y: 0, w: W, h: H};

  const svg = (tag, attrs = {}, text) => {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const html = (tag, text) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    return node;
  };

  // where the line from a box's centre towards a point leaves the box
  function border(from, to) {
    const dx = to[0] - from[0], dy = to[1] - from[1];
    const k = Math.min((BW / 2 + 5) / Math.abs(dx || 1e-9), (BH / 2 + 5) / Math.abs(dy || 1e-9));
    return [from[0] + dx * k, from[1] + dy * k];
  }

  function clickable(group, label, action) {
    group.setAttribute('tabindex', '0');
    group.setAttribute('role', 'button');
    group.setAttribute('aria-label', label);
    group.onclick = action;
    group.onkeydown = e => { if (e.key === 'Enter') action(); };
  }

  function draw() {
    const defs = svg('defs');
    const marker = svg('marker', {id: 'flow-head', viewBox: '0 0 10 10', refX: 9, refY: 5,
      markerWidth: 9, markerHeight: 9, markerUnits: 'userSpaceOnUse', orient: 'auto-start-reverse'});
    marker.append(svg('path', {d: 'M0 0L10 5L0 10z', fill: 'var(--ink)'}));
    defs.append(marker);
    canvas.replaceChildren(defs);
    const tags = [];
    view.edges.forEach((edge, i) => {
      const a = view.nodes[edge.from].at, b = view.nodes[edge.to].at;
      const p = border(a, b), q = border(b, a), d = `M${p[0]} ${p[1]}L${q[0]} ${q[1]}`;
      const group = svg('g', {class: 'edge', 'data-key': i});
      group.append(svg('path', {class: 'hit', d}), svg('path', {class: 'line', d, 'marker-end': 'url(#flow-head)'}));
      const mx = (p[0] + q[0]) / 2, my = (p[1] + q[1]) / 2, width = edge.label.length * 6.8 + 14;
      const tag = svg('g', {class: 'tag'});
      tag.append(svg('rect', {x: mx - width / 2, y: my - 11, width, height: 21}),
                 svg('text', {x: mx, y: my + 3}, edge.label));
      group.append(tag);
      clickable(group, `Data flow: ${edge.label}`, () => choose(i));
      tags.push(group);
    });
    canvas.append(...tags);
    Object.entries(view.nodes).forEach(([key, node]) => {
      const [x, y] = node.at, group = svg('g', {class: 'node ' + node.type, 'data-key': key});
      const shape = {x: x - BW / 2, y: y - BH / 2, width: BW, height: BH};
      group.append(svg('rect', {...shape, class: 'shadow', x: shape.x + 5, y: shape.y + 5}),
                   svg('rect', {...shape, class: 'shape'}),
                   svg('text', {class: 'name', x, y: y - 4}, node.name),
                   svg('text', {class: 'sub', x, y: y + 17}, node.sub));
      clickable(group, node.name, () => choose(key));
      canvas.append(group);
    });
  }

  function panel(title, text, sample) {
    const parts = [html('h3', title), html('p', text)];
    if (sample) parts.push(html('pre', sample));
    byId('flow-panel').replaceChildren(...parts);
  }

  // light up the given boxes (names) and arrows (numbers); null shows everything
  function focusOn(keys) {
    canvas.querySelectorAll('.node,.edge').forEach(item => {
      const on = !!keys && keys.map(String).includes(item.dataset.key);
      item.classList.toggle('on', on);
      item.classList.toggle('dim', !!keys && !on);
    });
  }

  function dots() {
    [...byId('flow-dots').children].forEach((li, i) => li.firstChild.classList.toggle('on', i === step));
  }

  function choose(key) {
    stop();
    step = -1;
    dots();
    picked = key;
    if (typeof key === 'number') {
      const edge = view.edges[key];
      focusOn([edge.from, edge.to, key]);
      panel(`${view.nodes[edge.from].name} → ${view.nodes[edge.to].name}`, edge.text, 'Example: ' + edge.sample);
    } else {
      focusOn([key, ...view.edges.flatMap((e, i) => e.from === key || e.to === key ? [i] : [])]);
      panel(view.nodes[key].name, view.nodes[key].text);
    }
  }

  function showStep(n) {
    step = (n + view.story.length) % view.story.length;
    picked = null;
    const s = view.story[step];
    focusOn(s.show);
    panel(s.title, s.text);
    dots();
  }

  function showAll() {
    stop();
    step = -1;
    picked = null;
    focusOn(null);
    dots();
    panel(view.name, view.intro, 'Click a box or an arrow, or press Play story.');
  }

  function stop() {
    clearInterval(timer);
    timer = null;
    byId('flow-play').textContent = '▶ Play story';
  }
  function play() {
    if (timer) return stop();
    showStep(step >= view.story.length - 1 ? 0 : step + 1);
    byId('flow-play').textContent = '❚❚ Pause';
    timer = setInterval(() => {
      if (step >= view.story.length - 1 || root.hidden) return stop();
      showStep(step + 1);
    }, 3500);
  }
  const move = by => { stop(); showStep(step < 0 ? (by > 0 ? 0 : -1) : step + by); };

  function setBox(next) {
    box = next;
    canvas.setAttribute('viewBox', `${box.x} ${box.y} ${box.w} ${box.h}`);
  }
  const fit = () => setBox({x: 0, y: 0, w: W, h: H});
  function zoom(factor, cx = box.x + box.w / 2, cy = box.y + box.h / 2) {
    const w = Math.min(Math.max(box.w * factor, W / 4), W * 1.5), k = w / box.w;
    setBox({x: cx - (cx - box.x) * k, y: cy - (cy - box.y) * k, w, h: box.h * k});
  }

  function open(index) {
    view = FLOW_VIEWS[index];
    [...byId('flow-views').children].forEach((b, i) => b.classList.toggle('on', i === index));
    byId('flow-title').textContent = view.name;
    byId('flow-intro').textContent = view.intro;
    byId('flow-dots').replaceChildren(...view.story.map((s, i) => {
      const li = html('li'), dot = html('button');
      dot.type = 'button';
      dot.setAttribute('aria-label', s.title);
      dot.onclick = () => { stop(); showStep(i); };
      li.append(dot);
      return li;
    }));
    draw();
    fit();
    showAll();
  }

  byId('flow-views').replaceChildren(...FLOW_VIEWS.map((v, i) => {
    const button = html('button', v.name);
    button.type = 'button';
    button.onclick = () => open(i);
    return button;
  }));
  byId('flow-prev').onclick = () => move(-1);
  byId('flow-next').onclick = () => move(1);
  byId('flow-play').onclick = play;
  byId('flow-reset').onclick = showAll;
  byId('flow-in').onclick = () => zoom(0.8);
  byId('flow-out').onclick = () => zoom(1.25);
  byId('flow-fit').onclick = fit;
  byId('flow-labels').onclick = e => e.currentTarget.setAttribute('aria-pressed', canvas.classList.toggle('labels'));
  byId('flow-full').onclick = () => document.fullscreenElement ? document.exitFullscreen() : root.requestFullscreen();

  // drag to move; a small movement still counts as a click on a box or arrow
  let drag = null;
  canvas.onpointerdown = e => { drag = {x: e.clientX, y: e.clientY, box: {...box}, moved: false}; };
  window.addEventListener('pointermove', e => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) < 5) return;
    drag.moved = true;
    canvas.classList.add('dragging');
    const scale = drag.box.w / canvas.clientWidth;
    setBox({...drag.box, x: drag.box.x - dx * scale, y: drag.box.y - dy * scale});
  });
  window.addEventListener('pointerup', () => { drag = null; canvas.classList.remove('dragging'); });
  // plain scrolling must keep scrolling the page, so zooming needs Ctrl unless full screen
  canvas.addEventListener('wheel', e => {
    if (!e.ctrlKey && !document.fullscreenElement) return;
    e.preventDefault();
    const point = new DOMPoint(e.clientX, e.clientY).matrixTransform(canvas.getScreenCTM().inverse());
    zoom(e.deltaY < 0 ? 0.88 : 1.14, point.x, point.y);
  }, {passive: false});

  // keys work while the diagram has the focus, so typing elsewhere is never taken over
  root.addEventListener('keydown', e => {
    if (e.key === 'ArrowRight') move(1);
    else if (e.key === 'ArrowLeft') move(-1);
    else if (e.key === 'Escape') showAll();
    else if (e.key === ' ' && e.target.tagName !== 'BUTTON') play();
    else return;
    e.preventDefault();
  });

  open(0);
})();
