/* Copyright 2026 PixelBreath contributors. Licensed under the Apache License, Version 2.0.
   PixelPad: one pixel drawing surface, shared by the draw page and the frame timeline.

     const pad = new PixelPad({wrap, canvas, w, h, onChange, onHover, onPick, onTool})
     pad.tool = 'pencil' | 'eraser' | 'fill' | 'line' | 'rect' | 'pick' | 'select' | 'move'
     pad.color = [r, g, b, 255]; pad.brush = 1..33; pad.mirror = bool; pad.perfect = bool; pad.grid = bool
     pad.setImage(rgba Uint8ClampedArray, w, h)   pad.data (RGBA, w*h*4)   pad.undo() / pad.redo()
     pad.ref = an image drawn under the picture (tracing; never part of it), pad.refAlpha, pad.refOn
     pad.under = [{data, alpha, tint: [r, g, b]}]   pictures drawn faintly underneath (onion skin)
     pad.setZoom(z, clientX, clientY)  pad.fit()  pad.resize(w, h, anchor)  pad.clearSelection()

   The page keeps the keys, the palette and the files; the pad only draws, keeps its undo history and reports.
   Strokes are joined with Bresenham lines, so a fast drag leaves no gaps; with `perfect` the corner pixel of every
   L-shaped step in a 1-pixel stroke is taken out again ("pixel perfect" lines). Right button / Alt = eyedropper.
   Space + drag or the middle button pans the scroll box (wrap). */
(function(){
'use strict';

const same = (d, i, c)=>d[i] === c[0] && d[i + 1] === c[1] && d[i + 2] === c[2] && d[i + 3] === c[3];

function bresenham(x0, y0, x1, y1, fn){
  const dx = Math.abs(x1 - x0), dy = -Math.abs(y1 - y0), sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
  let err = dx + dy;
  for(;;){
    fn(x0, y0);
    if(x0 === x1 && y0 === y1) break;
    const e2 = 2 * err;
    if(e2 >= dy){ err += dy; x0 += sx; }
    if(e2 <= dx){ err += dx; y0 += sy; }
  }
}

class PixelPad {
  constructor(o){
    this.wrap = o.wrap; this.cv = o.canvas; this.ctx = this.cv.getContext('2d');
    this.onChange = o.onChange || (()=>{}); this.onHover = o.onHover || (()=>{});
    this.onPick = o.onPick || (()=>{}); this.onTool = o.onTool || (()=>{});
    this.tool = 'pencil'; this.color = [0, 0, 0, 255]; this.brush = 1; this.mirror = false; this.perfect = true; this.grid = true;
    this.zoom = o.zoom || 8; this.ref = null; this.refAlpha = 0.35; this.refOn = true; this.under = [];
    this.sel = null; this.float = null; this.hover = null; this.preview = null;
    this.custom = o.custom || null; this.overlay = o.overlay || null;      // tool 'custom': the page handles the pointer and draws on top
    this.undoStack = []; this.redoStack = []; this.drag = null; this.pan = null; this.space = false;
    this.off = document.createElement('canvas'); this.offCtx = this.off.getContext('2d');
    this.setImage(o.data || new Uint8ClampedArray(o.w * o.h * 4), o.w, o.h, true);
    this.bind();
  }

  /* ---- picture ---- */
  setImage(data, w, h, keepHistory){
    const same = this.w === w && this.h === h && this.off.width === w && this.off.height === h;
    this.w = w; this.h = h; this.data = new Uint8ClampedArray(data);
    this.sel = null; this.float = null;
    if(!keepHistory){ this.undoStack = []; this.redoStack = []; }
    if(!same){ this.off.width = w; this.off.height = h; }
    this.layout(); this.draw();
  }
  snapshot(){ return {data: this.data.slice(), w: this.w, h: this.h, sel: this.sel && {...this.sel}}; }
  push(){ this.undoStack.push(this.snapshot()); if(this.undoStack.length > 120) this.undoStack.shift(); this.redoStack = []; }
  restore(s){ this.w = s.w; this.h = s.h; this.data = s.data; this.off.width = s.w; this.off.height = s.h; this.sel = s.sel; this.float = null; this.layout(); this.draw(); this.onChange('history'); }
  undo(){ if(!this.undoStack.length) return false; this.redoStack.push(this.snapshot()); this.restore(this.undoStack.pop()); return true; }
  redo(){ if(!this.redoStack.length) return false; this.undoStack.push(this.snapshot()); this.restore(this.redoStack.pop()); return true; }
  get(x, y){ const i = (y * this.w + x) * 4, d = this.data; return [d[i], d[i + 1], d[i + 2], d[i + 3]]; }
  inside(x, y){ return x >= 0 && y >= 0 && x < this.w && y < this.h && (!this.sel || (x >= this.sel.x && y >= this.sel.y && x < this.sel.x + this.sel.w && y < this.sel.y + this.sel.h)); }
  set(x, y, c){
    if(!this.inside(x, y)) return false;
    const i = (y * this.w + x) * 4, d = this.data;
    if(same(d, i, c)) return false;
    d[i] = c[0]; d[i + 1] = c[1]; d[i + 2] = c[2]; d[i + 3] = c[3]; return true;
  }
  dab(x, y, c, rec){                                   // one brush stamp (and its mirror image)
    const b = Math.max(1, this.brush | 0), o = (b - 1) >> 1;
    const put = (px, py)=>{
      if(rec && this.inside(px, py)){ const k = py * this.w + px; if(!rec.has(k)) rec.set(k, this.get(px, py)); }
      this.set(px, py, c);
    };
    for(let dy = 0; dy < b; dy++) for(let dx = 0; dx < b; dx++){
      put(x - o + dx, y - o + dy);
      if(this.mirror) put(this.w - 1 - (x - o + dx), y - o + dy);
    }
  }
  fillAt(x, y, c){
    if(!this.inside(x, y)) return;
    const w = this.w, d = this.data, i0 = (y * w + x) * 4, t = [d[i0], d[i0 + 1], d[i0 + 2], d[i0 + 3]];
    if(same(d, i0, c)) return;
    const st = [[x, y]], seen = new Uint8Array(w * this.h);
    while(st.length){
      const [px, py] = st.pop(), k = py * w + px;
      if(seen[k] || !this.inside(px, py) || !same(d, k * 4, t)) continue;
      seen[k] = 1; this.set(px, py, c);
      if(this.mirror) this.set(w - 1 - px, py, c);
      st.push([px + 1, py], [px - 1, py], [px, py + 1], [px, py - 1]);
    }
  }
  shape(kind, a, b, c){
    const pts = [];
    if(kind === 'line') bresenham(a[0], a[1], b[0], b[1], (x, y)=>pts.push([x, y]));
    else {
      const x0 = Math.min(a[0], b[0]), x1 = Math.max(a[0], b[0]), y0 = Math.min(a[1], b[1]), y1 = Math.max(a[1], b[1]);
      for(let x = x0; x <= x1; x++){ pts.push([x, y0], [x, y1]); }
      for(let y = y0 + 1; y < y1; y++){ pts.push([x0, y], [x1, y]); }
    }
    if(c) pts.forEach(([x, y])=>this.dab(x, y, c));
    return pts;
  }
  resize(w, h, anchor){                                // anchor: 'bottom' (feet stay put), 'center', 'topleft'
    if(w === this.w && h === this.h) return;
    this.push();
    const ox = anchor === 'topleft' ? 0 : Math.round((w - this.w) / 2), oy = anchor === 'topleft' ? 0 : anchor === 'center' ? Math.round((h - this.h) / 2) : h - this.h;
    const nd = new Uint8ClampedArray(w * h * 4);
    for(let y = 0; y < this.h; y++) for(let x = 0; x < this.w; x++){
      const nx = x + ox, ny = y + oy; if(nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
      const i = (y * this.w + x) * 4, j = (ny * w + nx) * 4;
      nd[j] = this.data[i]; nd[j + 1] = this.data[i + 1]; nd[j + 2] = this.data[i + 2]; nd[j + 3] = this.data[i + 3];
    }
    this.w = w; this.h = h; this.data = nd; this.off.width = w; this.off.height = h; this.sel = null;
    this.layout(); this.draw(); this.onChange('resize');
  }
  clearSelection(){ if(this.float) this.drop(); this.sel = null; this.draw(); }
  deleteSelection(){ if(!this.sel) return; this.push(); for(let y = this.sel.y; y < this.sel.y + this.sel.h; y++) for(let x = this.sel.x; x < this.sel.x + this.sel.w; x++) this.set(x, y, [0, 0, 0, 0]); this.draw(); this.onChange('edit'); }
  lift(){                                              // the selected pixels become a floating piece that can be dragged
    const s = this.sel, f = new Uint8ClampedArray(s.w * s.h * 4);
    for(let y = 0; y < s.h; y++) for(let x = 0; x < s.w; x++){
      const i = ((s.y + y) * this.w + s.x + x) * 4, j = (y * s.w + x) * 4;
      f[j] = this.data[i]; f[j + 1] = this.data[i + 1]; f[j + 2] = this.data[i + 2]; f[j + 3] = this.data[i + 3];
      this.data[i] = this.data[i + 1] = this.data[i + 2] = this.data[i + 3] = 0;
    }
    this.float = {data: f, x: s.x, y: s.y, w: s.w, h: s.h};
  }
  drop(){
    const f = this.float; if(!f) return; this.float = null;
    for(let y = 0; y < f.h; y++) for(let x = 0; x < f.w; x++){
      const j = (y * f.w + x) * 4, X = f.x + x, Y = f.y + y;
      if(f.data[j + 3] && X >= 0 && Y >= 0 && X < this.w && Y < this.h){ const i = (Y * this.w + X) * 4; this.data.set(f.data.subarray(j, j + 4), i); }
    }
    this.sel = {x: Math.max(0, f.x), y: Math.max(0, f.y), w: Math.min(this.w, f.x + f.w) - Math.max(0, f.x), h: Math.min(this.h, f.y + f.h) - Math.max(0, f.y)};
    if(this.sel.w <= 0 || this.sel.h <= 0) this.sel = null;
  }
  colors(){                                            // the colours in use, '#rrggbb' -> count
    const m = new Map(), d = this.data;
    for(let i = 0; i < d.length; i += 4) if(d[i + 3]){ const k = '#' + ((1 << 24) | (d[i] << 16) | (d[i + 1] << 8) | d[i + 2]).toString(16).slice(1); m.set(k, (m.get(k) || 0) + 1); }
    return m;
  }
  png(){ this.offCtx.putImageData(new ImageData(this.data.slice(), this.w, this.h), 0, 0); return this.off.toDataURL('image/png'); }

  /* ---- view ---- */
  layout(){                                            // resizing a canvas reallocates it: only when the size really changes (playback swaps frames 15 times a second)
    const z = this.zoom, W = this.w * z, H = this.h * z;
    if(this.cv.width !== W || this.cv.height !== H){ this.cv.width = W; this.cv.height = H; }
    if(this.cv.style.width !== W + 'px' || this.cv.style.height !== H + 'px'){ this.cv.style.width = W + 'px'; this.cv.style.height = H + 'px'; }
  }
  setZoom(z, cx, cy){
    z = Math.max(1, Math.min(40, Math.round(z))); if(z === this.zoom) return;
    const r = this.cv.getBoundingClientRect();
    if(cx == null){ const wr = this.wrap.getBoundingClientRect(); cx = wr.left + this.wrap.clientWidth / 2; cy = wr.top + this.wrap.clientHeight / 2; }
    const fx = (cx - r.left) / this.zoom, fy = (cy - r.top) / this.zoom;
    this.zoom = z; this.layout(); this.draw();
    const r2 = this.cv.getBoundingClientRect(); this.wrap.scrollLeft += r2.left + fx * z - cx; this.wrap.scrollTop += r2.top + fy * z - cy;
    this.onChange('zoom');
  }
  fit(){
    const cs = getComputedStyle(this.wrap);
    const aw = this.wrap.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight), ah = this.wrap.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom);
    this.zoom = Math.max(1, Math.min(40, Math.floor(Math.min(aw / this.w, ah / this.h)))); this.layout(); this.draw();
    this.wrap.scrollLeft = (this.wrap.scrollWidth - this.wrap.clientWidth) / 2; this.wrap.scrollTop = (this.wrap.scrollHeight - this.wrap.clientHeight) / 2;
    this.onChange('zoom');
  }
  tinted(u, slot){                                     // an onion-skin picture, coloured, as a canvas (one canvas per slot, reused)
    if(u._cv && u._cv.width === this.w && u._cv.height === this.h && u._data === u.data) return u._cv;
    const pool = this._tint || (this._tint = []);
    const c = pool[slot] || (pool[slot] = document.createElement('canvas'));
    if(c.width !== this.w || c.height !== this.h){ c.width = this.w; c.height = this.h; }
    const d = new Uint8ClampedArray(u.data);
    if(u.tint) for(let i = 0; i < d.length; i += 4) if(d[i + 3]){ const l = (d[i] * 0.3 + d[i + 1] * 0.59 + d[i + 2] * 0.11) / 255; d[i] = u.tint[0] * (0.35 + 0.65 * l); d[i + 1] = u.tint[1] * (0.35 + 0.65 * l); d[i + 2] = u.tint[2] * (0.35 + 0.65 * l); }
    c.getContext('2d').putImageData(new ImageData(d, this.w, this.h), 0, 0);
    u._cv = c; u._data = u.data; return c;
  }
  draw(){
    const z = this.zoom, ctx = this.ctx, W = this.w * z, H = this.h * z;
    ctx.clearRect(0, 0, W, H); ctx.imageSmoothingEnabled = false;
    if(this.ref && this.refOn){ ctx.save(); ctx.globalAlpha = this.refAlpha; ctx.imageSmoothingEnabled = true; ctx.drawImage(this.ref, 0, 0, W, H); ctx.restore(); }
    this.under.forEach((u, k)=>{ if(!u || !u.data || u.data.length !== this.w * this.h * 4) return; ctx.save(); ctx.globalAlpha = u.alpha ?? 0.3; ctx.drawImage(this.tinted(u, k), 0, 0, W, H); ctx.restore(); });
    this.offCtx.putImageData(new ImageData(this.data, this.w, this.h), 0, 0);
    ctx.drawImage(this.off, 0, 0, W, H);
    if(this.float){
      const f = this.float, c = document.createElement('canvas'); c.width = f.w; c.height = f.h;
      c.getContext('2d').putImageData(new ImageData(f.data, f.w, f.h), 0, 0); ctx.drawImage(c, f.x * z, f.y * z, f.w * z, f.h * z);
    }
    if(this.preview){ ctx.fillStyle = this.preview.erase ? 'rgba(255,255,255,.5)' : `rgba(${this.color[0]},${this.color[1]},${this.color[2]},.85)`;
      this.shape(this.preview.kind, this.preview.a, this.preview.b).forEach(([x, y])=>{ ctx.fillRect(x * z, y * z, z, z); if(this.mirror) ctx.fillRect((this.w - 1 - x) * z, y * z, z, z); }); }
    if(this.grid && z >= 6){
      ctx.fillStyle = 'rgba(255,255,255,.07)';
      for(let x = 1; x < this.w; x++) ctx.fillRect(x * z, 0, 1, H);
      for(let y = 1; y < this.h; y++) ctx.fillRect(0, y * z, W, 1);
      ctx.fillStyle = 'rgba(255,255,255,.13)';
      for(let x = 8; x < this.w; x += 8) ctx.fillRect(x * z, 0, 1, H);
      for(let y = 8; y < this.h; y += 8) ctx.fillRect(0, y * z, W, 1);
    }
    if(this.mirror){ ctx.fillStyle = 'rgba(94,224,181,.7)'; ctx.fillRect(Math.round(this.w * z / 2) - 1, 0, 2, H); }
    const s = this.float ? {x: this.float.x, y: this.float.y, w: this.float.w, h: this.float.h} : this.sel;
    if(s){ ctx.save(); ctx.strokeStyle = '#000'; ctx.lineWidth = 1; ctx.strokeRect(s.x * z + .5, s.y * z + .5, s.w * z - 1, s.h * z - 1);
      ctx.setLineDash([4, 4]); ctx.strokeStyle = '#fff'; ctx.strokeRect(s.x * z + .5, s.y * z + .5, s.w * z - 1, s.h * z - 1); ctx.restore(); }
    if(this.hover && !this.pan && ['pencil', 'eraser'].includes(this.tool)){
      const b = Math.max(1, this.brush | 0), o = (b - 1) >> 1, [hx, hy] = this.hover;
      ctx.strokeStyle = 'rgba(0,0,0,.85)'; ctx.lineWidth = 3; ctx.strokeRect((hx - o) * z, (hy - o) * z, b * z, b * z);
      ctx.strokeStyle = this.tool === 'eraser' ? '#ff8a8a' : '#fff'; ctx.lineWidth = 1; ctx.strokeRect((hx - o) * z + .5, (hy - o) * z + .5, b * z - 1, b * z - 1);
    }
    if(this.overlay) this.overlay(ctx, z);
  }

  /* ---- input ---- */
  at(e){ const r = this.cv.getBoundingClientRect(); return [Math.floor((e.clientX - r.left) / this.zoom), Math.floor((e.clientY - r.top) / this.zoom)]; }
  atf(e){ const r = this.cv.getBoundingClientRect(); return [(e.clientX - r.left) / this.zoom, (e.clientY - r.top) / this.zoom]; }
  bind(){
    const cv = this.cv, wrap = this.wrap;
    cv.addEventListener('contextmenu', e=>e.preventDefault());
    wrap.addEventListener('mousedown', e=>{ if(e.button === 1) e.preventDefault(); });
    wrap.addEventListener('pointerdown', e=>{
      if(!(e.button === 1 || (e.button === 0 && this.space))) return;
      e.preventDefault(); e.stopPropagation();
      this.pan = {x: e.clientX, y: e.clientY, sl: wrap.scrollLeft, st: wrap.scrollTop}; wrap.style.cursor = 'grabbing';
      try{ wrap.setPointerCapture(e.pointerId); }catch(_){}
    }, true);
    wrap.addEventListener('pointermove', e=>{ if(!this.pan) return; wrap.scrollLeft = this.pan.sl - (e.clientX - this.pan.x); wrap.scrollTop = this.pan.st - (e.clientY - this.pan.y); });
    const endPan = ()=>{ if(this.pan){ this.pan = null; wrap.style.cursor = this.space ? 'grab' : ''; } };
    wrap.addEventListener('pointerup', endPan); wrap.addEventListener('pointercancel', endPan);
    wrap.addEventListener('wheel', e=>{
      if(!(e.ctrlKey || e.metaKey)) return;
      e.preventDefault(); this._wheel = (this._wheel || 0) + e.deltaY;
      if(Math.abs(this._wheel) >= 40){ this.setZoom(this.zoom + (this._wheel < 0 ? 1 : -1), e.clientX, e.clientY); this._wheel = 0; }
    }, {passive: false});
    cv.addEventListener('pointerdown', e=>this.down(e));
    cv.addEventListener('pointermove', e=>this.move(e));
    cv.addEventListener('pointerup', e=>this.up(e));
    cv.addEventListener('pointercancel', e=>this.up(e));
    cv.addEventListener('pointerleave', ()=>{ this.hover = null; this.draw(); this.onHover(null); });
  }
  setSpace(on){ this.space = on; this.wrap.style.cursor = on ? 'grab' : ''; }
  down(e){
    if(this.pan || this.space || e.button === 1) return;
    const p = this.at(e);
    if(this.tool === 'custom'){
      if(e.button !== 0 || !this.custom) return;
      try{ this.cv.setPointerCapture(e.pointerId); }catch(_){}
      if(this.custom.down(this.atf(e), e) !== false) this.drag = {t: 'custom'};
      this.draw(); return;
    }
    if(e.button === 2 || e.altKey || this.tool === 'pick'){                 // eyedropper
      if(p[0] >= 0 && p[1] >= 0 && p[0] < this.w && p[1] < this.h){ const c = this.get(p[0], p[1]); this.onPick(c[3] ? c : null); }
      return;
    }
    try{ this.cv.setPointerCapture(e.pointerId); }catch(_){}
    const t = this.tool;
    if(t === 'pencil' || t === 'eraser'){
      this.push();
      const c = t === 'eraser' ? [0, 0, 0, 0] : this.color, rec = new Map();
      this.drag = {t, c, last: p, rec, pts: [p]};
      this.dab(p[0], p[1], c, rec);
    } else if(t === 'fill'){ this.push(); this.fillAt(p[0], p[1], this.color); this.onChange('edit'); }
    else if(t === 'line' || t === 'rect'){ this.drag = {t, a: p}; this.preview = {kind: t, a: p, b: p}; }
    else if(t === 'select'){ if(this.float) this.drop(); this.drag = {t, a: p}; this.sel = null; }
    else if(t === 'move'){
      if(!this.sel) return;
      if(!this.float){ this.push(); this.lift(); }
      this.drag = {t, a: p, fx: this.float.x, fy: this.float.y};
    }
    this.draw();
  }
  move(e){
    const p = this.at(e);
    if(!this.hover || this.hover[0] !== p[0] || this.hover[1] !== p[1]){ this.hover = p; this.onHover(p); }
    const d = this.drag;
    if(this.tool === 'custom' && this.custom && this.custom.hover && !d) this.custom.hover(this.atf(e), e);
    if(!d){ this.draw(); return; }
    if(d.t === 'custom'){ this.custom.move(this.atf(e), e); this.draw(); return; }
    if(d.t === 'pencil' || d.t === 'eraser'){
      bresenham(d.last[0], d.last[1], p[0], p[1], (x, y)=>{
        if(x === d.last[0] && y === d.last[1]) return;
        this.dab(x, y, d.c, d.rec); d.pts.push([x, y]); d.last = [x, y];
        const n = d.pts.length;
        if(this.perfect && d.t === 'pencil' && this.brush === 1 && n >= 3){   // take out the corner of an L-shaped step
          const a = d.pts[n - 3], b = d.pts[n - 2], c = d.pts[n - 1];
          if(Math.abs(a[0] - c[0]) === 1 && Math.abs(a[1] - c[1]) === 1 && (b[0] === a[0] || b[1] === a[1]) && (b[0] === c[0] || b[1] === c[1])){
            const k = b[1] * this.w + b[0], old = d.rec.get(k);
            if(old){ this.set(b[0], b[1], old); if(this.mirror) this.set(this.w - 1 - b[0], b[1], d.rec.get(b[1] * this.w + this.w - 1 - b[0]) || old); }
            d.pts.splice(n - 2, 1);
          }
        }
      });
    } else if(d.t === 'line' || d.t === 'rect'){
      let b = p;
      if(e.shiftKey && d.t === 'line'){                              // Shift: straight or 45 degrees
        const dx = p[0] - d.a[0], dy = p[1] - d.a[1];
        b = Math.abs(dx) > 2 * Math.abs(dy) ? [p[0], d.a[1]] : Math.abs(dy) > 2 * Math.abs(dx) ? [d.a[0], p[1]] : [d.a[0] + Math.sign(dx) * Math.max(Math.abs(dx), Math.abs(dy)), d.a[1] + Math.sign(dy) * Math.max(Math.abs(dx), Math.abs(dy))];
      }
      this.preview = {kind: d.t, a: d.a, b};
    } else if(d.t === 'select'){
      const x0 = Math.max(0, Math.min(d.a[0], p[0])), y0 = Math.max(0, Math.min(d.a[1], p[1]));
      const x1 = Math.min(this.w - 1, Math.max(d.a[0], p[0])), y1 = Math.min(this.h - 1, Math.max(d.a[1], p[1]));
      this.sel = x1 >= x0 && y1 >= y0 ? {x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1} : null;
    } else if(d.t === 'move' && this.float){ this.float.x = d.fx + p[0] - d.a[0]; this.float.y = d.fy + p[1] - d.a[1]; }
    this.draw();
  }
  up(){
    const d = this.drag; this.drag = null;
    if(!d) return;
    if(d.t === 'custom'){ this.custom.up(); this.draw(); return; }
    if(d.t === 'line' || d.t === 'rect'){
      const pv = this.preview; this.preview = null;
      if(pv){ this.push(); this.shape(pv.kind, pv.a, pv.b, this.color); this.onChange('edit'); }
    } else if(d.t === 'move'){ this.drop(); this.onChange('edit'); }
    else if(d.t === 'select'){ if(this.sel && this.sel.w * this.sel.h <= 1) this.sel = null; this.onChange('select'); }
    else this.onChange('edit');
    this.draw();
  }
}
window.PixelPad = PixelPad;
})();
