// sixnine.js - tells a 6 from a 9 once the model has said "six_nine".
//
// On UNO cards the big number has a short bar under it that shows which way up it is read. Turning the card
// round moves the bar and the number's loop together, so:
//   loop on the same side as the bar      -> 6
//   loop on the opposite side from the bar -> 9
// whichever way up the card is held (cards held upright or upside down; not sideways).
//
// Steps, on the centre of the 240x320 view: mark white pixels (bright, unsaturated); find the number (the white
// blob nearest the centre, taller than wide); find the bar (a wide, flat white blob just above or below it,
// overlapping it sideways); find the loop (the enclosed hole inside the number). If any of them is missing, the
// answer is null and the app keeps "6 or 9".
(function (root) {
  'use strict';

  var CFG = { x0: 0.15, x1: 0.85, y0: 0.1, y1: 0.9, maxSat: 120, minVal: 90, valFrac: 0.6,
              minDigitPct: 1.0, open: 0, minHolePct: 2.5, barMinW: 0.45, barMaxH: 0.45, barMinAspect: 2.2, barMaxGap: 0.7 };

  function sixOrNine(px, w, h, stride, cfg) {
    cfg = cfg || CFG;
    var X0 = Math.round(w * cfg.x0), X1 = Math.round(w * cfg.x1), Y0 = Math.round(h * cfg.y0), Y1 = Math.round(h * cfg.y1);
    var W = X1 - X0, H = Y1 - Y0, N = W * H, i, x, y;
    // brightness and saturation, and a white threshold relative to the brightest part of the region
    var val = new Uint8Array(N), sat = new Uint8Array(N), hist = new Uint32Array(256);
    for (y = 0; y < H; y++) for (x = 0; x < W; x++) {
      var o = ((Y0 + y) * w + (X0 + x)) * stride, r = px[o], g = px[o + 1], b = px[o + 2];
      var mx = Math.max(r, g, b), mn = Math.min(r, g, b);
      val[y * W + x] = mx; sat[y * W + x] = mx === 0 ? 0 : Math.round((mx - mn) * 255 / mx);
      hist[mx]++;
    }
    var acc = 0, p98 = 255;
    for (i = 255; i >= 0; i--) { acc += hist[i]; if (acc >= N * 0.02) { p98 = i; break; } }
    var thr = Math.max(cfg.minVal, Math.round(p98 * cfg.valFrac));
    var white = new Uint8Array(N);
    for (i = 0; i < N; i++) white[i] = val[i] >= thr && sat[i] <= cfg.maxSat ? 1 : 0;
    // opening: shrink the white areas, then grow them back inside the original mask. Thin lines (the oval's
    // outline) disappear and stop joining the number; the number and its bar keep their shape.
    if (cfg.open) {
      var orig = white;
      for (var e = 0; e < cfg.open; e++) {
        var nw = new Uint8Array(N);
        for (y = 1; y < H - 1; y++) for (x = 1; x < W - 1; x++) {
          i = y * W + x;
          nw[i] = white[i] && white[i - 1] && white[i + 1] && white[i - W] && white[i + W] ? 1 : 0;
        }
        white = nw;
      }
      for (e = 0; e < cfg.open; e++) {
        var gw = new Uint8Array(N);
        for (y = 0; y < H; y++) for (x = 0; x < W; x++) {
          i = y * W + x;
          gw[i] = orig[i] && (white[i] || (x > 0 && white[i - 1]) || (x < W - 1 && white[i + 1]) ||
                              (y > 0 && white[i - W]) || (y < H - 1 && white[i + W])) ? 1 : 0;
        }
        white = gw;
      }
    }
    // connected white blobs (4-neighbour)
    var lab = new Int32Array(N), blobs = [], stack = new Int32Array(N);
    for (i = 0; i < N; i++) {
      if (!white[i] || lab[i]) continue;
      var id = blobs.length + 1, sp = 0, b0 = { id: id, n: 0, sx: 0, sy: 0, x0: W, x1: 0, y0: H, y1: 0 };
      stack[sp++] = i; lab[i] = id;
      while (sp) {
        var k = stack[--sp], kx = k % W, ky = (k / W) | 0;
        b0.n++; b0.sx += kx; b0.sy += ky;
        if (kx < b0.x0) b0.x0 = kx; if (kx > b0.x1) b0.x1 = kx; if (ky < b0.y0) b0.y0 = ky; if (ky > b0.y1) b0.y1 = ky;
        if (kx > 0 && white[k - 1] && !lab[k - 1]) { lab[k - 1] = id; stack[sp++] = k - 1; }
        if (kx < W - 1 && white[k + 1] && !lab[k + 1]) { lab[k + 1] = id; stack[sp++] = k + 1; }
        if (ky > 0 && white[k - W] && !lab[k - W]) { lab[k - W] = id; stack[sp++] = k - W; }
        if (ky < H - 1 && white[k + W] && !lab[k + W]) { lab[k + W] = id; stack[sp++] = k + W; }
      }
      b0.cx = b0.sx / b0.n; b0.cy = b0.sy / b0.n; b0.bw = b0.x1 - b0.x0 + 1; b0.bh = b0.y1 - b0.y0 + 1;
      blobs.push(b0);
    }

    // the number: tall blob, not touching the region's edge, nearest the centre
    var digit = null, best = 1e9;
    blobs.forEach(function (b) {
      if (b.n < N * cfg.minDigitPct / 100 || b.bh < b.bw * 1.05) return;
      if (b.x0 === 0 || b.y0 === 0 || b.x1 === W - 1 || b.y1 === H - 1) return;
      var d = Math.pow(b.cx - W / 2, 2) + Math.pow(b.cy - H / 2, 2);
      if (d < best) { best = d; digit = b; }
    });
    if (!digit) return { result: null, why: 'number not found' };

    // the bar: wide and flat, overlapping the number sideways, close above or below it
    var bar = null; best = 1e9;
    blobs.forEach(function (b) {
      if (b === digit || b.bw < digit.bw * cfg.barMinW || b.bh > digit.bh * cfg.barMaxH || b.bw < b.bh * cfg.barMinAspect) return;
      var ov = Math.min(b.x1, digit.x1) - Math.max(b.x0, digit.x0);
      if (ov < Math.min(b.bw, digit.bw) * 0.5) return;
      var gap = b.cy > digit.cy ? b.y0 - digit.y1 : digit.y0 - b.y1;
      if (gap < -2 || gap > digit.bh * cfg.barMaxGap) return;
      if (gap < best) { best = gap; bar = b; }
    });
    if (!bar) return { result: null, why: 'bar not found', digit: digit };

    // the loop: pixels inside the number's box that are not the number and cannot reach the box edge
    var bx0 = digit.x0, by0 = digit.y0, BW = digit.bw, BH = digit.bh, seen = new Uint8Array(BW * BH), sp2 = 0;
    var inDigit = function (xx, yy) { return lab[(by0 + yy) * W + bx0 + xx] === digit.id; };
    for (x = 0; x < BW; x++) for (y = 0; y < BH; y += (x === 0 || x === BW - 1) ? 1 : BH - 1) {
      if (!inDigit(x, y) && !seen[y * BW + x]) { seen[y * BW + x] = 1; stack[sp2++] = y * BW + x; }
      if (BH === 1) break;
    }
    while (sp2) {
      var q = stack[--sp2], qx = q % BW, qy = (q / BW) | 0;
      [[qx - 1, qy], [qx + 1, qy], [qx, qy - 1], [qx, qy + 1]].forEach(function (c) {
        if (c[0] < 0 || c[1] < 0 || c[0] >= BW || c[1] >= BH) return;
        var j = c[1] * BW + c[0];
        if (!seen[j] && !inDigit(c[0], c[1])) { seen[j] = 1; stack[sp2++] = j; }
      });
    }
    var hn = 0, hy = 0;
    for (y = 0; y < BH; y++) for (x = 0; x < BW; x++) if (!seen[y * BW + x] && !inDigit(x, y)) { hn++; hy += y; }
    if (hn < BW * BH * cfg.minHolePct / 100) return { result: null, why: 'loop not found', digit: digit, bar: bar };

    var loopBelow = by0 + hy / hn > digit.cy, barBelow = bar.cy > digit.cy;
    return { result: loopBelow === barBelow ? 'six' : 'nine',
             why: 'loop ' + (loopBelow ? 'low' : 'high') + ', bar ' + (barBelow ? 'below' : 'above'),
             digit: digit, bar: bar };
  }

  var SixNine = { sixOrNine: sixOrNine, CFG: CFG };
  root.SixNine = SixNine;
  if (typeof module !== 'undefined') module.exports = SixNine;
})(typeof window !== 'undefined' ? window : globalThis);
