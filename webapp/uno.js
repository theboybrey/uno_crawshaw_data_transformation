// uno.js - card logic for the phone page (and its Node check, tools/webapp_check.js).
//   features128(px, stride)          packed 0xRRGGBB values of a 128x128 letterboxed image (model input)
//   classifyColour(px, w, h, stride) card colour, port of firmware/colour_classify.h (COLOUR_CFG_DEFAULT,
//                                    tuned on phone photos of the physical deck)
//   canPlay(pile, namedColour, card) UNO matching, as firmware/uno_maestro_nano/uno_rules.h
(function (root) {
  'use strict';
  var COLOURS = ['red', 'yellow', 'green', 'blue', 'black'];
  var WILD = { plus_four: 1, shuffle_hands: 1, wild_pick: 1, wild_plus_two: 1 };

  function features128(px, stride) {
    var out = new Array(128 * 128);
    for (var i = 0; i < out.length; i++) {
      var o = i * stride;
      out[i] = (px[o] << 16) | (px[o + 1] << 8) | px[o + 2];
    }
    return out;
  }

  // RGB -> OpenCV-style 8-bit HSV, integer maths exactly as colour_rgb_to_hsv in colour_classify.h
  function hsv(r, g, b) {
    var mx = Math.max(r, g, b), mn = Math.min(r, g, b), diff = mx - mn, v = mx;
    var s = mx === 0 ? 0 : Math.trunc((diff * 255 + Math.trunc(mx / 2)) / mx);
    if (diff === 0) return [0, s, v];
    var num, base;
    if (mx === r) { num = g - b; base = 0; } else if (mx === g) { num = b - r; base = 120; } else { num = r - g; base = 240; }
    var h2 = 2 * base + Math.trunc((120 * num + (num >= 0 ? Math.trunc(diff / 2) : -Math.trunc(diff / 2))) / diff);
    h2 = ((h2 + 720) % 720);
    return [Math.trunc((h2 + 2) / 4) % 180, s, v];
  }

  // COLOUR_CFG_DEFAULT: central 50%, stride 2, min_sat 150 (blue 25), min_val 30, hue bounds 10/28/76/146,
  // olive rule off, BLACK below 5% coloured pixels or a winner under 60% of them.
  var CFG = { center: 50, step: 2, minSat: 150, minSatBlue: 25, minVal: 30, redHi: 10, yellowHi: 28, greenHi: 76,
              blueHi: 146, oliveMaxVal: 0, minColouredPct: 5, minWinnerPct: 60 };

  function bin(h) {
    if (h <= CFG.redHi) return 0;
    if (h <= CFG.yellowHi) return 1;
    if (h <= CFG.greenHi) return 2;
    if (h <= CFG.blueHi) return 3;
    return 0;
  }

  function classifyColour(px, w, h, stride) {
    var cw = Math.max(1, Math.trunc(w * CFG.center / 100)), ch = Math.max(1, Math.trunc(h * CFG.center / 100));
    var x0 = Math.trunc((w - cw) / 2), y0 = Math.trunc((h - ch) / 2);
    var votes = [0, 0, 0, 0], sampled = 0, ygHist = new Array(64).fill(0);
    for (var y = y0; y < y0 + ch; y += CFG.step) {
      for (var x = x0; x < x0 + cw; x += CFG.step) {
        var o = (y * w + x) * stride;
        var c = hsv(px[o], px[o + 1], px[o + 2]);
        sampled++;
        if (c[2] < CFG.minVal) continue;
        var bn = bin(c[0]);
        if (c[1] < (bn === 3 ? CFG.minSatBlue : CFG.minSat)) continue;
        votes[bn]++;
        if (bn === 1 || bn === 2) ygHist[c[2] >> 2]++;
      }
    }
    var coloured = votes[0] + votes[1] + votes[2] + votes[3];
    if (sampled === 0 || coloured * 100 < sampled * CFG.minColouredPct) return { colour: 'black', votes: votes, coloured: coloured, sampled: sampled };
    var best = 0;
    for (var i = 1; i < 4; i++) if (votes[i] > votes[best]) best = i;
    if (votes[best] * 100 < coloured * CFG.minWinnerPct) return { colour: 'black', votes: votes, coloured: coloured, sampled: sampled };
    return { colour: COLOURS[best], votes: votes, coloured: coloured, sampled: sampled };
  }

  function canPlay(pile, named, card) {
    if (card.wild) return { ok: true, why: 'wild card, always playable' };
    if (pile.wild) {
      if (!named) return { ok: true, why: 'the pile is a wild with no colour named yet' };
      return card.colour === named ? { ok: true, why: 'matches the named colour, ' + named }
                                   : { ok: false, why: 'the named colour is ' + named };
    }
    if (card.colour && card.colour === pile.colour) return { ok: true, why: 'same colour' };
    if (card.symbol === pile.symbol) return { ok: true, why: 'same symbol' };
    return { ok: false, why: 'different colour and symbol' };
  }

  root.Uno = { features128: features128, classifyColour: classifyColour, canPlay: canPlay, WILD: WILD, hsv: hsv };
  if (typeof module !== 'undefined') module.exports = root.Uno;
})(typeof window !== 'undefined' ? window : globalThis);
