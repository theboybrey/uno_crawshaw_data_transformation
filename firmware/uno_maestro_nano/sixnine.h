// sixnine.h - tells a 6 from a 9 once the model has said "six_nine". C++ port of webapp/sixnine.js.
//
// On UNO cards the big number has a short bar under it that shows which way up it is read. Turning the card
// round moves the bar and the number's loop together, so:
//   loop on the same side as the bar       -> 6
//   loop on the opposite side from the bar -> 9
// whichever way up the card is held (upright or upside down; not sideways).
//
// Steps, on a centre region of the frame: optional white balance (the Nano camera has a strong tint); mark white
// pixels (bright, unsaturated); find the number (the white blob nearest the centre, taller than wide, not
// touching the region's edge); find the bar (a wide, flat white blob just above or below it, overlapping it
// sideways); find the loop (the enclosed hole inside the number). If any is missing the answer is UNSURE.
//
// Memory: no allocation and almost no stack. The caller passes a scratch buffer of scratch_bytes(): histograms,
// one byte (mask / blob label) and two bytes (flood-fill stack) per region pixel, and the blob table. On the Nano
// it is part of the model's tensor arena that only holds intermediate tensors during inference, so it is free
// while the check runs (before run_classifier).
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <math.h>

namespace sixnine {

enum Result : uint8_t { UNSURE = 0, SIX = 1, NINE = 2 };
static const char *const RESULT_NAMES[] = {"6/9", "six", "nine"};

struct Params {
    double x0, x1, y0, y1;     // region, as fractions of the frame
    int max_sat, min_val;      // white: saturation <= max_sat, value >= max(min_val, val_frac * 98th percentile)
    double val_frac;
    double min_digit_pct;      // number: at least this % of the region
    double min_hole_pct;       // loop: at least this % of the number's box
    double bar_min_w, bar_max_h, bar_min_aspect, bar_max_gap;   // bar vs number width / height
    bool white_balance;        // scale R, G, B so their 98th percentiles match (camera tint)
    int open;                  // opening steps: shrink then regrow the white mask, cutting thin lines off the number
};
// Tuned on phone photos (webapp/sixnine.js CFG).
static inline Params phone_params() {
    return Params{0.15, 0.85, 0.10, 0.90, 120, 90, 0.6, 1.0, 2.5, 0.45, 0.45, 2.2, 0.7, false, 0};
}
// Tuned on the Nano's 128x96 RGB565 training frames (tools/sixnine_nano.py NANO): a taller region, a lower
// brightness floor and white balance for the camera's tint.
static inline Params nano_params() {
    return Params{0.15, 0.85, 0.05, 0.95, 120, 60, 0.6, 1.0, 2.5, 0.45, 0.45, 2.2, 0.7, true, 0};
}

struct Blob { uint32_t sx, sy; uint16_t n, x0, x1, y0, y1, pad; };
static const int MAX_BLOBS = 250;
static const int MIN_BLOB = 4;
static const size_t HIST_BYTES = 4 * 256 * sizeof(uint16_t);            // blobs smaller than this are specks, not stored          // labels 2..251; 1 = white not yet labelled, 254 = overflow, 255 = outside the loop

static inline int region_w(int w, const Params &p) { return (int)floor(w * p.x1 + 0.5) - (int)floor(w * p.x0 + 0.5); }
static inline int region_h(int h, const Params &p) { return (int)floor(h * p.y1 + 0.5) - (int)floor(h * p.y0 + 0.5); }
static inline size_t scratch_bytes(int w, int h, const Params &p) {
    size_t n = (size_t)region_w(w, p) * region_h(h, p);
    return HIST_BYTES + n + 2 * n + (n & 1) + sizeof(Blob) * MAX_BLOBS + 4;
}

// px(x, y, &r, &g, &b) reads one RGB888 pixel of a w x h frame.
template <typename PX>
Result classify(PX px, int w, int h, const Params &p, uint8_t *scratch, size_t scratch_len, const char **why = nullptr) {
    const int X0 = (int)floor(w * p.x0 + 0.5), X1 = (int)floor(w * p.x1 + 0.5);
    const int Y0 = (int)floor(h * p.y0 + 0.5), Y1 = (int)floor(h * p.y1 + 0.5);
    const int W = X1 - X0, H = Y1 - Y0, N = W * H;
    if (why) *why = "";
    if (scratch_len < scratch_bytes(w, h, p) || N <= 0 || N > 65535) { if (why) *why = "no scratch"; return UNSURE; }
    uint16_t *hr = (uint16_t *)scratch, *hg = hr + 256, *hb = hg + 256, *hist = hb + 256;
    for (int i = 0; i < 4 * 256; i++) hr[i] = 0;
    uint8_t *lab = scratch + HIST_BYTES;
    uint16_t *stack = (uint16_t *)(lab + N + (N & 1));
    Blob *blobs = (Blob *)(((uintptr_t)(stack + N) + 3) & ~(uintptr_t)3);
    uint8_t r, g, b;

    // white balance gains from each channel's 98th percentile
    double gr = 1, gg = 1, gb = 1;
    if (p.white_balance) {
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) { px(X0 + x, Y0 + y, &r, &g, &b); hr[r]++; hg[g]++; hb[b]++; }
        int pr = 255, pg = 255, pb = 255, ar = 0, ag = 0, ab = 0;
        for (int i = 255; i >= 0; i--) { ar += hr[i]; if (ar >= N * 0.02) { pr = i; break; } }
        for (int i = 255; i >= 0; i--) { ag += hg[i]; if (ag >= N * 0.02) { pg = i; break; } }
        for (int i = 255; i >= 0; i--) { ab += hb[i]; if (ab >= N * 0.02) { pb = i; break; } }
        int m = pr > pg ? (pr > pb ? pr : pb) : (pg > pb ? pg : pb);
        gr = (double)m / (pr ? pr : 1); gg = (double)m / (pg ? pg : 1); gb = (double)m / (pb ? pb : 1);
    }
    auto read = [&](int x, int y, int *val, int *sat) {
        px(X0 + x, Y0 + y, &r, &g, &b);
        int R = r, G = g, B = b;
        if (p.white_balance) {
            R = (int)floor(r * gr + 0.5); G = (int)floor(g * gg + 0.5); B = (int)floor(b * gb + 0.5);
            if (R > 255) R = 255; if (G > 255) G = 255; if (B > 255) B = 255;
        }
        int mx = R > G ? (R > B ? R : B) : (G > B ? G : B), mn = R < G ? (R < B ? R : B) : (G < B ? G : B);
        *val = mx;
        *sat = mx == 0 ? 0 : (int)floor((double)(mx - mn) * 255 / mx + 0.5);
    };

    // white threshold relative to the brightest part of the region
    int v, s;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) { read(x, y, &v, &s); hist[v]++; }
    int acc = 0, p98 = 255;
    for (int i = 255; i >= 0; i--) { acc += hist[i]; if (acc >= N * 0.02) { p98 = i; break; } }
    int thr = (int)floor(p98 * p.val_frac + 0.5);
    if (thr < p.min_val) thr = p.min_val;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        read(x, y, &v, &s);
        lab[y * W + x] = (v >= thr && s <= p.max_sat) ? 1 : 0;
    }
    // opening, in place in lab: bit 0 = original mask, bit 1 / bit 2 = working copies (as webapp/sixnine.js)
    if (p.open > 0) {
        for (int i = 0; i < N; i++) lab[i] = lab[i] ? 3 : 0;               // bit 0 original, bit 1 current
        for (int e = 0; e < p.open; e++) {
            for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
                int i = y * W + x;
                bool keep = x > 0 && y > 0 && x < W - 1 && y < H - 1 && (lab[i] & 2) && (lab[i - 1] & 2) &&
                            (lab[i + 1] & 2) && (lab[i - W] & 2) && (lab[i + W] & 2);
                lab[i] = (lab[i] & 3) | (keep ? 4 : 0);
            }
            for (int i = 0; i < N; i++) lab[i] = (lab[i] & 1) | ((lab[i] & 4) ? 2 : 0);
        }
        for (int e = 0; e < p.open; e++) {
            for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
                int i = y * W + x;
                bool grow = (lab[i] & 1) && ((lab[i] & 2) || (x > 0 && (lab[i - 1] & 2)) || (x < W - 1 && (lab[i + 1] & 2)) ||
                                             (y > 0 && (lab[i - W] & 2)) || (y < H - 1 && (lab[i + W] & 2)));
                lab[i] = (lab[i] & 3) | (grow ? 4 : 0);
            }
            for (int i = 0; i < N; i++) lab[i] = (lab[i] & 1) | ((lab[i] & 4) ? 2 : 0);
        }
        for (int i = 0; i < N; i++) lab[i] = (lab[i] & 2) ? 1 : 0;
    }

    // connected white blobs (4-neighbour)
    int nb = 0;
    for (int i = 0; i < N; i++) {
        if (lab[i] != 1) continue;
        uint8_t id = nb < MAX_BLOBS ? (uint8_t)(nb + 2) : 254;
        Blob bl = {0, 0, 0, (uint16_t)W, 0, (uint16_t)H, 0, 0};
        int sp = 0;
        stack[sp++] = (uint16_t)i; lab[i] = id;
        while (sp) {
            int k = stack[--sp], kx = k % W, ky = k / W;
            bl.n++; bl.sx += kx; bl.sy += ky;
            if (kx < bl.x0) bl.x0 = kx; if (kx > bl.x1) bl.x1 = kx; if (ky < bl.y0) bl.y0 = ky; if (ky > bl.y1) bl.y1 = ky;
            if (kx > 0 && lab[k - 1] == 1) { lab[k - 1] = id; stack[sp++] = k - 1; }
            if (kx < W - 1 && lab[k + 1] == 1) { lab[k + 1] = id; stack[sp++] = k + 1; }
            if (ky > 0 && lab[k - W] == 1) { lab[k - W] = id; stack[sp++] = k - W; }
            if (ky < H - 1 && lab[k + W] == 1) { lab[k + W] = id; stack[sp++] = k + W; }
        }
        if (nb < MAX_BLOBS && bl.n >= MIN_BLOB) { blobs[nb++] = bl; continue; }
        // specks (and blobs past the table) are relabelled 254 so their label can be reused; they can never be
        // the number or the bar
        if (id == 254) continue;
        sp = 0; stack[sp++] = (uint16_t)i; lab[i] = 254;
        while (sp) {
            int k = stack[--sp], kx = k % W, ky = k / W;
            if (kx > 0 && lab[k - 1] == id) { lab[k - 1] = 254; stack[sp++] = k - 1; }
            if (kx < W - 1 && lab[k + 1] == id) { lab[k + 1] = 254; stack[sp++] = k + 1; }
            if (ky > 0 && lab[k - W] == id) { lab[k - W] = 254; stack[sp++] = k - W; }
            if (ky < H - 1 && lab[k + W] == id) { lab[k + W] = 254; stack[sp++] = k + W; }
        }
    }
    auto cx = [](const Blob &bl) { return (double)bl.sx / bl.n; };
    auto cy = [](const Blob &bl) { return (double)bl.sy / bl.n; };
    auto bw = [](const Blob &bl) { return bl.x1 - bl.x0 + 1; };
    auto bh = [](const Blob &bl) { return bl.y1 - bl.y0 + 1; };

    // the number: tall blob, not touching the region's edge, nearest the centre
    int digit = -1;
    double best = 1e9;
    for (int k = 0; k < nb; k++) {
        const Blob &bl = blobs[k];
        if (bl.n < N * p.min_digit_pct / 100 || bh(bl) < bw(bl) * 1.05) continue;
        if (bl.x0 == 0 || bl.y0 == 0 || bl.x1 == W - 1 || bl.y1 == H - 1) continue;
        double d = (cx(bl) - W / 2.0) * (cx(bl) - W / 2.0) + (cy(bl) - H / 2.0) * (cy(bl) - H / 2.0);
        if (d < best) { best = d; digit = k; }
    }
    if (digit < 0) { if (why) *why = "number not found"; return UNSURE; }
    const Blob D = blobs[digit];

    // the bar: wide and flat, overlapping the number sideways, close above or below it
    int bar = -1;
    best = 1e9;
    for (int k = 0; k < nb; k++) {
        if (k == digit) continue;
        const Blob &bl = blobs[k];
        if (bw(bl) < bw(D) * p.bar_min_w || bh(bl) > bh(D) * p.bar_max_h || bw(bl) < bh(bl) * p.bar_min_aspect) continue;
        int ov = (bl.x1 < D.x1 ? bl.x1 : D.x1) - (bl.x0 > D.x0 ? bl.x0 : D.x0);
        if (ov < (bw(bl) < bw(D) ? bw(bl) : bw(D)) * 0.5) continue;
        double gap = cy(bl) > cy(D) ? (double)bl.y0 - D.y1 : (double)D.y0 - bl.y1;
        if (gap < -2 || gap > bh(D) * p.bar_max_gap) continue;
        if (gap < best) { best = gap; bar = k; }
    }
    if (bar < 0) { if (why) *why = "bar not found"; return UNSURE; }
    const double bar_cy = cy(blobs[bar]);

    // the loop: pixels in the number's box that are not the number and cannot reach the box's edge
    const uint8_t did = (uint8_t)(digit + 2);
    const int bx0 = D.x0, by0 = D.y0, BW = bw(D), BH = bh(D);
    auto at = [&](int x, int y) -> uint8_t & { return lab[(by0 + y) * W + bx0 + x]; };
    int sp = 0;
    for (int x = 0; x < BW; x++) for (int y = 0; y < BH; y += (x == 0 || x == BW - 1) ? 1 : (BH > 1 ? BH - 1 : 1)) {
        uint8_t &c = at(x, y);
        if (c != did && c != 255) { c = 255; stack[sp++] = (uint16_t)(y * BW + x); }
    }
    while (sp) {
        int q = stack[--sp], qx = q % BW, qy = q / BW;
        const int nx[4] = {qx - 1, qx + 1, qx, qx}, ny[4] = {qy, qy, qy - 1, qy + 1};
        for (int k = 0; k < 4; k++) {
            if (nx[k] < 0 || ny[k] < 0 || nx[k] >= BW || ny[k] >= BH) continue;
            uint8_t &c = at(nx[k], ny[k]);
            if (c != did && c != 255) { c = 255; stack[sp++] = (uint16_t)(ny[k] * BW + nx[k]); }
        }
    }
    long hn = 0, hy = 0;
    for (int y = 0; y < BH; y++) for (int x = 0; x < BW; x++) { uint8_t c = at(x, y); if (c != did && c != 255) { hn++; hy += y; } }
    if (hn < BW * BH * p.min_hole_pct / 100) { if (why) *why = "loop not found"; return UNSURE; }

    bool loop_below = by0 + (double)hy / hn > cy(D), bar_below = bar_cy > cy(D);
    if (why) *why = loop_below ? (bar_below ? "loop low, bar below" : "loop low, bar above")
                               : (bar_below ? "loop high, bar below" : "loop high, bar above");
    return loop_below == bar_below ? SIX : NINE;
}

}  // namespace sixnine
