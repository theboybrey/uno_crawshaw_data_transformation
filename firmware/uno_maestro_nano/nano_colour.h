// nano_colour.h - UNO card colour from a Nano 33 BLE camera frame (OV7675, 160x120), integer maths.
//
// C++ port of tools/nano_colour_calib.py (leave-one-card-out 86.1% on the 79 Nano frames; parameters
// below are the best setting on all 79, see reports/nano_colour_calib.json).
//
//   1. White balance: pixels with low saturation ((max-min)/(max+1) < 0.25) are "neutral" (white card border,
//      white background). Their brightest 20% (V >= 80th percentile) give a reference grey; each channel is
//      scaled so the reference becomes neutral. (Fewer than 51 neutral pixels: threshold = 90th percentile of
//      V over the whole frame.)
//   2. Central 50% of the frame, OpenCV-style HSV (H 0-179, S/V 0-255).
//   3. Coloured pixel: S >= 60 and V >= 30. Under 3% coloured -> BLACK.
//   4. Votes: red (H <= 11 or H > 150), yellow (11 < H <= 35), green/blue (35 < H <= 150).
//      Winner under 50% of coloured pixels -> BLACK.
//   5. Green/blue (they share hue ~60 on this camera): BLUE if (median V < 75 and median S >= 140) or
//      median H >= 95, otherwise GREEN.
//
// The frame is read through a pixel accessor so the same code runs on the camera buffer (RGB565) on the
// Nano and on decoded JPEG frames on a PC (tools/nano_colour_check.py compares it with the Python version).
#pragma once
#include <stdint.h>
#include <string.h>

namespace nano_colour {

enum Colour : uint8_t { RED = 0, YELLOW = 1, GREEN = 2, BLUE = 3, BLACK = 4 };
static const char *const NAMES[] = {"red", "yellow", "green", "blue", "black"};

struct Params {
    uint8_t min_sat = 60, min_val = 30;
    uint8_t min_col_pct = 3;        // min_col 0.03
    uint8_t red_hi = 11, yel_hi = 35, gb_hi = 150;
    uint8_t min_win_pct = 50;       // min_win 0.5
    uint8_t blue_v = 75, blue_s = 140, blue_h = 95;
};

static inline void rgb_to_hsv(uint8_t r, uint8_t g, uint8_t b, uint8_t *h, uint8_t *s, uint8_t *v) {
    uint8_t mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
    uint8_t mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
    int32_t diff = (int32_t)mx - mn;
    *v = mx;
    *s = mx == 0 ? 0 : (uint8_t)((diff * 255 + mx / 2) / mx);
    if (diff == 0) { *h = 0; return; }
    int32_t num, base;
    if (mx == r)      { num = (int32_t)g - b; base = 0;   }
    else if (mx == g) { num = (int32_t)b - r; base = 120; }
    else              { num = (int32_t)r - g; base = 240; }
    int32_t h2 = 2 * base + (120 * num + (num >= 0 ? diff / 2 : -(diff / 2))) / diff;  // half-degrees
    h2 = (h2 + 720) % 720;
    *h = (uint8_t)((h2 + 2) / 4 % 180);
}

// Median of a 256-bin histogram (lower median for even counts).
static inline uint8_t hist_median(const uint16_t *hist, uint32_t n) {
    uint32_t half = (n + 1) / 2, acc = 0;
    for (int i = 0; i < 256; i++) { acc += hist[i]; if (acc >= half) return (uint8_t)i; }
    return 255;
}

// Smallest value with at least pct% of the histogram at or below it (numpy-like percentile, nearest rank).
static inline uint8_t hist_percentile(const uint16_t *hist, uint32_t n, uint8_t pct) {
    uint32_t want = (n * pct + 99) / 100, acc = 0;
    if (want == 0) want = 1;
    for (int i = 0; i < 256; i++) { acc += hist[i]; if (acc >= want) return (uint8_t)i; }
    return 255;
}

struct Debug {
    uint16_t gain_q8[3];            // white-balance gains, 256 = 1.0
    uint32_t coloured, sampled, votes[3];
    uint8_t med_v, med_s, med_h;
};

// get(x, y, &r, &g, &b) returns the pixel at column x, row y.
template <typename Get>
Colour classify(Get get, int width, int height, const Params &p = Params(), Debug *dbg = nullptr) {
    // Scratch histograms (2 KB) on the stack: on the Nano static RAM is needed for the model's heap arena.
    uint16_t hv[256], gbv[256], gbs[256], gbh[256];

    // --- 1. white balance reference -------------------------------------------------------------
    memset(hv, 0, sizeof(hv));
    uint32_t n_neutral = 0;
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++) {
            uint8_t r, g, b; get(x, y, &r, &g, &b);
            uint8_t mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
            uint8_t mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
            if ((uint32_t)(mx - mn) * 4 < (uint32_t)(mx + 1)) { hv[mx]++; n_neutral++; }   // s < 0.25
        }
    uint8_t thr;
    if (n_neutral > 50) {
        thr = hist_percentile(hv, n_neutral, 80);
    } else {
        memset(hv, 0, sizeof(hv));
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++) {
                uint8_t r, g, b; get(x, y, &r, &g, &b);
                hv[r > g ? (r > b ? r : b) : (g > b ? g : b)]++;
            }
        thr = hist_percentile(hv, (uint32_t)width * height, 90);
    }
    uint32_t sum[3] = {0, 0, 0}, nref = 0;
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++) {
            uint8_t r, g, b; get(x, y, &r, &g, &b);
            uint8_t mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
            uint8_t mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
            if ((uint32_t)(mx - mn) * 4 < (uint32_t)(mx + 1) && mx >= thr) {
                sum[0] += r; sum[1] += g; sum[2] += b; nref++;
            }
        }
    uint32_t gain[3] = {256, 256, 256};
    if (nref > 0 && sum[0] && sum[1] && sum[2]) {
        uint32_t mean_all = (sum[0] + sum[1] + sum[2]) / 3;            // all scaled by nref, cancels out
        for (int c = 0; c < 3; c++) gain[c] = (mean_all * 256 + sum[c] / 2) / sum[c];
    }

    // --- 2-4. HSV votes over the central 50% ----------------------------------------------------
    int y0 = height / 4, x0 = width / 4;
    uint32_t votes[3] = {0, 0, 0}, coloured = 0, sampled = 0;
    memset(gbv, 0, sizeof(gbv)); memset(gbs, 0, sizeof(gbs)); memset(gbh, 0, sizeof(gbh));
    for (int y = y0; y < height - y0; y++)
        for (int x = x0; x < width - x0; x++) {
            uint8_t r, g, b; get(x, y, &r, &g, &b);
            uint32_t rr = (r * gain[0]) >> 8, gg = (g * gain[1]) >> 8, bb = (b * gain[2]) >> 8;
            uint8_t h, s, v;
            rgb_to_hsv(rr > 255 ? 255 : rr, gg > 255 ? 255 : gg, bb > 255 ? 255 : bb, &h, &s, &v);
            sampled++;
            if (s < p.min_sat || v < p.min_val) continue;
            coloured++;
            if (h <= p.red_hi || h > p.gb_hi) votes[0]++;
            else if (h <= p.yel_hi) votes[1]++;
            else { votes[2]++; gbv[v]++; gbs[s]++; gbh[h]++; }
        }
    Colour out;
    if (sampled == 0 || coloured * 100 < sampled * p.min_col_pct) {
        out = BLACK;
    } else {
        int win = 0;
        for (int i = 1; i < 3; i++) if (votes[i] > votes[win]) win = i;
        if (votes[win] * 100 < coloured * p.min_win_pct) out = BLACK;
        else if (win == 0) out = RED;
        else if (win == 1) out = YELLOW;
        else {
            uint8_t mv = hist_median(gbv, votes[2]), ms = hist_median(gbs, votes[2]), mh = hist_median(gbh, votes[2]);
            if (dbg) { dbg->med_v = mv; dbg->med_s = ms; dbg->med_h = mh; }
            out = ((mv < p.blue_v && ms >= p.blue_s) || mh >= p.blue_h) ? BLUE : GREEN;
        }
    }
    if (dbg) {
        for (int c = 0; c < 3; c++) { dbg->gain_q8[c] = (uint16_t)gain[c]; dbg->votes[c] = votes[c]; }
        dbg->coloured = coloured; dbg->sampled = sampled;
    }
    return out;
}

}  // namespace nano_colour
