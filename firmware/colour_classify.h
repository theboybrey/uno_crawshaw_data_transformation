// colour_classify.h - UNO card colour from an RGB888 image, integer maths only.
//
// For the symbol-only Edge Impulse model: the model says WHICH symbol, this says
// which colour. Intended for the Arduino Nano 33 BLE Sense (Cortex-M4, no FPU use).
//
// Method (from DATA_REPORT.md, sections 4 and 10):
//   1. Look only at the central region of the frame (the card body), sampling
//      every `step`-th pixel.
//   2. Convert each pixel to HSV on the OpenCV 8-bit scale (H 0-179, S/V 0-255).
//   3. A pixel is "coloured" if S >= min_sat and V >= min_val; each coloured pixel
//      votes for the hue range that contains it.
//   4. BLACK if too few pixels are coloured, or no colour wins a clear majority
//      (black Wild / +4 cards show several colours at once).
//   5. Olive / yellow tie-break: if yellow+green pixels together win and their
//      median V is below olive_max_val, the card is GREEN.
//
// Usage:
//   #include "colour_classify.h"
//   CardColour c = classify_colour(rgb, width, height);           // default config
//   CardColour c = classify_colour(rgb, width, height, &my_cfg);  // custom config
#pragma once
#include <stdint.h>
#include <stddef.h>

enum CardColour : uint8_t { RED = 0, YELLOW = 1, GREEN = 2, BLUE = 3, BLACK = 4 };

struct ColourConfig {
    // Central region: fraction of width/height kept, in percent (100 = whole frame).
    uint8_t center_pct;
    uint8_t step;                // sample every step-th pixel in x and y
    uint8_t min_sat;             // coloured pixel: S >= min_sat (min_sat_blue in the blue range) ...
    uint8_t min_sat_blue;        // blue is darker and less saturated on the physical deck
    uint8_t min_val;             //                 ... and V >= min_val
    // Hue upper bounds (inclusive, OpenCV 0-179). red: [0, red_hi] and [blue_hi+1, 179]
    uint8_t red_hi, yellow_hi, green_hi, blue_hi;
    uint8_t olive_max_val;       // yellow+green winner with median V below this -> GREEN
    uint8_t min_coloured_pct;    // below this % of sampled pixels coloured -> BLACK
    uint8_t min_winner_pct;      // winner must own this % of coloured pixels, else BLACK
};

// Values from DATA_REPORT.md section 4 (Crawshaw corner crops), whole frame.
static const ColourConfig COLOUR_CFG_CRAWSHAW = {
    100, 1, 60, 60, 70, 10, 28, 76, 146, 137, 5, 60,
};

// Tuned for whole-card photos of the physical deck (DATA_REPORT.md section 10),
// chosen on the 291 training-category own photos only, from the middle of a plateau:
//   central 50% of the frame; stride 2;
//   min_sat 150: warm-lit white card areas read as orange with S 60-110, card bodies
//                (red/yellow/green) have S ~185-245;
//   min_sat_blue 25, min_val 30: the deck's navy blue is dark (V ~45-70) and muted
//                (S ~55-110), so it needs its own, lower thresholds.
//   olive_max_val 0 (rule off): the deck's green is separated from yellow by hue alone
//                (green ~36, yellow 23-27); with the rule on, dim yellow cards
//                (median V < 137) were called green.
// Hue boundaries are unchanged from the Crawshaw values.
static const ColourConfig COLOUR_CFG_DEFAULT = {
    50, 2, 150, 25, 30, 10, 28, 76, 146, 0, 5, 60,
};

// RGB -> OpenCV-style 8-bit HSV, integer only.
static inline void colour_rgb_to_hsv(uint8_t r, uint8_t g, uint8_t b,
                                     uint8_t *h, uint8_t *s, uint8_t *v) {
    uint8_t mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
    uint8_t mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
    int32_t diff = (int32_t)mx - mn;
    *v = mx;
    *s = mx == 0 ? 0 : (uint8_t)((diff * 255 + mx / 2) / mx);
    if (diff == 0) { *h = 0; return; }
    int32_t num, base;                      // hue in degrees = base + 60*num/diff
    if (mx == r)      { num = (int32_t)g - b; base = 0;   }
    else if (mx == g) { num = (int32_t)b - r; base = 120; }
    else              { num = (int32_t)r - g; base = 240; }
    // Work in half-degrees: h2 = 2*degrees = 2*base + round(120*num/diff), in 0..719.
    int32_t h2 = 2 * base + (120 * num + (num >= 0 ? diff / 2 : -(diff / 2))) / diff;
    h2 = (h2 + 720) % 720;
    *h = (uint8_t)((h2 + 2) / 4 % 180);     // degrees/2, rounded -> OpenCV 0..179
}

static inline uint8_t colour_hue_bin(uint8_t h, const ColourConfig *c) {
    if (h <= c->red_hi) return RED;
    if (h <= c->yellow_hi) return YELLOW;
    if (h <= c->green_hi) return GREEN;
    if (h <= c->blue_hi) return BLUE;
    return RED;
}

// rgb: width*height*3 bytes, row-major, R G B order.
static inline CardColour classify_colour(const uint8_t *rgb, int width, int height,
                                         const ColourConfig *cfg = &COLOUR_CFG_DEFAULT) {
    if (!rgb || width <= 0 || height <= 0) return BLACK;
    int cw = width * cfg->center_pct / 100, ch = height * cfg->center_pct / 100;
    if (cw < 1) cw = 1;
    if (ch < 1) ch = 1;
    int x0 = (width - cw) / 2, y0 = (height - ch) / 2;
    int step = cfg->step ? cfg->step : 1;

    uint32_t votes[4] = {0, 0, 0, 0};
    uint32_t sampled = 0;
    uint32_t yg_vhist[64] = {0};            // V/4 histogram of yellow+green pixels
    for (int y = y0; y < y0 + ch; y += step) {
        const uint8_t *row = rgb + ((size_t)y * width) * 3;
        for (int x = x0; x < x0 + cw; x += step) {
            const uint8_t *p = row + (size_t)x * 3;
            uint8_t h, s, v;
            colour_rgb_to_hsv(p[0], p[1], p[2], &h, &s, &v);
            sampled++;
            if (v < cfg->min_val) continue;
            uint8_t bin = colour_hue_bin(h, cfg);
            if (s < (bin == BLUE ? cfg->min_sat_blue : cfg->min_sat)) continue;
            votes[bin]++;
            if (bin == YELLOW || bin == GREEN) yg_vhist[v >> 2]++;
        }
    }
    uint32_t coloured = votes[0] + votes[1] + votes[2] + votes[3];
    if (sampled == 0 || coloured * 100 < sampled * cfg->min_coloured_pct) return BLACK;

    uint8_t best = 0;
    for (uint8_t i = 1; i < 4; i++) if (votes[i] > votes[best]) best = i;

    if (best == YELLOW || best == GREEN) {
        uint32_t yg = votes[YELLOW] + votes[GREEN];
        uint32_t half = (yg + 1) / 2, acc = 0;
        uint8_t median_v = 255;
        for (uint8_t i = 0; i < 64; i++) {
            acc += yg_vhist[i];
            if (acc >= half) { median_v = (uint8_t)(i * 4 + 2); break; }
        }
        if (median_v < cfg->olive_max_val && yg * 100 >= coloured * cfg->min_winner_pct)
            return GREEN;
    }
    if (votes[best] * 100 < coloured * cfg->min_winner_pct) return BLACK;
    return (CardColour)best;
}
