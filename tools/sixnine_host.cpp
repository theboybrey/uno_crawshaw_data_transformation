// sixnine_host.cpp - host build of firmware/uno_maestro_nano/sixnine.h for tools/sixnine_nano.py.
// Reads frames [int32 w][int32 h][w*h RGB bytes] on stdin, prints "<six|nine|6/9> <reason>" per frame.
//   c++ -O2 -std=c++17 -I firmware/uno_maestro_nano tools/sixnine_host.cpp -o sixnine_host
//   sixnine_host x0 x1 y0 y1 max_sat min_val val_frac min_digit_pct min_hole_pct bar_min_w bar_max_h bar_min_aspect bar_max_gap wb open
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "sixnine.h"

int main(int argc, char **argv) {
    sixnine::Params p = sixnine::phone_params();
    if (argc == 16) {
        double a[15];
        for (int i = 0; i < 15; i++) a[i] = atof(argv[i + 1]);
        p = sixnine::Params{a[0], a[1], a[2], a[3], (int)a[4], (int)a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13] != 0, (int)a[14]};
    }
    int32_t wh[2];
    while (fread(wh, 4, 2, stdin) == 2) {
        int w = wh[0], h = wh[1];
        std::vector<uint8_t> rgb((size_t)w * h * 3);
        if (fread(rgb.data(), 1, rgb.size(), stdin) != rgb.size()) return 1;
        std::vector<uint8_t> scratch(sixnine::scratch_bytes(w, h, p));
        auto px = [&](int x, int y, uint8_t *r, uint8_t *g, uint8_t *b) {
            const uint8_t *q = &rgb[((size_t)y * w + x) * 3]; *r = q[0]; *g = q[1]; *b = q[2];
        };
        const char *why = "";
        sixnine::Result res = sixnine::classify(px, w, h, p, scratch.data(), scratch.size(), &why);
        printf("%s %s\n", sixnine::RESULT_NAMES[res], why);
    }
    return 0;
}
