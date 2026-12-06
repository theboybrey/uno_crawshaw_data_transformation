// uno_maestro_nano.ino - UNO card reader for the Arduino Nano 33 BLE Sense + OV7675 camera.
//
// The neural network (Edge Impulse project uno_maestro, run 5, int8, 17 symbol classes) says WHICH symbol;
// nano_colour.h says WHICH colour. Black cards (plus_four, shuffle_hands, wild_pick, wild_plus_two) are
// reported as "wild". six_nine is reported as "6/9" (the model does not separate them).
//
// Pipeline per frame:
//   camera 160x120 RGB565  ->  model input: resized to 128x96, centred in a black 128x128 frame
//                              (Edge Impulse "fit-long", the resize mode the model was trained with)
//                          ->  colour: white balance + HSV votes on the same 160x120 frame
// The model input is computed on the fly from the camera buffer (no extra image copy), so RAM use is the
// 38,400-byte frame plus the model's tensor arena.
//
// Serial (115200): one "CARD:" line per frame. Send 'p' to print the next frame as hex (debugging),
// 's' to stop / start.
#include <uno_maestro_inferencing.h>
#include <Arduino_OV767X.h>
#include "ov7675_camera.h"
#include "nano_colour.h"

#define CAM_W 160
#define CAM_H 120
#define IN_W EI_CLASSIFIER_INPUT_WIDTH     // 128
#define IN_H EI_CLASSIFIER_INPUT_HEIGHT    // 128
#define FIT_H (CAM_H * IN_W / CAM_W)       // 96: 160x120 scaled to width 128
#define PAD_Y ((IN_H - FIT_H) / 2)         // 16 black rows above and below
#define MIN_CONFIDENCE 0.60f

uint32_t resize_col_sz = CAM_W;            // used by OV7675::readFrame
uint32_t resize_row_sz = CAM_H;

static OV7675 Cam;
static uint8_t frame[CAM_W * CAM_H * 2] __attribute__((aligned(4)));
static bool running = true;

static inline void px565(int x, int y, uint8_t *r, uint8_t *g, uint8_t *b) {
    const uint8_t *p = &frame[(y * CAM_W + x) * 2];
    uint16_t v = (p[0] << 8) | p[1];
    *r = ((v >> 11) & 0x1f) << 3;
    *g = ((v >> 5) & 0x3f) << 2;
    *b = (v & 0x1f) << 3;
}

// Model input pixel (ox, oy) of the 128x128 letterboxed image, bilinear sample of the camera frame.
static uint32_t model_pixel(int ox, int oy) {
    if (oy < PAD_Y || oy >= PAD_Y + FIT_H) return 0;
    // source coordinate in 1/256 pixel: (o + 0.5) * scale - 0.5, scale = 160/128 = 1.25
    int32_t sx = ((2 * ox + 1) * 256 * CAM_W / IN_W - 256) / 2;
    int32_t sy = ((2 * (oy - PAD_Y) + 1) * 256 * CAM_H / FIT_H - 256) / 2;
    if (sx < 0) sx = 0;
    if (sy < 0) sy = 0;
    int x0 = sx >> 8, y0 = sy >> 8, fx = sx & 255, fy = sy & 255;
    int x1 = x0 + 1 < CAM_W ? x0 + 1 : x0, y1 = y0 + 1 < CAM_H ? y0 + 1 : y0;
    uint8_t c[4][3];
    px565(x0, y0, &c[0][0], &c[0][1], &c[0][2]);
    px565(x1, y0, &c[1][0], &c[1][1], &c[1][2]);
    px565(x0, y1, &c[2][0], &c[2][1], &c[2][2]);
    px565(x1, y1, &c[3][0], &c[3][1], &c[3][2]);
    uint32_t out = 0;
    for (int k = 0; k < 3; k++) {
        uint32_t top = c[0][k] * (256 - fx) + c[1][k] * fx;
        uint32_t bot = c[2][k] * (256 - fx) + c[3][k] * fx;
        uint32_t v = (top * (256 - fy) + bot * fy + 32768) >> 16;
        out = (out << 8) | (v > 255 ? 255 : v);
    }
    return out;  // 0xRRGGBB, the packed format Edge Impulse image models expect
}

static int get_model_data(size_t offset, size_t length, float *out) {
    for (size_t i = 0; i < length; i++) {
        size_t ix = offset + i;
        out[i] = (float)model_pixel(ix % IN_W, ix / IN_W);
    }
    return 0;
}

static bool is_black_card(const char *label) {
    return !strcmp(label, "plus_four") || !strcmp(label, "shuffle_hands") || !strcmp(label, "wild_pick") ||
           !strcmp(label, "wild_plus_two");
}

static void print_frame_hex() {
    ei_printf("FRAME %d %d RGB565BE\r\n", CAM_W, CAM_H);
    static const char HEX_CHARS[] = "0123456789abcdef";
    char line[CAM_W * 4 + 1];
    for (int y = 0; y < CAM_H; y++) {
        const uint8_t *p = &frame[y * CAM_W * 2];
        for (int i = 0; i < CAM_W * 2; i++) {
            line[2 * i] = HEX_CHARS[p[i] >> 4];
            line[2 * i + 1] = HEX_CHARS[p[i] & 15];
        }
        line[CAM_W * 4] = 0;
        Serial.println(line);
    }
    ei_printf("END FRAME\r\n");
}

void setup() {
    Serial.begin(115200);
    uint32_t t0 = millis();
    while (!Serial && millis() - t0 < 5000) {}
    ei_printf("uno_maestro_nano: %d classes, input %dx%d, model run 5 (int8)\r\n",
              EI_CLASSIFIER_LABEL_COUNT, IN_W, IN_H);
    if (!Cam.begin(QQVGA, RGB565, 1)) {
        ei_printf("ERR: camera init failed\r\n");
        while (true) delay(1000);
    }
    ei_printf("camera ready (160x120 RGB565)\r\n");
}

void loop() {
    bool dump = false;
    while (Serial.available() > 0) {
        char c = Serial.read();
        if (c == 's') { running = !running; ei_printf(running ? "started\r\n" : "stopped\r\n"); }
        if (c == 'p') dump = true;
    }
    if (!running) { delay(100); return; }

    uint32_t t_cap = millis();
    Cam.readFrame(frame);
    t_cap = millis() - t_cap;
    if (dump) print_frame_hex();

    ei::signal_t signal;
    signal.total_length = IN_W * IN_H;
    signal.get_data = &get_model_data;
    ei_impulse_result_t result = {0};
    EI_IMPULSE_ERROR err = run_classifier(&signal, &result, false);
    if (err != EI_IMPULSE_OK) {
        ei_printf("ERR: run_classifier %d\r\n", err);
        delay(500);
        return;
    }

    // top-3 symbols
    int top[3] = {-1, -1, -1};
    for (int i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        float v = result.classification[i].value;
        for (int k = 0; k < 3; k++) {
            if (top[k] < 0 || v > result.classification[top[k]].value) {
                for (int m = 2; m > k; m--) top[m] = top[m - 1];
                top[k] = i;
                break;
            }
        }
    }
    const char *symbol = result.classification[top[0]].label;
    float conf = result.classification[top[0]].value;

    uint32_t t_col = millis();
    nano_colour::Debug dbg;
    nano_colour::Colour colour = nano_colour::classify(px565, CAM_W, CAM_H, nano_colour::Params(), &dbg);
    t_col = millis() - t_col;

    const char *colour_name = is_black_card(symbol) ? "wild" : nano_colour::NAMES[colour];
    const char *shown = strcmp(symbol, "six_nine") ? symbol : "6/9";
    if (conf < MIN_CONFIDENCE) {
        ei_printf("CARD: uncertain");
    } else if (!is_black_card(symbol) && colour == nano_colour::BLACK) {
        ei_printf("CARD: %s (colour unclear)", shown);
    } else {
        ei_printf("CARD: %s %s", colour_name, shown);
    }
    ei_printf(" | symbol %s ", symbol);
    ei_printf_float(conf);
    ei_printf(" | colour %s", nano_colour::NAMES[colour]);
    ei_printf(" | top3");
    for (int k = 0; k < 3; k++) {
        ei_printf(" %s ", result.classification[top[k]].label);
        ei_printf_float(result.classification[top[k]].value);
    }
    ei_printf(" | ms cap %lu dsp %d nn %d col %lu\r\n", (unsigned long)t_cap, result.timing.dsp,
              result.timing.classification, (unsigned long)t_col);
}
