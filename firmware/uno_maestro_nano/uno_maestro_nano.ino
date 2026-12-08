// uno_maestro_nano.ino - UNO card reader for the Arduino Nano 33 BLE Sense + OV7675 camera.
//
// The neural network (Edge Impulse project uno_maestro, int8; run and class count in model_info.h) says WHICH
// symbol; nano_colour.h says WHICH colour and whether a card is present at all. Black cards (plus_four,
// shuffle_hands, wild_pick, wild_plus_two) are reported as "wild". The model has one class for 6 and 9
// (six_nine); sixnine.h then reads the bar under the number to say six or nine, and "6/9" is reported only when
// the bar cannot be read.
//
// Output: "CARD: none" when the presence gate finds no card in the centre (white border next to card colour;
// the network is then skipped) or when the network says no_card; "CARD: uncertain" below 60% confidence;
// otherwise "CARD: <colour> <symbol>".
//
// Pipeline per frame:
//   camera 128x96 RGB565 (the driver downsamples the full VGA sensor; the training frames were 160x120,
//   which Edge Impulse's "fit-long" resize also turns into 128x96)
//     -> model input: the frame centred in a black 128x128 image (fit-long padding), read on the fly
//     -> colour: white balance + HSV votes on the same frame
//     -> 6 or 9: the bar under the number (sixnine.h), only when the network says six_nine; its region of the
//        frame is copied (15,480 bytes) before the network overwrites the frame
//
// RAM: the model's tensor arena (179,968 bytes) did not fit in the heap next to a separate frame buffer
// (largest free block 176,064 bytes, and the SDK also allocates a 4 KB page buffer during inference).
// So the arena is one static block (ei_calloc / ei_free below hand it to the SDK, not zeroed) and the camera
// frame lives INSIDE it, in the second half of the model's input tensor (arena offsets 24,576-49,152):
//   - EON places the input tensor at arena offset 0 (49,152 bytes); all other planned tensors end at 131,072
//     and persistent/scratch buffers are taken from the arena's end, so init does not touch the frame;
//   - the SDK fills the input tensor front to back in pages of 1,024 pixels (3 bytes each), reading each page
//     from the frame (2 bytes per pixel, image rows start at pixel 2,048) before writing it; the write
//     position never reaches frame bytes not yet read (needs frame offset >= 17,408);
//   - the colour detector, the presence gate and the 'p' dump run before run_classifier, while the frame is intact;
//     the 6/9 check runs after it, on its own copy of its region, and only if the top symbol is six_nine;
//   - the 6/9 check's scratch memory (about 30 KB) is arena offsets 49,152-81,920: planned intermediate tensors,
//     which only hold data while run_classifier runs (free again once it has returned).
//
// Game (uno_rules.h): the first confident card becomes the pile card ("PILE: ... you can play ..."); every
// later card is checked against it ("PLAY: ... YES/NO/MAYBE"), and the RGB LED shows green (playable), red (not)
// or yellow (maybe: a 6 or 9 whose bar could not be read).
// Keys: t = next card becomes the pile card, c = clear, r/y/g/b = colour named after a wild pile card,
// m = LED mode: play verdict (default) or the card's own colour (red, yellow, green, blue; white for a wild).
//
// Serial (115200): one "CARD:" line per frame. Send 'p' to print the next frame as hex (debugging),
// 'f' to run the network on the next frame even if the presence gate says no card (timing / debugging),
// 'l' to run the network on the next frame and print each layer's time (LAYER <i> <us>), 's' to stop / start.
#include <uno_maestro_inferencing.h>
#include <Arduino_OV767X.h>
#include "ov7675_camera.h"
#include "nano_colour.h"
#include "model_info.h"                   // MODEL_RUN, ARENA_BYTES (tools/maestro_deploy.py)
#include "uno_rules.h"
#include "sixnine.h"

#define CAM_W 128
#define CAM_H 96
#define IN_W EI_CLASSIFIER_INPUT_WIDTH     // 128
#define IN_H EI_CLASSIFIER_INPUT_HEIGHT    // 128
#define PAD_Y ((IN_H - CAM_H) / 2)         // 16 black rows above and below
#define MIN_CONFIDENCE 0.60f
#define CAM_FPS 1                          // the driver reads pixels in a busy loop: 5 fps corrupted the frame, 2 fps hung the board

uint32_t resize_col_sz = CAM_W;            // used by OV7675::readFrame
uint32_t resize_row_sz = CAM_H;

static OV7675 Cam;
static bool running = true;
static bool led_card_colour = false;      // 'm': LED shows the card's colour instead of the play verdict
static bool layers_next = false;          // 'l': print each layer's time after the next inference
extern uint32_t uno_layer_us[64];         // filled by the EON model (tools/maestro_deploy.py timing)
extern uint32_t uno_layer_count;

// Game state: the card on the pile, and the colour named after a wild card.
static uno_rules::Card pile;
static bool pile_set = false, set_pile_next = true;
static int8_t wild_colour = uno_rules::NONE;

// RGB LED (active low): green = you can play the card shown, red = you cannot, yellow = maybe (6/9 unreadable),
// blue = pile card stored.
static void led(bool r, bool g, bool b) {
    digitalWrite(LEDR, r ? LOW : HIGH);
    digitalWrite(LEDG, g ? LOW : HIGH);
    digitalWrite(LEDB, b ? LOW : HIGH);
}

static void print_card(const uno_rules::Card &c) {
    const char *sym = strcmp(c.symbol, "six_nine") ? c.symbol : "6/9";
    if (c.wild) ei_printf("wild %s", sym);
    else ei_printf("%s %s", uno_rules::COLOUR_NAMES[c.colour], sym);
}

static void game_step(const uno_rules::Card &card) {
    using namespace uno_rules;
    if (set_pile_next || !pile_set) {
        pile = card;
        pile_set = true;
        set_pile_next = false;
        wild_colour = NONE;
        led(false, false, true);
        ei_printf("PILE: ");
        print_card(pile);
        if (pile.wild) {
            ei_printf(" -> wild: send r / y / g / b for the colour named; until then any card can follow\r\n");
        } else {
            const char *sym = strcmp(pile.symbol, "six_nine") ? pile.symbol : "6/9";
            ei_printf(" -> you can play: any %s card, any %s, or a wild card\r\n",
                      COLOUR_NAMES[pile.colour], sym);
        }
        return;
    }
    if (card.wild == pile.wild && card.colour == pile.colour && !strcmp(card.symbol, pile.symbol)) {
        ei_printf("PILE: still showing the pile card (send t, then show the new pile card)\r\n");
        return;
    }
    Verdict v = can_play(pile, wild_colour, card);
    led(v == NO || v == MAYBE_SIX_NINE, v != NO, false);
    ei_printf("PLAY: ");
    print_card(card);
    ei_printf(" on ");
    print_card(pile);
    if (pile.wild && wild_colour != NONE) ei_printf(" (colour named: %s)", COLOUR_NAMES[wild_colour]);
    ei_printf(" -> %s", VERDICT_TEXT[v]);
    ei_printf("\r\n");
}

#define FRAME_OFFSET 24576                  // inside the input tensor, see the header comment
// ei_aligned_calloc asks for ARENA_BYTES + 17 and aligns (block + 2) up to 16: the arena starts at block + 16.
alignas(16) static uint8_t arena_block[ARENA_BYTES + 32];
static uint8_t *const arena = arena_block + 16;
static uint8_t *const frame = arena + FRAME_OFFSET;
static_assert(FRAME_OFFSET + CAM_W * CAM_H * 2 <= IN_W * IN_H * 3, "frame must lie inside the input tensor");
static_assert(FRAME_OFFSET >= 17408, "input fill would overwrite unread frame bytes");
#define SN_OFFSET 49152                     // 6/9 check scratch: after the input tensor, inside the planned tensors
#define SN_SCRATCH 32768
static_assert(SN_OFFSET + SN_SCRATCH <= 131072 && SN_OFFSET + SN_SCRATCH <= ARENA_BYTES,
              "6/9 scratch must stay inside the planned intermediate tensors");

void *ei_calloc(size_t nitems, size_t size) {
    size_t bytes = nitems * size;
    if (bytes >= ARENA_BYTES && bytes <= sizeof(arena_block)) return arena_block;   // the tensor arena
    if (bytes >= 100000) ei_printf("ERR: unexpected %u-byte allocation\r\n", (unsigned)bytes);
    return calloc(nitems, size);
}

void ei_free(void *ptr) {
    if (ptr == arena_block) return;
    free(ptr);
}

// The 6/9 check's region of the frame (sixnine::nano_params(): x 19-108, y 5-90; checked in setup()), copied
// before run_classifier overwrites the frame, so the check can run afterwards and only for six_nine.
// The same buffer is the camera driver's row buffer during Cam.readFrame (12,804 bytes; it used to be
// malloc'ed on every frame, and after this buffer was added the heap was too small for it): the two uses
// never overlap, since the copy is made after the frame is read and used before the next one.
#define SN_X0 19
#define SN_Y0 5
#define SN_W 90
#define SN_H 86
static uint8_t sn_copy[SN_W * SN_H * 2];
static bool sn_region_ok = false;

static void keep_sn_region() {
    for (int y = 0; y < SN_H; y++)
        memcpy(&sn_copy[y * SN_W * 2], &frame[((SN_Y0 + y) * CAM_W + SN_X0) * 2], SN_W * 2);
}

static inline void px565_sn(int x, int y, uint8_t *r, uint8_t *g, uint8_t *b) {   // frame coordinates
    const uint8_t *p = &sn_copy[((y - SN_Y0) * SN_W + (x - SN_X0)) * 2];
    uint16_t v = (p[0] << 8) | p[1];
    *r = ((v >> 11) & 0x1f) << 3;
    *g = ((v >> 5) & 0x3f) << 2;
    *b = (v & 0x1f) << 3;
}

static inline void px565(int x, int y, uint8_t *r, uint8_t *g, uint8_t *b) {
    const uint8_t *p = &frame[(y * CAM_W + x) * 2];
    uint16_t v = (p[0] << 8) | p[1];
    *r = ((v >> 11) & 0x1f) << 3;
    *g = ((v >> 5) & 0x3f) << 2;
    *b = (v & 0x1f) << 3;
}

// Model input pixel (ox, oy) of the 128x128 letterboxed image: black padding rows, else the camera pixel.
static uint32_t model_pixel(int ox, int oy) {
    if (oy < PAD_Y || oy >= PAD_Y + CAM_H) return 0;
    uint8_t r, g, b;
    px565(ox, oy - PAD_Y, &r, &g, &b);
    return ((uint32_t)r << 16) | ((uint32_t)g << 8) | b;  // 0xRRGGBB, as Edge Impulse image models expect
}

static int get_model_data(size_t offset, size_t length, float *out) {
    for (size_t i = 0; i < length; i++) {
        size_t ix = offset + i;
        out[i] = (float)model_pixel(ix % IN_W, ix / IN_W);
    }
    return 0;
}

// Largest block malloc can give right now (binary search), for checking the model arena fits.
static size_t largest_free_block() {
    size_t lo = 0, hi = 256 * 1024;
    while (hi - lo > 64) {
        size_t mid = (lo + hi) / 2;
        void *p = malloc(mid);
        if (p) { free(p); lo = mid; } else { hi = mid; }
    }
    return lo;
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
    ei_printf("uno_maestro_nano: model %s (int8), %d classes, input %dx%d\r\n",
              MODEL_RUN, EI_CLASSIFIER_LABEL_COUNT, IN_W, IN_H);
    Cam.setScratch(sn_copy, sizeof(sn_copy));
    if (!Cam.begin(QQVGA, RGB565, CAM_FPS)) {
        ei_printf("ERR: camera init failed\r\n");
        while (true) delay(1000);
    }
    if (Cam.scratchNeeded() > sizeof(sn_copy))
        ei_printf("ERR: camera row buffer needs %u bytes, shared buffer has %u\r\n", (unsigned)Cam.scratchNeeded(),
                  (unsigned)sizeof(sn_copy));
    ei_printf("camera ready (%dx%d RGB565, row buffer %u of %u bytes)\r\n", CAM_W, CAM_H,
              (unsigned)Cam.scratchNeeded(), (unsigned)sizeof(sn_copy));
    pinMode(LEDR, OUTPUT);
    pinMode(LEDG, OUTPUT);
    pinMode(LEDB, OUTPUT);
    led(false, false, false);
    ei_printf("GAME: show the pile card first; then show cards from your hand. Keys: t = new pile card, "
              "c = clear, r/y/g/b = colour named after a wild, m = LED mode, l = time each layer\r\n");
    {   // the copied region must be exactly the one sixnine::classify reads
        const sixnine::Params sp = sixnine::nano_params();
        sn_region_ok = (int)floor(CAM_W * sp.x0 + 0.5) == SN_X0 && (int)floor(CAM_H * sp.y0 + 0.5) == SN_Y0 &&
                       sixnine::region_w(CAM_W, sp) == SN_W && sixnine::region_h(CAM_H, sp) == SN_H;
        if (!sn_region_ok) ei_printf("ERR: 6/9 region differs from SN_X0/SN_Y0/SN_W/SN_H; 6/9 check off\r\n");
    }
    ei_printf("largest free heap block: %lu bytes (arena %d is static)\r\n",
              (unsigned long)largest_free_block(), ARENA_BYTES);
}

void loop() {
    bool dump = false, force = false;
    while (Serial.available() > 0) {
        char c = Serial.read();
        if (c == 's') { running = !running; ei_printf(running ? "started\r\n" : "stopped\r\n"); }
        if (c == 'p') dump = true;
        if (c == 'f') force = true;
        if (c == 'l') { force = true; layers_next = true; }
        if (c == 't') { set_pile_next = true; ei_printf("GAME: the next card shown becomes the pile card\r\n"); }
        if (c == 'm') {
            led_card_colour = !led_card_colour;
            ei_printf("LED: %s\r\n", led_card_colour ? "card colour (red / yellow / green / blue, white = wild)"
                                                       : "play verdict (green yes, red no, yellow maybe, blue pile)");
        }
        if (c == 'c') { pile_set = false; set_pile_next = true; led(false, false, false); ei_printf("GAME: cleared\r\n"); }
        const char *named = strchr("rygb", c);
        if (named && c) {
            wild_colour = (int8_t)(named - "rygb");
            ei_printf("GAME: colour named after the wild: %s\r\n", uno_rules::COLOUR_NAMES[wild_colour]);
        }
    }
    if (!running) { delay(100); return; }

    uint32_t t_start = millis();
    uint32_t t_cap = millis();
    Cam.readFrame(frame);
    t_cap = millis() - t_cap;
    if (dump) print_frame_hex();

    // Colour and presence first: run_classifier overwrites the frame (it lives inside the tensor arena).
    uint32_t t_col = millis();
    nano_colour::Debug dbg;
    nano_colour::Colour colour = nano_colour::classify(px565, CAM_W, CAM_H, nano_colour::Params(), &dbg);
    uint32_t gate_adj = 0, gate_edges = 0;
    bool present = nano_colour::card_present(px565, CAM_W, CAM_H, nano_colour::PresenceParams(), &gate_adj, &gate_edges);
    t_col = millis() - t_col;

    if (!present && !force) {   // no card in the centre: skip the network (saves ~1.2 s)
        if (pile_set && !led_card_colour) led(false, false, true); else led(false, false, false);
        ei_printf("CARD: none | gate adj %lu/100 edges %lu/260 | ms cap %lu col+gate %lu total %lu\r\n",
                  (unsigned long)gate_adj, (unsigned long)gate_edges, (unsigned long)t_cap, (unsigned long)t_col,
                  (unsigned long)(millis() - t_start));
        return;
    }

    keep_sn_region();           // the 6/9 check may need it after the network (under 1 ms)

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
    if (layers_next) {          // per-layer time of this inference (tools/model_profile.py --timing)
        uint32_t sum = 0;
        for (uint32_t i = 0; i < uno_layer_count && i < 64; i++) {
            ei_printf("LAYER %lu %lu\r\n", (unsigned long)i, (unsigned long)uno_layer_us[i]);
            sum += uno_layer_us[i];
        }
        ei_printf("LAYERS total %lu us (nn %d ms)\r\n", (unsigned long)sum, result.timing.classification);
        layers_next = false;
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

    const bool six_nine = !strcmp(symbol, "six_nine");
    // 6 or 9, from the bar under the number: only when the network says six_nine (its scratch is free again now)
    uint32_t t_sn = 0;
    const char *sn_why = "";
    sixnine::Result sn = sixnine::UNSURE;
    if (six_nine && sn_region_ok) {
        t_sn = millis();
        sn = sixnine::classify(px565_sn, CAM_W, CAM_H, sixnine::nano_params(), arena + SN_OFFSET, SN_SCRATCH, &sn_why);
        t_sn = millis() - t_sn;
    }
    if (six_nine && sn != sixnine::UNSURE) symbol = sixnine::RESULT_NAMES[sn];   // "six" or "nine"
    const char *colour_name = is_black_card(symbol) ? "wild" : nano_colour::NAMES[colour];
    const char *shown = strcmp(symbol, "six_nine") ? symbol : "6/9";
    if (!strcmp(symbol, "no_card")) {
        ei_printf("CARD: none (model)");
    } else if (conf < MIN_CONFIDENCE) {
        ei_printf("CARD: uncertain");
    } else if (!is_black_card(symbol) && colour == nano_colour::BLACK) {
        ei_printf("CARD: %s (colour unclear)", shown);
    } else {
        ei_printf("CARD: %s %s", colour_name, shown);
    }
    ei_printf(" | symbol %s ", six_nine ? "six_nine" : symbol);
    ei_printf_float(conf);
    ei_printf(" | colour %s | gate adj %lu edges %lu", nano_colour::NAMES[colour], (unsigned long)gate_adj,
              (unsigned long)gate_edges);
    if (six_nine) ei_printf(" | 6/9 check %s (%s)", sixnine::RESULT_NAMES[sn], sn_why);
    ei_printf(" | top3");
    for (int k = 0; k < 3; k++) {
        ei_printf(" %s ", result.classification[top[k]].label);
        ei_printf_float(result.classification[top[k]].value);
    }
    ei_printf(" | ms cap %lu col+gate %lu", (unsigned long)t_cap, (unsigned long)t_col);
    if (six_nine) ei_printf(" 6/9 %lu", (unsigned long)t_sn);
    ei_printf(" dsp %d nn %d total %lu\r\n", result.timing.dsp, result.timing.classification,
              (unsigned long)(millis() - t_start));

    // Game: only confident readings with a known colour (or a wild card) count.
    bool wild = is_black_card(symbol);
    if (strcmp(symbol, "no_card") && conf >= MIN_CONFIDENCE && (wild || colour != nano_colour::BLACK)) {
        uno_rules::Card card;
        card.wild = wild;
        card.colour = wild ? uno_rules::NONE : (int8_t)colour;
        strncpy(card.symbol, symbol, sizeof(card.symbol) - 1);
        game_step(card);
        if (led_card_colour) {   // red, yellow (red + green), green, blue; white for a wild card
            if (wild) led(true, true, true);
            else led(colour == nano_colour::RED || colour == nano_colour::YELLOW,
                     colour == nano_colour::YELLOW || colour == nano_colour::GREEN, colour == nano_colour::BLUE);
        }
    }
}
