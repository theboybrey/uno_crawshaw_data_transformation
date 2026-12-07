// uno_rules.h - "what can I play next?" for the Nano UNO card reader.
//
// Standard UNO matching: a card can go on the pile if it has the pile's colour or the pile's symbol; a black
// (wild) card can always be played. After a wild card the player names a colour: until the board is told the
// colour (serial r / y / g / b) any card is accepted.
// Model labels are used as symbols. six_nine stands for both 6 and 9 (the model does not separate them), so
// "same symbol" between two six_nine cards may be a 6 on a 9: the firmware says so.
#pragma once
#include <stdint.h>
#include <string.h>

namespace uno_rules {

enum Colour : int8_t { NONE = -1, RED = 0, YELLOW = 1, GREEN = 2, BLUE = 3 };   // same order as nano_colour
static const char *const COLOUR_NAMES[] = {"red", "yellow", "green", "blue"};

struct Card {
    bool wild = false;          // black card: plus_four, shuffle_hands, wild_pick, wild_plus_two
    int8_t colour = NONE;       // RED..BLUE for coloured cards
    char symbol[20] = {0};      // model label
};

enum Verdict : uint8_t { NO = 0, SAME_COLOUR, SAME_SYMBOL, WILD_CARD, ANY_AFTER_WILD };
static const char *const VERDICT_TEXT[] = {"NO - different colour and symbol", "YES - same colour",
                                          "YES - same symbol", "YES - wild card, always playable",
                                          "YES - pile is a wild with no colour named yet"};

static inline bool is_wild_label(const char *label) {
    return !strcmp(label, "plus_four") || !strcmp(label, "shuffle_hands") || !strcmp(label, "wild_pick") ||
           !strcmp(label, "wild_plus_two");
}

// pile_colour: for a wild pile, the colour the player named (NONE if not named yet); ignored otherwise.
static inline Verdict can_play(const Card &pile, int8_t pile_colour, const Card &card) {
    if (card.wild) return WILD_CARD;
    if (pile.wild) {
        if (pile_colour == NONE) return ANY_AFTER_WILD;
        return card.colour == pile_colour ? SAME_COLOUR : NO;
    }
    if (card.colour != NONE && card.colour == pile.colour) return SAME_COLOUR;
    if (!strcmp(card.symbol, pile.symbol)) return SAME_SYMBOL;
    return NO;
}

}  // namespace uno_rules
