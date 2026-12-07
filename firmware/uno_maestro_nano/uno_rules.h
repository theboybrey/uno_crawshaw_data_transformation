// uno_rules.h - "what can I play next?" for the Nano UNO card reader.
//
// Standard UNO matching: a card can go on the pile if it has the pile's colour or the pile's symbol; a black
// (wild) card can always be played. After a wild card the player names a colour: until the board is told the
// colour (serial r / y / g / b) any card is accepted.
// Model labels are used as symbols, except that six_nine is replaced by six or nine when the bar check
// (sixnine.h) can tell. 6 and 9 are different symbols. A card still marked six_nine (bar not readable) against a
// 6, 9 or six_nine of another colour gets MAYBE: it plays only if the numbers really match.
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

enum Verdict : uint8_t { NO = 0, SAME_COLOUR, SAME_SYMBOL, WILD_CARD, ANY_AFTER_WILD, MAYBE_SIX_NINE };
static const char *const VERDICT_TEXT[] = {"NO - different colour and symbol", "YES - same colour",
                                          "YES - same symbol", "YES - wild card, always playable",
                                          "YES - pile is a wild with no colour named yet",
                                          "MAYBE - 6 or 9 not readable: plays only if the numbers match"};

static inline bool is_six_or_nine(const char *s) {
    return !strcmp(s, "six") || !strcmp(s, "nine") || !strcmp(s, "six_nine");
}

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
    if (is_six_or_nine(card.symbol) && is_six_or_nine(pile.symbol) &&
        (!strcmp(card.symbol, "six_nine") || !strcmp(pile.symbol, "six_nine")))
        return MAYBE_SIX_NINE;
    if (!strcmp(card.symbol, pile.symbol)) return SAME_SYMBOL;
    return NO;
}

}  // namespace uno_rules
