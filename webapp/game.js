// game.js - UNO table state for the phone app: players, turn order, direction, action-card effects, draw
// penalties, the Wild +4 challenge, drawing and passing, UNO calls and the end of the round.
//
// Official UNO rules unless a house rule is switched on (rules.stack, rules.drawUntil). Every function takes a
// state and returns a new one; nothing is changed in place, so the page can undo by keeping old states.
// Seats are 0..n-1 in clockwise order. The dealer is the last seat, so seat 0 plays first.
//
// Cards are {symbol, colour, wild}: symbol is a model label, colour is red/yellow/green/blue (null for wilds).
// plus_one and wild_plus_two come from the second deck (UNO Go!); they are treated by analogy with +2:
// the next player draws 1 (or 2) and misses their turn.
(function (root) {
  'use strict';

  var EFFECT = {
    skip: { skip: true },
    reverse: { reverse: true },
    plus_one: { draw: 1 },
    plus_two: { draw: 2 },
    plus_four: { draw: 4, wild: true, challenge: true },
    wild_plus_two: { draw: 2, wild: true },
    shuffle_hands: { shuffle: true, wild: true },
    wild_pick: { wild: true }
  };
  var POINTS = 'numbers count their value; +1, +2, Skip and Reverse count 20; wild cards count 50';

  function eff(card) { return EFFECT[card.symbol] || {}; }
  function clone(s) {
    var c = {};
    for (var k in s) c[k] = s[k];
    c.hands = s.hands.slice();
    c.names = s.names.slice();
    c.pending = s.pending ? Object.assign({}, s.pending) : null;
    return c;
  }
  function nextSeat(s, from, steps) {
    var n = s.n, i = (from + s.dir * (steps == null ? 1 : steps)) % n;
    return (i + n) % n;
  }

  function create(n, rules) {
    n = Math.max(2, Math.min(10, n | 0));
    var names = [], hands = [];
    for (var i = 0; i < n; i++) { names.push('Player ' + (i + 1)); hands.push(7); }
    return {
      n: n, names: names, hands: hands, turn: 0, dir: 1, pile: null, colour: null,
      needColour: null,   // seat that must name a colour for the wild on the pile
      pending: null,      // {draw, top, from, challenge:{from, colour}} waiting for the player whose turn it is
      drew: false,        // the player whose turn it is has drawn this turn
      unoCheck: null,     // seat that just went down to one card
      winner: null, phase: 'start',
      rules: { stack: !!(rules && rules.stack), drawUntil: !!(rules && rules.drawUntil) },
      msg: 'Deal 7 cards each, then turn over the top card of the deck and show it.'
    };
  }

  // The first card turned over from the deck.
  function start(s0, card) {
    var s = clone(s0), e = eff(card), first = 0;
    if (card.symbol === 'plus_four' || card.symbol === 'wild_plus_two') {
      s.msg = 'A ' + (card.symbol === 'plus_four' ? 'Wild +4' : 'Wild +2') +
              " can't start the game: put it back in the deck, shuffle, and turn over another card.";
      return s;
    }
    s.pile = card; s.colour = card.wild ? null : card.colour; s.phase = 'play'; s.dir = 1;
    s.turn = first; s.pending = null; s.drew = false; s.needColour = null; s.unoCheck = null;
    if (e.wild) {
      s.needColour = first;
      s.msg = s.names[first] + ' picks the colour, then plays.';
    } else if (e.skip) {
      s.turn = nextSeat(s, first);
      s.msg = s.names[first] + ' is skipped. ' + s.names[s.turn] + ' starts.';
    } else if (e.reverse) {
      s.dir = -1; s.turn = s.n - 1;
      s.msg = 'Reverse: the dealer (' + s.names[s.turn] + ') starts and play goes the other way.';
    } else if (e.draw) {
      s.pending = { draw: e.draw, top: e.draw, from: null, challenge: null };
      s.msg = s.names[first] + ' draws ' + e.draw + ' and misses their turn.';
    } else {
      s.msg = s.names[first] + ' starts.';
    }
    return s;
  }

  // Can the player whose turn it is put this card on the pile? {ok, why, warn}
  function legal(s, card) {
    if (s.phase !== 'play') return { ok: false, why: s.phase === 'over' ? 'the round is over' : 'turn over the first card first' };
    if (s.needColour != null) return { ok: false, why: 'the colour for the wild has not been picked yet' };
    var e = eff(card);
    if (s.pending) {
      if (s.rules.stack && e.draw && e.draw >= s.pending.top)
        return { ok: true, why: 'stacking: the next player then draws ' + (s.pending.draw + e.draw) };
      return { ok: false, why: 'you must draw ' + s.pending.draw + ' and miss this turn' +
               (s.rules.stack ? ' (or stack a +' + s.pending.top + ' or bigger)' : '') };
    }
    var res;
    if (card.symbol === 'plus_four') res = { ok: true, why: 'a Wild +4 can go on any card' };
    else if (card.wild) res = { ok: true, why: 'wild card, always playable' };
    else if (card.colour && card.colour === s.colour) res = { ok: true, why: 'same colour' };
    else if (!s.pile.wild && card.symbol === s.pile.symbol) res = { ok: true, why: 'same symbol' };
    else res = { ok: false, why: s.pile.wild ? 'the colour called is ' + s.colour : 'different colour and symbol' };
    if (res.ok && card.symbol === 'plus_four')
      res.warn = 'Only allowed if you have no ' + s.colour + ' card in your hand. The next player can challenge it.';
    if (res.ok && s.drew) res.warn = 'After drawing you may only play the card you just drew.';
    return res;
  }

  // The player whose turn it is plays this card (call legal() first).
  function play(s0, card) {
    var s = clone(s0), e = eff(card), me = s.turn, who = s.names[me], prev = s.colour;
    var stacked = !!s.pending;
    s.hands[me] = Math.max(0, s.hands[me] - 1);
    s.pile = card; s.colour = card.wild ? null : card.colour;
    s.drew = false; s.unoCheck = null;
    var msg = [];

    if (s.hands[me] === 0) {
      s.phase = 'over'; s.winner = me; s.needColour = null;
      msg.push(who + ' played their last card and wins the round!');
      if (e.draw) msg.push(s.names[nextSeat(s, me)] + ' still draws ' + (stacked ? s.pending.draw + e.draw : e.draw) + ' (it counts for the score).');
      msg.push('Score: ' + who + ' gets the points of every card left in the other hands (' + POINTS + ').');
      s.pending = null; s.msg = msg.join(' ');
      return s;
    }
    if (s.hands[me] === 1) { s.unoCheck = me; }

    if (e.reverse) {
      s.dir = -s.dir;
      if (s.n === 2) { s.turn = me; msg.push('Reverse with 2 players works as a skip: ' + who + ' goes again.'); }
      else { s.turn = nextSeat(s, me); msg.push('Reverse: play now goes the other way. ' + s.names[s.turn] + "'s turn."); }
    } else if (e.skip) {
      var skipped = nextSeat(s, me);
      s.turn = nextSeat(s, me, 2);
      msg.push(s.names[skipped] + ' is skipped. ' + s.names[s.turn] + "'s turn.");
    } else if (e.draw) {
      s.turn = nextSeat(s, me);
      if (stacked) { s.pending.draw += e.draw; s.pending.top = e.draw; s.pending.from = me; s.pending.challenge = null; }
      else s.pending = { draw: e.draw, top: e.draw, from: me,
                         challenge: e.challenge ? { from: me, colour: prev } : null };
      msg.push(s.names[s.turn] + ' must draw ' + s.pending.draw + ' and miss their turn' +
               (s.pending.challenge ? ', or challenge the Wild +4' : '') + '.');
    } else if (e.shuffle) {
      var total = 0, i;
      for (i = 0; i < s.n; i++) { total += s.hands[i]; s.hands[i] = 0; }
      for (i = 0; i < total; i++) s.hands[nextSeat(s, me, i + 1)] += 1;
      s.turn = nextSeat(s, me);
      msg.push(who + ' collects every hand, shuffles them, and deals them out starting with ' + s.names[s.turn] + '.');
    } else {
      s.turn = nextSeat(s, me);
      msg.push(s.names[s.turn] + "'s turn.");
    }
    if (e.wild) { s.needColour = me; msg.unshift(who + ' picks the colour.'); }
    if (s.unoCheck != null) msg.push(who + ' has one card left: did they say "UNO"?');
    s.msg = msg.join(' ');
    return s;
  }

  function nameColour(s0, colour) {
    var s = clone(s0);
    s.colour = colour; s.needColour = null;
    s.msg = 'The colour is ' + colour + '. ' + s.names[s.turn] + (s.pending ? ' must draw ' + s.pending.draw + '.' : "'s turn.");
    return s;
  }

  // The player whose turn it is draws one card because they cannot (or do not want to) play.
  function draw(s0) {
    var s = clone(s0), who = s.names[s.turn];
    s.hands[s.turn] += 1; s.drew = true; s.unoCheck = null;
    s.msg = s.rules.drawUntil
      ? who + ' drew a card. Show it: if it can be played, play it; if not, draw again.'
      : who + ' drew a card. Show it: if it can be played they may play it now, otherwise they pass.';
    return s;
  }

  function pass(s0) {
    var s = clone(s0), who = s.names[s.turn];
    s.turn = nextSeat(s, s.turn); s.drew = false; s.unoCheck = null;
    s.msg = who + ' passes. ' + s.names[s.turn] + "'s turn.";
    return s;
  }

  // The player whose turn it is takes the draw penalty and misses the turn.
  function takePenalty(s0) {
    var s = clone(s0), me = s.turn, k = s.pending.draw;
    s.hands[me] += k; s.pending = null; s.drew = false; s.unoCheck = null;
    s.turn = nextSeat(s, me);
    s.msg = s.names[me] + ' drew ' + k + ' and misses the turn. ' + s.names[s.turn] + "'s turn.";
    return s;
  }

  // Wild +4 challenge. guilty: the player who played it had a card of the colour that was on the pile.
  function challenge(s0, guilty) {
    var s = clone(s0), me = s.turn, c = s.pending.challenge;
    s.pending = null; s.unoCheck = null;
    if (guilty) {
      s.hands[c.from] += 4;
      s.msg = 'Challenge won: ' + s.names[c.from] + ' had a ' + c.colour + ' card and draws the 4. ' +
              s.names[me] + ' plays as normal.';
    } else {
      s.hands[me] += 6; s.turn = nextSeat(s, me);
      s.msg = 'Challenge lost: the +4 was fair. ' + s.names[me] + ' draws 6 and misses the turn. ' +
              s.names[s.turn] + "'s turn.";
    }
    return s;
  }

  // said: the player with one card said "UNO" in time. If not, they draw 2.
  function uno(s0, said) {
    var s = clone(s0), p = s.unoCheck;
    s.unoCheck = null;
    if (!said && p != null) { s.hands[p] += 2; s.msg = s.names[p] + ' forgot to say "UNO" and draws 2.'; }
    return s;
  }

  function adjust(s0, seat, delta) {
    var s = clone(s0);
    s.hands[seat] = Math.max(0, s.hands[seat] + delta);
    return s;
  }

  function rename(s0, seat, name) {
    var s = clone(s0);
    if (name) s.names[seat] = String(name).slice(0, 20);
    return s;
  }

  var Game = { EFFECT: EFFECT, create: create, start: start, legal: legal, play: play, nameColour: nameColour,
               draw: draw, pass: pass, takePenalty: takePenalty, challenge: challenge, uno: uno,
               adjust: adjust, rename: rename, nextSeat: nextSeat };
  root.Game = Game;
  if (typeof module !== 'undefined') module.exports = Game;
})(typeof window !== 'undefined' ? window : globalThis);
