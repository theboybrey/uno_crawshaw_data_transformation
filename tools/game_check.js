// game_check.js - checks webapp/game.js against the UNO rules it implements. Run: node tools/game_check.js
'use strict';
const assert = require('assert');
const G = require('../webapp/game.js');

const c = (symbol, colour) => ({ symbol, colour: colour || null, wild: !colour });
let n = 0;
function t(name, fn) { fn(); n++; console.log('ok  ' + name); }

t('start: number card, seat 0 first, 7 cards each', () => {
  const s = G.start(G.create(4), c('five', 'red'));
  assert.strictEqual(s.turn, 0); assert.deepStrictEqual(s.hands, [7, 7, 7, 7]); assert.strictEqual(s.colour, 'red');
});
t('start: Wild +4 is put back', () => {
  const s = G.start(G.create(4), c('plus_four'));
  assert.strictEqual(s.phase, 'start'); assert.strictEqual(s.pile, null);
});
t('start: skip skips seat 0', () => assert.strictEqual(G.start(G.create(4), c('skip', 'red')).turn, 1));
t('start: reverse, dealer first, direction flips', () => {
  const s = G.start(G.create(4), c('reverse', 'red'));
  assert.strictEqual(s.turn, 3); assert.strictEqual(s.dir, -1);
  assert.strictEqual(G.play(s, c('reverse', 'red')).turn, 0);
});
t('start: +2, seat 0 draws 2 and misses the turn', () => {
  const s = G.takePenalty(G.start(G.create(3), c('plus_two', 'blue')));
  assert.deepStrictEqual(s.hands, [9, 7, 7]); assert.strictEqual(s.turn, 1);
});
t('start: wild, seat 0 names the colour', () => {
  let s = G.start(G.create(3), c('wild_pick'));
  assert.strictEqual(s.needColour, 0); assert.strictEqual(G.legal(s, c('one', 'red')).ok, false);
  s = G.nameColour(s, 'green');
  assert.ok(G.legal(s, c('one', 'green')).ok); assert.ok(!G.legal(s, c('one', 'red')).ok);
});
t('matching: colour, symbol, wild; no match', () => {
  const s = G.start(G.create(2), c('five', 'red'));
  assert.ok(G.legal(s, c('two', 'red')).ok); assert.ok(G.legal(s, c('five', 'blue')).ok);
  assert.ok(G.legal(s, c('wild_pick')).ok); assert.ok(!G.legal(s, c('two', 'blue')).ok);
});
t('turn order and card counts', () => {
  let s = G.start(G.create(3), c('five', 'red'));
  s = G.play(s, c('two', 'red')); assert.strictEqual(s.turn, 1); assert.deepStrictEqual(s.hands, [6, 7, 7]);
  s = G.play(s, c('two', 'blue')); s = G.play(s, c('three', 'blue')); assert.strictEqual(s.turn, 0);
});
t('skip with 4 players jumps one seat', () => {
  const s = G.play(G.start(G.create(4), c('five', 'red')), c('skip', 'red'));
  assert.strictEqual(s.turn, 2);
});
t('skip with 2 players: same player again', () => {
  const s = G.play(G.start(G.create(2), c('five', 'red')), c('skip', 'red'));
  assert.strictEqual(s.turn, 0);
});
t('reverse with 3 players changes direction', () => {
  let s = G.start(G.create(3), c('five', 'red'));
  s = G.play(s, c('two', 'red'));                  // seat 1
  s = G.play(s, c('reverse', 'red'));              // seat 1 reverses -> seat 0
  assert.strictEqual(s.turn, 0); assert.strictEqual(s.dir, -1);
  s = G.play(s, c('reverse', 'red')); assert.strictEqual(s.turn, 1);
});
t('reverse with 2 players acts as skip', () => {
  const s = G.play(G.start(G.create(2), c('five', 'red')), c('reverse', 'red'));
  assert.strictEqual(s.turn, 0);
});
t('+2: next player cannot play, draws 2 and is skipped', () => {
  let s = G.play(G.start(G.create(3), c('five', 'red')), c('plus_two', 'red'));
  assert.strictEqual(s.turn, 1); assert.ok(!G.legal(s, c('two', 'red')).ok); assert.ok(!G.legal(s, c('plus_two', 'blue')).ok);
  s = G.takePenalty(s); assert.deepStrictEqual(s.hands, [6, 9, 7]); assert.strictEqual(s.turn, 2);
});
t('house rule stacking: +2 on +2, then +4', () => {
  let s = G.start(G.create(3, { stack: true }), c('five', 'red'));
  s = G.play(s, c('plus_two', 'red'));
  assert.ok(G.legal(s, c('plus_two', 'blue')).ok); assert.ok(!G.legal(s, c('plus_one', 'blue')).ok);
  s = G.play(s, c('plus_two', 'blue')); assert.strictEqual(s.pending.draw, 4); assert.strictEqual(s.turn, 2);
  s = G.play(s, c('plus_four')); s = G.nameColour(s, 'green');
  assert.strictEqual(s.pending.draw, 8); assert.strictEqual(s.turn, 0);
  s = G.takePenalty(s); assert.deepStrictEqual(s.hands, [14, 6, 6]);
});
t('Wild +4: warning, colour named, next player draws 4', () => {
  let s = G.start(G.create(3), c('five', 'red'));
  assert.ok(G.legal(s, c('plus_four')).warn.includes('no red card'));
  s = G.nameColour(G.play(s, c('plus_four')), 'blue');
  assert.strictEqual(s.turn, 1); assert.deepStrictEqual(s.pending.challenge, { from: 0, colour: 'red' });
  s = G.takePenalty(s); assert.deepStrictEqual(s.hands, [6, 11, 7]); assert.strictEqual(s.turn, 2); assert.strictEqual(s.colour, 'blue');
});
t('Wild +4 challenge won: player who played it draws 4, challenger plays', () => {
  let s = G.nameColour(G.play(G.start(G.create(3), c('five', 'red')), c('plus_four')), 'blue');
  s = G.challenge(s, true); assert.deepStrictEqual(s.hands, [10, 7, 7]); assert.strictEqual(s.turn, 1);
  assert.ok(G.legal(s, c('one', 'blue')).ok);
});
t('Wild +4 challenge lost: challenger draws 6 and is skipped', () => {
  let s = G.nameColour(G.play(G.start(G.create(3), c('five', 'red')), c('plus_four')), 'blue');
  s = G.challenge(s, false); assert.deepStrictEqual(s.hands, [6, 13, 7]); assert.strictEqual(s.turn, 2);
});
t('draw then pass', () => {
  let s = G.draw(G.start(G.create(3), c('five', 'red')));
  assert.strictEqual(s.hands[0], 8); assert.ok(G.legal(s, c('one', 'red')).warn);
  s = G.pass(s); assert.strictEqual(s.turn, 1); assert.strictEqual(s.drew, false);
});
t('shuffle hands deals all cards out from the next player', () => {
  let s = G.start(G.create(3), c('five', 'red'));
  s = G.adjust(s, 2, 3);                          // hands 7 7 10
  s = G.play(s, c('shuffle_hands'));              // 6 + 7 + 10 = 23 cards
  assert.deepStrictEqual(s.hands, [7, 8, 8]); assert.strictEqual(s.needColour, 0); assert.strictEqual(s.turn, 1);
});
t('UNO: one card left, forgot -> draws 2', () => {
  let s = G.start(G.create(2), c('five', 'red'));
  s = G.adjust(s, 0, -5); s = G.play(s, c('one', 'red'));
  assert.strictEqual(s.unoCheck, 0); s = G.uno(s, false); assert.strictEqual(s.hands[0], 3);
});
t('last card wins; +2 as last card still makes the next player draw (message)', () => {
  let s = G.start(G.create(2), c('five', 'red'));
  s = G.adjust(s, 0, -6); s = G.play(s, c('plus_two', 'red'));
  assert.strictEqual(s.phase, 'over'); assert.strictEqual(s.winner, 0); assert.ok(s.msg.includes('still draws 2'));
});
t('states are not changed in place (undo)', () => {
  const a = G.start(G.create(3), c('five', 'red')), h = a.hands.slice();
  G.play(a, c('one', 'red')); assert.deepStrictEqual(a.hands, h); assert.strictEqual(a.turn, 0);
});
console.log(n + ' checks passed');
