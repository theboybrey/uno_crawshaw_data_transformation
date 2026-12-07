#!/usr/bin/env python3
"""
Live accuracy on the board, as planned in the proposal: 20 tries per lighting setup, goal 80% or more in
normal light.

  python tools/live_trial.py <lighting> [tries] [port]       e.g.  python tools/live_trial.py normal
  python tools/live_trial.py summary                          table of every session so far

For each try: hold a card in front of the Nano camera (15-20 cm, still) until the board prints a CARD line,
then type what the card really is and press Enter, e.g.  red 7,  blue skip,  green +2,  yellow reverse,
wild,  wild +4,  red 6.  Type  none  if no card was shown (an empty-table try), or  skip  to redo a try.
The board's latest reading from the last 10 seconds is compared with what you typed.

Scoring: a try is right if both symbol and colour are right (only the symbol for wild cards). If the board says
"6/9" for a 6 or a 9, the try counts as right in the "6/9 counts" column (as the test set was scored) and
wrong in the strict column. Close any other serial monitor first. Results: reports/live_trials.jsonl.
"""
import json
import os
import re
import select
import sys
import termios
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "live_trials.jsonl"
COLOURS = ("red", "yellow", "green", "blue")
SYMBOLS = {  # what you may type -> model symbol
    "0": "zero", "zero": "zero", "1": "one", "one": "one", "2": "two", "two": "two", "3": "three", "three": "three",
    "4": "four", "four": "four", "5": "five", "five": "five", "6": "six", "six": "six", "7": "seven",
    "seven": "seven", "8": "eight", "eight": "eight", "9": "nine", "nine": "nine", "+1": "plus_one",
    "+2": "plus_two", "draw2": "plus_two", "skip": "skip", "reverse": "reverse", "wild": "wild_pick",
    "+4": "plus_four", "wild+4": "plus_four", "wild+2": "wild_plus_two", "shuffle": "shuffle_hands",
    "wildshuffle": "shuffle_hands",
}
WILDS = {"wild_pick", "plus_four", "wild_plus_two", "shuffle_hands"}


def parse_truth(text):
    t = text.lower().strip()
    if t in ("none", "nothing", "empty"):
        return {"symbol": "none", "colour": None}
    words = t.split()
    colour = next((w for w in words if w in COLOURS), None)
    rest = "".join(w for w in words if w not in COLOURS)
    sym = SYMBOLS.get(rest)
    if sym is None:
        return None
    if sym in WILDS:
        colour = None
    elif colour is None:
        return None
    return {"symbol": sym, "colour": colour}


def parse_board(line):
    """CARD line -> {symbol, colour} or {symbol: none}; None for 'uncertain'."""
    m = re.match(r"CARD: (.*?)( \||$)", line)
    if not m:
        return None
    body = m.group(1).strip()
    if body.startswith("none"):
        return {"symbol": "none", "colour": None}
    if body.startswith("uncertain"):
        return {"symbol": "uncertain", "colour": None}
    words = body.replace("(colour unclear)", "").split()
    if words and words[0] == "wild":
        return {"symbol": words[1] if len(words) > 1 else "?", "colour": None}
    if len(words) >= 2 and words[0] in COLOURS:
        return {"symbol": words[1], "colour": words[0]}
    return {"symbol": words[0] if words else "?", "colour": None}   # colour unclear


def score(truth, board):
    if board is None:
        return False, False
    if truth["symbol"] == "none":
        ok = board["symbol"] == "none"
        return ok, ok
    if board["symbol"] in ("none", "uncertain"):
        return False, False
    colour_ok = truth["symbol"] in WILDS or board["colour"] == truth["colour"]
    strict = colour_ok and board["symbol"] == truth["symbol"]
    lenient = colour_ok and (board["symbol"] == truth["symbol"] or
                             (board["symbol"] == "6/9" and truth["symbol"] in ("six", "nine")))
    return strict, lenient


def summary():
    rows = [json.loads(l) for l in OUT.read_text().splitlines()] if OUT.exists() else []
    if not rows:
        print("no live trials yet")
        return
    print(f"{'lighting':10} {'tries':>5} {'strict':>9} {'6/9 counts':>11}")
    for light in sorted({r["lighting"] for r in rows}):
        rs = [r for r in rows if r["lighting"] == light]
        s, l = sum(r["strict"] for r in rs), sum(r["lenient"] for r in rs)
        print(f"{light:10} {len(rs):5} {s:4}/{len(rs)} {100 * s / len(rs):3.0f}% {l:4}/{len(rs)} {100 * l / len(rs):3.0f}%")


def main():
    if sys.argv[1] == "summary":
        return summary()
    lighting = sys.argv[1]
    tries = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    port = sys.argv[3] if len(sys.argv) > 3 else "/dev/cu.usbmodem11101"
    fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    a = termios.tcgetattr(fd)
    a[4] = a[5] = termios.B115200
    a[3] &= ~(termios.ICANON | termios.ECHO)
    termios.tcsetattr(fd, termios.TCSANOW, a)
    latest = {"line": None, "t": 0.0}
    stop = threading.Event()

    def reader():
        buf = b""
        while not stop.is_set():
            r, _, _ = select.select([fd], [], [], 0.3)
            if not r:
                continue
            try:
                buf += os.read(fd, 4096)
            except BlockingIOError:
                continue
            *lines, buf = buf.split(b"\n")
            for raw in lines:
                line = raw.decode(errors="replace").strip()
                if line.startswith("CARD:"):
                    latest["line"], latest["t"] = line, time.time()
                    print("   board:", line.split(" | ")[0], flush=True)

    threading.Thread(target=reader, daemon=True).start()
    print(__doc__.split("For each try:")[1].split("Scoring:")[0])
    done = 0
    with open(OUT, "a") as f:
        while done < tries:
            text = input(f"[{lighting} {done + 1}/{tries}] what is the card? ").strip()
            if text.lower() == "skip":
                continue
            truth = parse_truth(text)
            if truth is None:
                print("   did not understand that; try e.g. 'red 7', 'blue skip', 'wild +4' or 'none'")
                continue
            line = latest["line"] if time.time() - latest["t"] < 10 else None
            if line is None:
                print("   no CARD line from the board in the last 10 s; hold the card still and try again")
                continue
            board = parse_board(line)
            strict, lenient = score(truth, board)
            print("   ->", "RIGHT" if strict else ("right (6/9)" if lenient else "WRONG"))
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "lighting": lighting, "truth": truth,
                                "board": board, "line": line, "strict": strict, "lenient": lenient}) + "\n")
            f.flush()
            done += 1
    stop.set()
    os.close(fd)
    summary()


if __name__ == "__main__":
    main()
