#!/usr/bin/env python3
"""
Live view of the Nano camera, to aim it before the live trials.

  python tools/nano_aim.py [port]

Opens a window showing what the board's camera sees (a new frame every few seconds; the OV7675 is slow) with a
box marking the centre the board checks for a card, and the board's latest reading underneath.
Press q in the window (or Ctrl+C here) to stop. Close it before running tools/live_trial.py.
"""
import os
import re
import select
import sys
import termios
import time

import cv2
import numpy as np

port = sys.argv[1] if len(sys.argv) > 1 else "/dev/cu.usbmodem11101"
try:
    fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
except OSError:
    sys.exit(f"cannot open {port} (is live_trial.py or a serial monitor using it?)")
a = termios.tcgetattr(fd)
a[4] = a[5] = termios.B115200
a[3] &= ~(termios.ICANON | termios.ECHO)
termios.tcsetattr(fd, termios.TCSANOW, a)
time.sleep(1)

FRAME = re.compile(rb"FRAME (\d+) (\d+) RGB565BE\r?\n(.*?)END FRAME", re.S)
win = "Nano camera - aim the card into the box (q to quit)"
cv2.namedWindow(win)
img = np.zeros((96 * 5 + 40, 128 * 5, 3), np.uint8)
cv2.putText(img, "waiting for the first frame...", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
buf, card, asked = b"", "", 0.0
try:
    while True:
        if time.time() - asked > 12:          # ask for a frame; ask again if one got lost
            os.write(fd, b"p")
            asked = time.time()
        r, _, _ = select.select([fd], [], [], 0.05)
        if r:
            try:
                buf += os.read(fd, 65536)
            except BlockingIOError:
                pass
        for line in buf.decode(errors="replace").splitlines():
            if line.startswith("CARD:"):
                card = line.split(" | ")[0]
        m = FRAME.search(buf)
        if m:
            w, h = int(m.group(1)), int(m.group(2))
            rows = [l.strip() for l in m.group(3).decode().splitlines() if l.strip()]
            try:
                v = np.frombuffer(bytes.fromhex("".join(rows[:h])), ">u2").reshape(h, w)
                rgb = np.dstack([((v >> 11) & 31) << 3, ((v >> 5) & 63) << 2, (v & 31) << 3]).astype(np.uint8)
                big = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (w * 5, h * 5), interpolation=cv2.INTER_NEAREST)
                cv2.rectangle(big, (int(w * 5 * .25), int(h * 5 * .25)), (int(w * 5 * .75), int(h * 5 * .75)), (0, 255, 255), 2)
                img = np.zeros((h * 5 + 40, w * 5, 3), np.uint8)
                img[:h * 5] = big
            except ValueError:
                pass
            buf = buf[m.end():]
            os.write(fd, b"p")                # next frame straight away
            asked = time.time()
        else:
            buf = buf[-200000:]
        show = img.copy()
        cv2.rectangle(show, (0, show.shape[0] - 40), (show.shape[1], show.shape[0]), (0, 0, 0), -1)
        cv2.putText(show, card or "board: (no reading yet)", (10, show.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2)
        cv2.imshow(win, show)
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break
except KeyboardInterrupt:
    pass
finally:
    os.close(fd)
    cv2.destroyAllWindows()
