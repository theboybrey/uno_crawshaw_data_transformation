#!/usr/bin/env python3
"""
Grab one camera frame from the Nano running firmware/uno_maestro_nano (sends 'p', decodes the RGB565 hex dump).

  python tools/nano_grab_frame.py out.png [port]

Saves out.png (4x enlarged) and out.npy (RGB, 128x96), and prints the CARD lines received meanwhile.
"""
import os
import re
import select
import sys
import termios
import time

import cv2
import numpy as np

out = sys.argv[1]
port = sys.argv[2] if len(sys.argv) > 2 else "/dev/cu.usbmodem11101"
fd = None
for _ in range(15):
    try:
        fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        break
    except OSError:
        time.sleep(1)
if fd is None:
    sys.exit(f"cannot open {port} (is a serial monitor or edge-impulse-daemon using it?)")
a = termios.tcgetattr(fd)
a[4] = a[5] = termios.B115200
a[3] &= ~(termios.ICANON | termios.ECHO)
termios.tcsetattr(fd, termios.TCSANOW, a)
time.sleep(1)
os.write(fd, b"p")
buf, t = b"", time.time()
while time.time() - t < 30:
    r, _, _ = select.select([fd], [], [], 0.5)
    if r:
        try:
            buf += os.read(fd, 65536)
        except BlockingIOError:
            pass
    if b"END FRAME" in buf and buf.split(b"END FRAME")[-1].count(b"\n") >= 2:
        break
os.close(fd)
txt = buf.decode(errors="replace")
m = re.search(r"FRAME (\d+) (\d+) RGB565BE\r?\n(.*?)END FRAME", txt, re.S)
if not m:
    sys.exit("no frame received")
w, h = int(m.group(1)), int(m.group(2))
rows = [line.strip() for line in m.group(3).splitlines() if line.strip()]
v = np.frombuffer(bytes.fromhex("".join(rows[:h])), ">u2").reshape(h, w)
rgb = np.dstack([((v >> 11) & 31) << 3, ((v >> 5) & 63) << 2, (v & 31) << 3]).astype(np.uint8)
np.save(os.path.splitext(out)[0] + ".npy", rgb)
cv2.imwrite(out, cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (w * 4, h * 4), interpolation=cv2.INTER_NEAREST))
print("saved", out)
print("\n".join(line for line in txt.splitlines() if line.startswith("CARD")))
