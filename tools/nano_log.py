#!/usr/bin/env python3
"""
Log the Nano's serial output with timestamps (for board test sessions).

  python tools/nano_log.py <seconds> [out.log] [port]

Writes every line with the time since start; prints CARD / PILE / PLAY lines as they arrive.
Close any other serial monitor first (only one program can hold the port).
"""
import os
import select
import sys
import termios
import time

secs = float(sys.argv[1])
out = sys.argv[2] if len(sys.argv) > 2 else time.strftime("reports/board_session_%Y%m%d_%H%M%S.log")
port = sys.argv[3] if len(sys.argv) > 3 else "/dev/cu.usbmodem11101"
fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
a = termios.tcgetattr(fd)
a[4] = a[5] = termios.B115200
a[3] &= ~(termios.ICANON | termios.ECHO)
termios.tcsetattr(fd, termios.TCSANOW, a)
t0, buf = time.time(), b""
with open(out, "w") as f:
    while time.time() - t0 < secs:
        r, _, _ = select.select([fd], [], [], 0.5)
        if not r:
            continue
        try:
            buf += os.read(fd, 4096)
        except BlockingIOError:
            continue
        *lines, buf = buf.split(b"\n")
        for line in lines:
            s = f"{time.time() - t0:7.1f}s {line.decode(errors='replace').rstrip()}"
            f.write(s + "\n")
            f.flush()
            if line.startswith((b"CARD", b"PILE", b"PLAY", b"GAME")):
                print(s, flush=True)
os.close(fd)
print("log:", out)
