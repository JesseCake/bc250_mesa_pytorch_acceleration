#!/usr/bin/env python3
# Log GPU sclk (MHz), power (W) and edge temperature (C) from amdgpu hwmon.
# Usage: gpu_sample.py <duration_s> [interval_s]   -> lines of "t_ms mhz watts temp"
import sys, time, glob
h = glob.glob("/sys/class/drm/card0/device/hwmon/hwmon*")[0]
dur = float(sys.argv[1]); iv = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01
def rd(n):
    with open(f"{h}/{n}") as f: return int(f.read())
t0 = time.monotonic(); out = sys.stdout
while (t := time.monotonic() - t0) < dur:
    out.write(f"{t*1000:.0f} {rd('freq1_input')//1000000} {rd('power1_input')/1e6:.1f} {rd('temp1_input')//1000}\n")
    time.sleep(iv)
