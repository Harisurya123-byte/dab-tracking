"""Regenerate the synthetic pop sounds in this folder (stdlib only).

    python generate_sounds.py
"""
import math
import os
import struct
import wave

RATE = 22050

def make_pop(path, freq_start, freq_end, seconds=0.18):
    frames = int(RATE * seconds)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        for i in range(frames):
            t = i / RATE
            frac = i / frames
            freq = freq_start + (freq_end - freq_start) * frac
            envelope = (1.0 - frac) ** 2
            sample = int(12000 * envelope * math.sin(2 * math.pi * freq * t))
            w.writeframes(struct.pack("<h", sample))

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    make_pop(os.path.join(here, "pop1.wav"), 700, 180)
    make_pop(os.path.join(here, "pop2.wav"), 900, 220)
    make_pop(os.path.join(here, "pop3.wav"), 550, 150)
    print("wrote pop1.wav, pop2.wav, pop3.wav")
