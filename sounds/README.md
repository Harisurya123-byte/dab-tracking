# Sounds

On every counted dab, the tracker plays the next sound file in this
folder, in filename order, looping back to the first file at the end.

Drop your own files in here to use them, for example:

```
huss1.wav
huss2.wav
huss3.mp3
```

Supported extensions: `.wav`, `.mp3`, `.aiff`, `.aif`, `.ogg`
(playback is best-effort and depends on your platform's player;
on Windows only `.wav` is played).

The `pop*.wav` files included here are simple synthetic pops generated
with Python's standard-library `wave` module (see `generate_sounds.py`
in this folder) - they are placeholders, not recordings. Delete them if
you only want your own sounds.
