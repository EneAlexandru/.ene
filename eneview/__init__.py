"""eneview: a local viewer / explorer for `.ene` files.

A Python process serves a page to the browser (`python -m eneview [paths...]`). It navigates the rows of any number of
`.ene` files, shows the segment every vector covers (frames of its version, frames on the title's axis, time), shows the
picture, plays the video or the sound of a row from the source file of its version, and compares files: side by side,
by nearest rows between files, by one query on all of them, and by structure.

Reading needs numpy and zstandard (through `ene.api`); pictures, sound and playback need `ffmpeg` on PATH. The embedding
model is never loaded unless asked for (it serves text / image / audio queries only).
"""

__version__ = "0.1.0"
