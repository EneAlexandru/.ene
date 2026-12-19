# eneview: a viewer for `.ene` files

An explorer for `.ene` files and the films they describe: walk a file row by row, see where every vector sits in time, look
at the frame it was made from, play its span of picture or sound, and compare several files side by side.

It is a local web application: a small Python server (FastAPI, already a dependency of the project) and a page in the
browser, written in plain JavaScript with no build step. Nothing new is installed; `ffmpeg` and `ffprobe` on `PATH` are
needed for pictures and playback, exactly as for building `.ene` files.

The package lives next to `ene/` and reads files through `ene.api` only; it has its own version number and its own tests.

## Running

```
uv run python -m eneview [folders and .ene files ...] [--port 8766] [--host 127.0.0.1] [--no-open] [--fresh]
```

The page opens at `http://127.0.0.1:8766/`. Folders are scanned with everything under them; the films are looked for next to
the `.ene` files. The workspace (what was added, which films were located by hand) is remembered between runs in
`%LOCALAPPDATA%/eneview/workspace.json` (`~/.cache/eneview` elsewhere, or `ENEVIEW_HOME`); `--fresh` starts from the command
line only and remembers nothing. The same folder holds the cache of pictures, waveforms and sound clips (512 MiB at most,
oldest out first) and the `.ene` files dropped into the page.

## Explorer

Three panes.

- **Left, the tree**: folder, then title, then the sections of its two parts (title part, timeline) with their row counts. A
  tick puts a title in the comparison. A badge says whether the film was found.
- **Centre**, from the top: the modality **legend** with the **Play video** button; the title's **timeline**, one lane per
  timeline section, every row a cell on the title's axis (zoom with Ctrl + wheel, pan by dragging); the **stage**: the
  title's one **video player** and, beside it, the **cloud** of its rows. The stage stays while sections and rows are
  opened. Under it, for a title, its **sheet**: the versions with their map to the axis `f_axis = a * f + b`, the sections
  with key, storage and input fingerprint, the packets and their sha256, the description. For a section, its **rows**: a
  virtualized table (frames `[f0, f1)` of the version, time, length, text, and the frames or the waveform of the span) or a
  grid of pictures under a compact stage; **Space** leaves the rows out and gives the stage the room. Rows can be filtered
  by text and ordered by their cosine with the selected row.
- **Right, the inspector** of one row: the exact frame of a frame row, the first, middle and last frame of a sequence, the
  waveform of an audio row and its sound alone, and a **Play video** button; the span in every unit (version frames, axis frames, both clocks); where the
  row comes from (section, key `space/quant/dim`, version, `prep` fingerprint and its object, codec); the vector (norm, int8
  scale, its components as a strip, the share of the norm in each Matryoshka prefix, cosine with the neighbouring rows);
  what else the file says about the same moment (rows of the other sections that overlap it, with their cosine); and the
  nearest rows in the title, in the ticked titles or in the whole workspace.

Two clocks are shown and they differ as soon as a version is not the reference: the *version clock* (`f * den / num` at the
version's frame rate: where the row is in that version's own file, what the player needs) and the *axis clock* (where it is
in the title, what timelines share).

**Every row plays as video, in the one player.** Selecting a row takes the player to the row's own version and to its
span; playing it (a double click on its cell or its point, the play button of its line in the table, **Play video** in the
inspector) plays that span with picture and sound and stops at its end. *whole* in the player's bar lets it run on, *loop*
repeats the span. A picture row plays the film on from its frame. A sound row is played with the picture too; its sound
alone is in the inspector, and only one of the two sounds at a time.

Keys: arrows move to the previous / next row, space plays or pauses the player.

### Modalities: one colour and one shape each

| modality | colour | shape |
|---|---|---|
| video | blue | circle |
| audio | orange | triangle |
| image | aqua | square |
| text | the text ink | diamond |
| mixed | the text ink | ring |

The same pair is used in the tree, the legend, the timeline, the tables, the inspector and the cloud. The three hues were
checked with every pair compared, on both surfaces, for full and for colour-blind vision; a fourth hue cannot be added
without two of them running together, which is why text wears the ink and why a shape and a name always go with the
colour. A chip of the legend shows or hides a modality in the timeline and in the cloud.

### Timeline: select and play

- Click a cell: that row (the inspector shows it). Double click: the row is played. With **play on click** a click plays.
- Click a lane's name: its section. Click the axis: seek.
- Hovering a cell shows its span, its text when the file stores one, and the picture it starts on.
- A lane of single frames (the pictures at the cuts) draws each row as a tick at its moment and a pale band up to the next
  one, and all of it can be clicked.
- The needle runs through every lane; the cell it is in is drawn at full strength. Whatever plays (the title's player, a
  row's span, a row's sound) moves it. Wedges above cells mark the nearest rows of the row in focus in the cloud.

### The cloud: the rows in 3D

Every row of the title that lives in one vector space (the one with the most rows) is a point, in the colour and shape of
its modality. Two things are shown and they are computed differently:

- the **picture** is a projection: the unit vectors, centred, on their three principal axes (PCA: deterministic, nothing to
  tune, nothing to install). Each axis is labelled with the share of the spread it keeps, and the total is written under
  the picture (24 % to 45 % on the four titles tried); the rest is not in the picture;
- the **nearest rows** are not read off the picture: the server finds, for every row, its nearest rows of each modality by
  cosine in the whole space (sections of several widths at the narrowest, SPEC 4.3). A line may therefore join two points
  that look far apart, and two points that touch need not be neighbours.

The **row in focus** is the selected row; while something plays it is the row of the followed section under the needle
(*follow*: the selected section, or one chosen). Its nearest rows are joined to it and named with their cosine; the rows of
the other sections at the same moment are ringed; the *trail* joins the last rows of the followed section. A point is named
by the text its row stores (a tag, a subtitle line, the title) and, when it stores none, by section, row and time; *names*
can also show every row that has a text. Hovering a point shows its picture. Drag turns the cloud, Ctrl + wheel zooms, a
click selects the row, a double click plays it.

## Compare

Tick two to four titles: files of the same title (two versions, two builds, a rewrite) or different titles.

- **Side by side**: a player and a timeline per title. *Link time* moves all of them to the same position on the axis.
  Click a cell and that row becomes the **probe**: every lane of every title is coloured by its cosine with it and each
  title lists its best rows per section, with rank, cosine and z-score within the section (a raw cosine is comparable
  inside a section, hardly between titles). With the embedding model loaded, the probe can be a **query** instead: the
  same text, picture or sound on every ticked title.
- **Similarity matrix**: every row of one section against every row of another (one vector space). Two versions of the
  same content draw a diagonal; its slope and offset are their alignment. A side longer than 1024 rows is max-pooled.
- **Structure**: versions and sections of each file with keys, row counts and input fingerprints, and how the rows of the
  first file relate to those of the others by the format's own rule (SPEC 2.7, 5.2): `duplicate` (the same key, version and
  input on the same segments or texts), `same rows, stored differently` (the same version, input and segments under another
  key: what `ene rewrite` produces), `variant`, or `another space`.

The embedding model is never loaded unasked: the pill in the header, or *Load the model* in Compare, loads it; everything
else works without it.

## Getting files in

- the command line;
- **+ Folder…** / **+ Files…**: the system's own dialog (`tkinter.filedialog`, in a short-lived process of its own);
- **Browse**: a path browser in the page (folders and `.ene` files);
- **drag and drop** of `.ene` files and folders anywhere on the page. A dropped file reaches the page as bytes, not as a
  path, so the viewer keeps a copy and looks for the film by the name the description records, under the folders already in
  the workspace.

A film that was not found is pointed at with **Locate…**; **Verify** hashes it against the version record's `source_hash`. A
size that differs from the description's is reported, never refused: it may be another encode of the same film.

## Pictures, sound, playback

The source file belongs to a *version*, so media is asked for by entry and version, never by path.

- One picture: the exact frame, grabbed with `ffmpeg -ss` half a frame before its timestamp (measured, see `media.py`), in
  the display aspect ratio.
- Playback: **direct** when the browser can play the file itself (MP4 or WebM with H.264 / VP8 / VP9 / AV1 and AAC / MP3 /
  Opus / Vorbis / FLAC): the file is served with Range requests. Otherwise (Matroska, AC-3, HEVC, …) a **stream**: `ffmpeg`
  transcodes from the position asked for into fragmented MP4 (H.264 at most 720 lines, NVENC when it works on the machine,
  else libx264; AAC stereo). A stream cannot be seeked, so seeking asks for a new one; the page hides the difference. A file
  the browser fails to decode after all falls back to the stream. `ENEVIEW_NO_NVENC=1` forces libx264.
- At most six streams at once; the `ffmpeg` of a stream ends when its connection does.

## Safety

The server binds to `127.0.0.1`. Whatever reads the disk or changes the workspace (the dialog, the path browser, uploads,
add / remove / rescan, locating a film) answers only to the computer the viewer runs on, also when `--host` opens it to
the network; nothing is authenticated, so do that on a trusted network only.

## Tests

```
uv run pytest eneview/tests
```

`test_explore.py` (rows and units on two versions with a map `a != 1`, the inspector, nearest rows, the matrix, the cloud
against PCA and a brute-force search, the structure comparison), `test_server.py` (the workspace and the ways files get in, the routes, the refusal of disk routes
from another computer, the query route with a stub in place of the model, and the media routes on a synthetic clip in which
every frame has its own grey level, so a grabbed picture says which frame it is).

## Layout

| file | what it is |
|---|---|
| `__main__.py` | the command line |
| `workspace.py` | folders and files, one entry per (file, title), the film of each version, the remembered state |
| `explore.py` | what is computed from open titles: rows, the inspector, overlaps, scores, the matrix, the cloud, the structure comparison |
| `media.py` | `ffmpeg`: frame, waveform, sound clip, stream, the disk cache |
| `server.py` | the routes (listed in its docstring) |
| `web/` | the page: `store.js` (state and address), `tree.js`, `explorer.js`, `table.js`, `timeline.js`, `space.js` (the cloud), `inspector.js`, `player.js`, `compare.js`, `importer.js`, `util.js`, `viewer.css` (on top of `ene/webui/app.css`) |
| `tests/` | `synth.py` (synthetic files), `test_explore.py`, `test_server.py` |

## Limits

- Bit-packed (`bin`) sections are listed but not scored.
- A title with several timeline versions plays the reference version until a row is selected; the player then moves to that
  row's version and stays there.
- The cloud is one title in one space; it does not put several titles in one picture. Its three axes keep only part of the
  spread (written under it), so distances on screen are a hint, never a measurement: the cosines are.
- The cloud's neighbour table is `rows x modalities x k x 8` bytes (0.5 MiB for 1,670 rows at `k = 8`); the server keeps
  the last six clouds ready.
- The pages were checked in Chrome; the page's own scripts have no automated tests (the server's answers do).
