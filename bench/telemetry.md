# .ene telemetry - 4 titles

## Software

- ene 1.0.0, policy compact; python 3.13.14, torch 2.14.1+cu130, transformers 5.20.2, sentence_transformers 6.2.0, numpy 2.5.4, zstandard 0.25.0, PIL 13.0.0, av 19.0.2, fastapi 0.159.1, ffmpeg 8.0-full_build-www.gyan.dev

## Titles

| title | duration | source | video | rows | build (s) | x real time | peak VRAM | peak RSS | .ene | B/min | source/.ene | fp32/.ene |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Big Buck Bunny | 10.6 min | 263 MiB h264 | 1920x1080@30 | 392 | 50.2 | 12.6 | 3.61 GiB | 3.96 GiB | 223 KB | 21,617 | 1,208x | 5.3x |
| Title A | 43.5 min | 614 MiB av1 | 1280x720@25 | 431 | 179.6 | 14.5 | 3.85 GiB | 8.91 GiB | 244 KB | 5,741 | 2,576x | 5.3x |
| Title B | 64.9 min | 933 MiB av1 | 1280x720@25 | 1,670 | 395.8 | 9.8 | 3.85 GiB | 12.48 GiB | 894 KB | 14,101 | 1,070x | 5.6x |
| Title C | 44.3 min | 622 MiB av1 | 466x360@25 | 661 | 128.0 | 20.8 | 3.85 GiB | 4.11 GiB | 366 KB | 8,449 | 1,741x | 5.4x |

## Sequences (cut to cut; the rows of `video` and `audio`)

| title | scene cuts | sequences | sound rows beyond one per sequence (more than a context holds) | shortest | median | 90 % below | longest |
|---|---|---|---|---|---|---|---|
| bbb | 124 | 125 | 0 | 0.27 s | 2.77 s | 8.49 s | 128.03 s |
| title-a | 138 | 139 | 0 | 1.92 s | 6.88 s | 45.64 s | 265.12 s |
| title-b | 551 | 552 | 0 | 0.12 s | 3.20 s | 15.55 s | 227.80 s |
| title-c | 215 | 216 | 0 | 0.04 s | 8.26 s | 29.58 s | 67.64 s |

## Stages (compute seconds per minute of film; in parentheses: real-time factor)

| stage | bbb | title-a | title-b | title-c | mean |
|---|---|---|---|---|---|
| probe | 0.03 | 0.01 | 0.01 | 0.01 | 0.02 |
| decode_media | 1.53 (39.1x) | 2.64 (22.7x) | 3.75 (16.0x) | 1.05 (57.1x) | 2.24 |
| decode_audio | 0.14 (432.0x) | 0.07 (817.6x) | 0.07 (825.4x) | 0.07 (890.8x) | 0.09 |
| decode_frames | 1.48 (40.6x) | 2.64 (22.7x) | 3.75 (16.0x) | 1.05 (57.1x) | 2.23 |
| frame | 0.61 (52 ms/item) | 0.15 (48 ms/item) | 0.40 (47 ms/item) | 0.22 (46 ms/item) | 0.35 |
| audio | 0.33 (182.4x) | 0.14 (432.9x) | 0.23 (259.3x) | 0.15 (399.1x) | 0.21 |
| video | 1.93 (31.0x) | 1.11 (54.1x) | 1.68 (35.8x) | 1.42 (42.2x) | 1.54 |
| title | 0.11 (70 ms/item) | 0.06 (224 ms/item) | 0.02 (120 ms/item) | 0.03 (107 ms/item) | 0.05 |
| **total build** | **4.75** | **4.13** | **6.10** | **2.89** | |

### Throughput per stage (mean over titles; CPU/wall = cores kept busy by the Python process, excluding the child ffmpeg processes, so underestimated for decode*; GPU % sampled at 1 Hz)

| stage | items | ms / item | x real time | peak VRAM (GiB) | CPU/wall | GPU util % | GPU W |
|---|---|---|---|---|---|---|---|
| decode_media | 0 |  | 33.7 | 1.41 | 0.70 | 2 | 29 |
| decode_audio | 0 |  | 741.5 | 1.41 | 0.72 | 1 | 34 |
| decode_frames | 10,305 | 35 | 34.1 | 1.41 | 0.70 | 2 | 30 |
| frame | 1,028 | 48 |  | 2.68 | 9.19 | 76 | 196 |
| audio | 1,031 | 32 | 318.4 | 2.27 | 1.59 | 39 | 118 |
| video | 1,032 | 250 | 40.8 | 3.85 | 15.04 | 57 | 170 |
| title | 51 | 130 |  | 3.34 | 12.71 | 4 | 75 |

## Where the bytes go (.ene, storage policy)

| title | total | tables | description | vectors | scale | time | text | title part | timeline part |
|---|---|---|---|---|---|---|---|---|---|
| bbb | 228,608 | 2,496 | 1,024 | 221,246 | 1,418 | 1,130 | 597 | 27,598 | 196,793 |
| title-a | 249,856 | 2,496 | 1,036 | 242,422 | 1,562 | 1,328 | 327 | 21,507 | 224,132 |
| title-b | 915,072 | 2,496 | 1,010 | 899,920 | 5,633 | 4,931 | 241 | 21,460 | 889,265 |
| title-c | 374,528 | 2,496 | 1,013 | 365,812 | 2,296 | 2,025 | 311 | 19,872 | 350,572 |

## Sections under the storage policy (mean over titles; recall@10 vs fp32 at the native width)

| section | storage | rows | B/vec | ratio | recall@10 | recall±1 | cos error | dec MB/s |
|---|---|---|---|---|---|---|---|---|
| tag | 768 fp16 zstd | 43 | 1,402 | 2.2x | 0.999 | 1.000 | 0.0001 | 299 |
| audio | 768 int8 ene-xdelta | 1,031 | 514 | 6.0x | 0.964 | 0.971 | 0.0009 | 715 |
| frame | 768 int8 ene-xdelta | 1,028 | 542 | 5.7x | 0.973 | 0.976 | 0.0008 | 734 |
| video | 768 int8 ene-xdelta | 1,032 | 544 | 5.6x | 0.974 | 0.979 | 0.0008 | 779 |

## Section geometry (mean over titles)

| section | temporal neighbour cos | NN cos | NN gap (top1-top2) | NN = temporal neighbour | mean pairwise cos | centroid norm | prefix energy 512/256/128 | effective rank | dims for 90 % var | MRL 256 cos error |
|---|---|---|---|---|---|---|---|---|---|---|
| tag | 0.884 | 0.916 | 0.0144 | 0.20 | 0.877 | 0.942 | 0.758 / 0.468 / 0.319 | 7.7 | 8 | 0.0069 |
| audio | 0.818 | 0.892 | 0.0112 | 0.14 | 0.778 | 0.882 | 0.782 / 0.520 / 0.399 | 26.9 | 92 | 0.0185 |
| frame | 0.801 | 0.921 | 0.0175 | 0.12 | 0.774 | 0.880 | 0.780 / 0.534 / 0.400 | 22.6 | 74 | 0.0192 |
| video | 0.812 | 0.917 | 0.0172 | 0.14 | 0.770 | 0.877 | 0.782 / 0.533 / 0.392 | 23.6 | 72 | 0.0214 |

## Alignment between sections (the sound and the picture of the same sequence; the picture at a cut against the sequence it opens)

| title | sequences | audio->video r@1 / r@1±1 | video->audio r@1 / r@1±1 | diag cos | off-diag cos | cos(audio, video) same sequence | frame->video r@1 / r@1±1 | cos(frame, video) same sequence | title·summaries | modality gap |
|---|---|---|---|---|---|---|---|---|---|---|
| bbb | 124 | 0.00 / 0.02 | 0.01 / 0.02 | 0.666 | 0.665 | 0.666 | 0.73 / 0.75 | 0.923 | summary.frame 0.85, summary.audio 0.76, summary.video 0.87 | 0.763 |
| title-a | 139 | 0.11 / 0.16 | 0.01 / 0.04 | 0.686 | 0.673 | 0.686 | 0.59 / 0.62 | 0.900 | summary.frame 0.88, summary.audio 0.84, summary.video 0.89 | 0.854 |
| title-b | 552 | 0.01 / 0.02 | 0.01 / 0.02 | 0.661 | 0.651 | 0.661 | 0.84 / 0.85 | 0.922 | summary.frame 0.85, summary.audio 0.83, summary.video 0.85 | 0.862 |
| title-c | 216 | 0.05 / 0.12 | 0.05 / 0.14 | 0.674 | 0.649 | 0.674 | 0.77 / 0.79 | 0.914 | summary.frame 0.87, summary.audio 0.85, summary.video 0.87 | 0.884 |

## Text queries per section

| title | section | mean top-1 | margin top1-top2 | top-1 z-score | mean score | score std |
|---|---|---|---|---|---|---|
| bbb | audio | 0.655 | 0.0062 | 2.60 | 0.609 | 0.0180 |
| bbb | frame | 0.675 | 0.0064 | 2.51 | 0.610 | 0.0270 |
| bbb | video | 0.689 | 0.0065 | 2.49 | 0.626 | 0.0259 |
| title-a | audio | 0.730 | 0.0127 | 2.88 | 0.608 | 0.0423 |
| title-a | frame | 0.726 | 0.0057 | 2.16 | 0.652 | 0.0355 |
| title-a | video | 0.725 | 0.0066 | 2.12 | 0.647 | 0.0386 |
| title-b | audio | 0.724 | 0.0069 | 2.93 | 0.628 | 0.0328 |
| title-b | frame | 0.713 | 0.0124 | 3.23 | 0.606 | 0.0336 |
| title-b | video | 0.719 | 0.0125 | 3.39 | 0.600 | 0.0356 |
| title-c | audio | 0.646 | 0.0096 | 2.81 | 0.563 | 0.0296 |
| title-c | frame | 0.676 | 0.0080 | 3.17 | 0.588 | 0.0286 |
| title-c | video | 0.665 | 0.0143 | 3.42 | 0.565 | 0.0302 |

### Agreement between sections (fraction of queries whose best rows in the two sections share a frame)

| title | pair | same moment | median gap |
|---|---|---|---|
| bbb | audio|frame | 0.00 | 108 s |
| bbb | audio|video | 0.00 | 129 s |
| bbb | frame|video | 0.21 | 40 s |
| title-a | audio|frame | 0.07 | 905 s |
| title-a | audio|video | 0.11 | 726 s |
| title-a | frame|video | 0.07 | 433 s |
| title-b | audio|frame | 0.07 | 1,493 s |
| title-b | audio|video | 0.07 | 1,095 s |
| title-b | frame|video | 0.22 | 614 s |
| title-c | audio|frame | 0.00 | 469 s |
| title-c | audio|video | 0.00 | 635 s |
| title-c | frame|video | 0.30 | 242 s |

### Language pairs (the same query in two languages: the same row?)

| title | section | same moment | median gap | cos(q_a, q_b) |
|---|---|---|---|---|
| bbb | audio | 0.30 | 130 s | 0.788 (min 0.694) |
| bbb | frame | 0.30 | 48 s | 0.788 (min 0.694) |
| bbb | video | 0.20 | 46 s | 0.788 (min 0.694) |
| title-a | audio | 0.42 | 408 s | 0.883 (min 0.777) |
| title-a | frame | 0.33 | 381 s | 0.883 (min 0.777) |
| title-a | video | 0.50 | 16 s | 0.883 (min 0.777) |
| title-b | audio | 0.17 | 1,514 s | 0.851 (min 0.803) |
| title-b | frame | 0.08 | 1,612 s | 0.851 (min 0.803) |
| title-b | video | 0.00 | 1,458 s | 0.851 (min 0.803) |
| title-c | audio | 0.25 | 206 s | 0.848 (min 0.739) |
| title-c | frame | 0.33 | 69 s | 0.848 (min 0.739) |
| title-c | video | 0.58 | 0 s | 0.848 (min 0.739) |

## Reading (.ene -> first scores on every section, through the public API)

| title | file | rows | cold: open+sha256 | cold: decode | cold: GEMM | cold total | warm total | open without verification | title part only ("which title?") |
|---|---|---|---|---|---|---|---|---|---|
| bbb | 228,608 B | 392 | 7.13 ms | 1.73 ms | 0.25 ms | **9.3 ms** | 1.55 ms | 0.11 ms | 0.43 ms |
| title-a | 249,856 B | 431 | 7.22 ms | 1.17 ms | 0.24 ms | **8.83 ms** | 1.24 ms | 0.11 ms | 0.4 ms |
| title-b | 915,072 B | 1,670 | 6.92 ms | 5.97 ms | 0.31 ms | **13.41 ms** | 3.29 ms | 0.18 ms | 0.49 ms |
| title-c | 374,528 B | 661 | 6.4 ms | 2.5 ms | 0.28 ms | **9.4 ms** | 1.65 ms | 0.12 ms | 0.43 ms |
