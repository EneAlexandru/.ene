"""The embedding model of profile `ene-2` (SPEC §6.1, §7): EmbeddingGemma 2 via sentence-transformers: text, image, audio,
video, interleaved. The one module that names a model: everything else takes an `Embedder` and reads its `name`, `model_id`,
`space_id`, `dim`, what it declares about its own input (`sr`, `image_tokens`, `video_tokens`, `video_fps`, `video_max_frames`,
`px_per_token`), what it can take (`context_tokens`, `audio_max_samples`, `audio_min_samples`), `tokens()`, `space()` and
`compute()`; another model is another module with this interface and another space id (§2.7).

Nothing about the model is written here by hand that the model can say itself: the sample rate, the token budgets and the
video sampling are read from its processor, the most sound a row can hold is counted against the context with that
processor, the least is found by asking the model. Two things it does not carry are written, with their source:
`CONTEXT_TOKENS` (the model card: 8 192 input tokens; its configuration would allow 262 144 positions, so this is the
range it was built and evaluated for, not a wall: pass another `context_tokens` to explore) and the Matryoshka widths of
`space()` (the model card).

Rules from the documentation: bf16 or fp32 (never fp16); prompts only on text; media without a prefix;
mono 16 kHz audio with an explicit `max_length` (by default the model only sees the first 30 s);
image `max_soft_tokens` in {70,140,280,560,1120}; video `max_frames` + `overflow_strategy`.
"""

from __future__ import annotations

import functools
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
from PIL import Image

NAME = "EmbeddingGemma 2"
MODEL_ID = "google/embeddinggemma-2"
SPACE_ID = "eg2-768"                  # the model at its native width (§2.7); a fine-tune or another model is another id
CONTEXT_TOKENS = 8192                # the model card's input context, shared by every modality in it; not in the configuration files,
                                     # and the processor does not cut what exceeds it (measured: 11 635 tokens pass through)


class Embedder:
    def __init__(self, model_id: str = MODEL_ID, space_id: str = SPACE_ID, device: str | None = None, text_only: bool = False, context_tokens: int = CONTEXT_TOKENS):
        from sentence_transformers import SentenceTransformer

        self.name, self.model_id, self.space_id = NAME, model_id, space_id
        self.context_tokens = context_tokens
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        cfg = {"vision_config": None, "audio_config": None} if text_only else {}
        t0 = time.perf_counter()
        self.model = SentenceTransformer(model_id, device=self.device, model_kwargs={"torch_dtype": self.dtype}, config_kwargs=cfg)
        self.load_s = time.perf_counter() - t0
        self.dim = self.model.get_embedding_dimension()
        self.revision = self._revision(model_id)
        proc = getattr(self.model[0], "processor", None)                      # what the model declares about its own input
        fe, ip, vp = (getattr(proc, n, None) for n in ("feature_extractor", "image_processor", "video_processor"))
        self.sr = int(fe.sampling_rate) if fe is not None else None           # the rate it hears at
        self.image_tokens = int(ip.max_soft_tokens) if ip is not None else None                    # its budget for one picture
        self.px_per_token = int(ip.patch_size * ip.pooling_kernel_size) ** 2 if ip is not None else None   # pixels one soft token carries: a picture is resized to budget x this
        self.video_tokens = int(vp.max_soft_tokens) if vp is not None else None                    # per frame of a video
        self.video_fps, self.video_max_frames = (vp.fps, int(vp.max_frames)) if vp is not None else (None, None)   # how it samples a video by default

    def _count(self, d: dict, pk: dict) -> int:
        return int(self.model.preprocess([d], processing_kwargs=pk)["input_ids"].shape[-1])

    @functools.cached_property
    def audio_max_samples(self) -> int:
        """The most sound one row can hold: the longest clip whose tokens, counted by the model's processor, fit
        `context_tokens`. Counted, not assumed: two clips give the samples per token, the answer is then checked on both sides."""
        def count(n: int) -> int:
            return self._count({"audio": {"array": np.zeros(n, np.float32), "sampling_rate": self.sr}}, {"audio": {"max_length": n, "sampling_rate": self.sr}})
        a, b = self.sr, 3 * self.sr
        ta, tb = count(a), count(b)
        per = (b - a) // (tb - ta)                                              # samples per token
        n = a + (self.context_tokens - ta) * per
        while count(n) > self.context_tokens:
            n -= per
        while count(n + per) <= self.context_tokens:
            n += per
        return int(n)

    @functools.cached_property
    def audio_min_samples(self) -> int:
        """The least sound the model takes as a row of its own, found by asking it (a shorter clip fails in its first
        convolution)."""
        def ok(n: int) -> bool:
            try:
                return bool(np.isfinite(self.audio([np.full(n, 0.01, np.float32)], batch_size=1)).all())
            except RuntimeError:
                return False
        lo, hi = 0, self.sr
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if ok(mid) else (mid, hi)
        return hi

    @staticmethod
    def _revision(model_id: str) -> str | None:
        try:
            from huggingface_hub import scan_cache_dir
            for repo in scan_cache_dir().repos:
                if repo.repo_id == model_id:
                    main = next((r for r in repo.revisions if "main" in r.refs), None)      # what `main` resolves to offline
                    return (main or sorted(repo.revisions, key=lambda r: r.last_modified)[-1]).commit_hash
        except Exception:  # noqa: BLE001
            return None
        return None

    def space(self) -> dict:
        """The `spaces` entry of the description (SPEC §3.7): model, revision, width, pooling, normalization, library versions."""
        import sentence_transformers, transformers
        return {
            "model": self.model_id, "revision": self.revision, "dim": self.dim, "mrl": [768, 512, 256, 128],
            "normalized": True, "pooling": "mean", "modalities": ["text", "image", "video", "audio"],
            "libs": {"sentence-transformers": sentence_transformers.__version__, "transformers": transformers.__version__, "torch": torch.__version__},
        }

    def _enc(self, inputs, batch_size: int, **kw) -> np.ndarray:
        out = self.model.encode(inputs, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False, **kw)
        return np.ascontiguousarray(out, dtype=np.float32).reshape(-1, self.dim)

    # --- text ---
    def text(self, texts: list[str], prompt_name: str | None = "Document", prompt: str | None = None, batch_size: int = 32) -> np.ndarray:
        kw = {"prompt": prompt} if prompt is not None else {"prompt_name": prompt_name}
        return self._enc(list(texts), batch_size, **kw)

    def documents(self, texts: list[str], title: str | None) -> np.ndarray:
        """Prompt `title: {title} | text: ` (per the documentation, the real title improves quality)."""
        return self.text(texts, prompt=f"title: {title or 'none'} | text: ")

    def queries(self, texts: list[str]) -> np.ndarray:
        return self.text(texts, prompt_name="SearchQuery")

    # --- image ---
    def images(self, imgs: list[Image.Image], max_soft_tokens: int | None = None, batch_size: int = 16) -> np.ndarray:
        return self._enc([{"image": im} for im in imgs], batch_size, processing_kwargs={"image": {"max_soft_tokens": max_soft_tokens or self.image_tokens}})

    # --- audio ---
    def audio(self, clips: list[np.ndarray], sr: int | None = None, batch_size: int = 8, batch_seconds: float = 240.0) -> np.ndarray:
        """Mono float32 clips of any length, returned in the order given. They are embedded longest first, in batches of at
        most `batch_size` clips and `batch_seconds` of padded audio (the clips of a batch times the longest of them), so one
        long clip does not pad seven short ones; `max_length` = the longest clip of the batch, so nothing is silently
        truncated. Measured: a clip in a batch of longer ones is 5e-5 ... 5e-4 (1 - cos) from the same clip alone, what the
        batch shape alone moves it by (§7)."""
        out = np.zeros((len(clips), self.dim), np.float32)
        order = sorted(range(len(clips)), key=lambda i: -len(clips[i]))
        i, sr = 0, sr or self.sr
        while i < len(order):
            longest = len(clips[order[i]])
            idx = order[i:i + max(1, min(batch_size, int(batch_seconds * sr) // max(longest, 1)))]
            inputs = [{"audio": {"array": np.ascontiguousarray(clips[j], dtype=np.float32), "sampling_rate": sr}} for j in idx]
            out[idx] = self._enc(inputs, len(idx), processing_kwargs={"audio": {"max_length": int(longest), "sampling_rate": sr}})
            i += len(idx)
        return out

    # --- video ---
    def video(self, clips: list[list[Image.Image]], max_soft_tokens: int | None = None, max_frames: int | None = None, batch_size: int = 2) -> np.ndarray:
        """Each clip = a list of frames (one per second of what it shows), of any length from one frame up; returned in the
        order given, embedded longest first so that the clips of a batch are of similar length. Without metadata, the
        processor keeps up to `max_frames` frames (uniform)."""
        order = sorted(range(len(clips)), key=lambda i: -len(clips[i]))
        out = np.zeros((len(clips), self.dim), np.float32)
        if order:
            out[order] = self._enc([{"video": list(clips[i])} for i in order], batch_size,
                                   processing_kwargs={"video": {"max_soft_tokens": max_soft_tokens or self.video_tokens, "max_frames": max_frames or self.video_max_frames,
                                                                "fps": None, "overflow_strategy": "uniform"}})
        return out

    # --- interleaved ---
    def interleaved(self, text: str, images: list[Image.Image] | None = None, audio: list[np.ndarray] | None = None,
                    video: list[Image.Image] | None = None, image_tokens: int | None = None, video_tokens: int | None = None, max_frames: int | None = None, sr: int | None = None) -> np.ndarray:
        """A single vector from text + `<|image|>` x n + `<|audio|>` x m + `<|video|>`; the placeholders must appear in the text."""
        d, n, kw = self._mixed(text, images, audio, video, image_tokens, video_tokens, max_frames, sr)
        return self._enc([d], n, **kw)

    def tokens(self, text: str, images: list[Image.Image] | None = None, audio: list[np.ndarray] | None = None, image_tokens: int | None = None, sr: int | None = None) -> int:
        """How many tokens that context is, counted by the model's own processor (text, soft tokens of every picture and of
        every second of sound): what must stay within `context_tokens`."""
        d, _, kw = self._mixed(text, images, audio, None, image_tokens, None, None, sr)
        return self._count(d, kw["processing_kwargs"])

    def _mixed(self, text, images, audio, video, image_tokens, video_tokens, max_frames, sr):
        d: dict = {"text": text}
        sr = sr or self.sr
        pk: dict = {"image": {"max_soft_tokens": image_tokens or self.image_tokens},
                    "video": {"max_soft_tokens": video_tokens or self.video_tokens, "max_frames": max_frames or self.video_max_frames, "fps": None, "overflow_strategy": "uniform"}}
        if images:
            d["image"] = list(images)
        if audio:
            d["audio"] = [{"array": np.ascontiguousarray(a, dtype=np.float32), "sampling_rate": sr} for a in audio]
            pk["audio"] = {"max_length": int(max(len(a) for a in audio)), "sampling_rate": sr}
        if video:
            d["video"] = list(video)
        return d, 1, {"processing_kwargs": pk}

    def compute(self) -> dict:
        """`generator.compute` of the description (§3.7): informative, never part of `prep` (§8.4)."""
        return {"device": self.device, "dtype": str(self.dtype).replace("torch.", "")}

    def vram(self) -> float:
        return torch.cuda.max_memory_allocated() / 2**30 if self.device == "cuda" else 0.0
