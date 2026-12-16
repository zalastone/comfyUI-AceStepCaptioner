"""
ACE-Step Music Captioner for ComfyUI (GGUF / llama.cpp backend).

Captions an audio clip with the ACE-Step captioner GGUF pair
(Qwen2.5-Omni-7B fine-tuned by ACE-Step) by driving a local
``llama-server`` subprocess. No ``llama-cpp-python`` and no
``transformers`` install required.

Expected model files (a matched main + mmproj pair), e.g.::

    acestep-captioner-Q4_K_M.gguf
    acestep-captioner-mmproj-Q8_0.gguf

Discovery order for the model files:

1. ``$ACESTEP_CAPTIONER_DIR``
2. ``ComfyUI/models/ace-step-captioner/`` (registered below)
3. ``%LOCALAPPDATA%\\...`` winget llama.cpp dir is *not* used for models
4. ``C:\\Users\\lelya\\Bigroom\\llm-models\\ace-step-caption`` (this machine)
5. ``<this package>/models/``
6. ``<this package>/../`` siblings (models living next to the package)

``llama-server`` discovery order:

1. the ``llama_server_path`` widget (when not ``"auto"``)
2. ``$ACESTEP_LLAMA_SERVER``
3. ``<this package>/llama-server.exe`` (drop a patched build here)
4. ``PATH``
5. winget ``ggml.llamacpp`` package dir under ``%LOCALAPPDATA%``
"""

import atexit
import base64
import glob
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave

import numpy as np

try:
    import folder_paths
except Exception:  # pragma: no cover - running outside ComfyUI (tests)
    folder_paths = None

try:
    import soundfile as _sf  # optional; stdlib ``wave`` is the fallback
except Exception:
    _sf = None

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
_LOG_PREFIX = "[AceStepCaptioner]"
_TARGET_SR = 16000  # Qwen2.5-Omni audio tower expects 16 kHz


def _log(*args):
    print(_LOG_PREFIX, *args, flush=True)


# --------------------------------------------------------------------------
# ComfyUI model folder registration (ComfyUI/models/ace-step-captioner/)
# --------------------------------------------------------------------------
if folder_paths is not None:
    try:
        folder_paths.add_model_folder_path(
            "ace-step-captioner",
            os.path.join(os.path.dirname(_PACKAGE_DIR), "..", "models", "ace-step-captioner"),
        )
    except Exception:
        pass


def _candidate_model_dirs():
    dirs = []
    env = os.environ.get("ACESTEP_CAPTIONER_DIR")
    if env:
        dirs.append(env)
    if folder_paths is not None:
        try:
            dirs.extend(folder_paths.get_folder_paths("ace-step-captioner"))
        except Exception:
            pass
        try:
            comfy_root = os.path.dirname(os.path.abspath(folder_paths.__file__))
            dirs.append(os.path.join(comfy_root, "models", "ace-step-captioner"))
        except Exception:
            pass
    dirs.append(r"C:\Users\lelya\Bigroom\llm-models\ace-step-caption")
    dirs.append(os.path.join(_PACKAGE_DIR, "models"))
    dirs.append(os.path.dirname(_PACKAGE_DIR))
    dirs.append(os.path.join(os.path.dirname(_PACKAGE_DIR), "ace-step-caption"))
    # de-dup, keep order, normalise
    seen, out = set(), []
    for d in dirs:
        nd = os.path.normpath(d)
        if nd not in seen:
            seen.add(nd)
            out.append(nd)
    return out


def _discover_main_models():
    """Return list of main (non-mmproj) GGUF filenames that exist on disk."""
    found = []
    for d in _candidate_model_dirs():
        if not d or not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            low = name.lower()
            if low.endswith(".gguf") and "mmproj" not in low and name not in found:
                found.append(name)
    if folder_paths is not None:
        try:
            for name in folder_paths.get_filename_list("ace-step-captioner"):
                base = os.path.basename(name)
                if "mmproj" not in base.lower() and base not in found:
                    found.append(base)
        except Exception:
            pass
    found = [f for f in found if "mmproj" not in f.lower()]
    if not found:
        found = ["acestep-captioner-Q4_K_M.gguf"]  # widget default; resolved later w/ error
    return found


def _resolve_model(filename):
    if os.path.isfile(filename):
        return filename
    for d in _candidate_model_dirs():
        p = os.path.join(d, filename)
        if os.path.isfile(p):
            return p
    if folder_paths is not None:
        try:
            p = folder_paths.get_full_path("ace-step-captioner", filename)
            if p and os.path.isfile(p):
                return p
        except Exception:
            pass
    searched = "\n".join("  - " + d for d in _candidate_model_dirs())
    raise FileNotFoundError(
        f"[AceStepCaptioner] model file not found: {filename}\n"
        f"Searched:\n{searched}\n"
        "Drop acestep-captioner-*.gguf + acestep-captioner-mmproj-*.gguf into "
        "ComfyUI/models/ace-step-captioner/ or set ACESTEP_CAPTIONER_DIR."
    )


def _resolve_mmproj(main_model_path):
    """Pair the mmproj that lives next to the main model; fall back to any dir."""
    d = os.path.dirname(main_model_path)
    candidates = []
    if os.path.isdir(d):
        candidates = [os.path.join(d, n) for n in sorted(os.listdir(d))
                      if "mmproj" in n.lower() and n.lower().endswith(".gguf")]
    if not candidates:
        for d2 in _candidate_model_dirs():
            if os.path.isdir(d2):
                candidates = [os.path.join(d2, n) for n in sorted(os.listdir(d2))
                              if "mmproj" in n.lower() and n.lower().endswith(".gguf")]
                if candidates:
                    break
    if not candidates:
        raise FileNotFoundError(
            "[AceStepCaptioner] no mmproj GGUF (``*mmproj*.gguf``) found next to "
            f"{main_model_path} or in the search dirs. The captioner needs its "
            "matched pair, e.g. acestep-captioner-mmproj-Q8_0.gguf."
        )
    # prefer an mmproj whose quant/quality matches by name family, else first
    stem = os.path.basename(main_model_path)
    for c in candidates:
        if "acestep" in os.path.basename(c).lower():
            return c
    return candidates[0]


def _resolve_llama_server(widget_value):
    def _check(p):
        if p and os.path.isfile(p):
            return p
        if p and os.path.isdir(p):  # user pasted a folder, not the exe
            exe = os.path.join(p, "llama-server.exe" if os.name == "nt" else "llama-server")
            if os.path.isfile(exe):
                return exe
        return None

    v = (widget_value or "auto").strip()
    if v and v.lower() != "auto":
        got = _check(v)
        if got:
            return got
        raise FileNotFoundError(f"[AceStepCaptioner] llama-server not found at: {v}")
    for p in (
        os.environ.get("ACESTEP_LLAMA_SERVER"),
        os.path.join(_PACKAGE_DIR, "llama-server.exe"),
        shutil.which("llama-server"),
    ):
        got = _check(p) if p else None
        if got:
            return got
    # winget ggml.llamacpp package (this machine)
    pat = os.path.join(
        os.environ.get("LOCALAPPDATA", ""),
        "Microsoft", "WinGet", "Packages", "ggml.llamacpp*", "llama-server.exe",
    )
    hits = sorted(glob.glob(pat), key=lambda p: os.path.getmtime(p), reverse=True)
    if hits:
        return hits[0]
    raise FileNotFoundError(
        "[AceStepCaptioner] could not find llama-server.exe. Install llama.cpp "
        "(e.g. winget install ggml.llamacpp) or set the llama_server_path widget "
        "to your llama-server.exe (a patched build works too)."
    )


# --------------------------------------------------------------------------
# Audio handling: AUDIO dict / file path -> temp 16 kHz mono WAV bytes
# --------------------------------------------------------------------------
def _resample(x, sr_from, sr_to=_TARGET_SR):
    if sr_from == sr_to:
        return x
    # try a proper polyphase resample first (scipy is usually present)
    try:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(int(sr_from), int(sr_to))
        return resample_poly(x, sr_to // g, sr_from // g).astype(np.float32)
    except Exception:
        pass
    # FFT-free fallback: linear interpolation (fine for captioning)
    n_out = int(round(len(x) * sr_to / sr_from))
    xp = np.linspace(0, len(x) - 1, n_out)
    return np.interp(xp, np.arange(len(x)), x).astype(np.float32)


def _write_wav16_bytes(x, sr):
    """Write float32 mono samples as a 16-bit PCM WAV (stdlib only)."""
    x = np.clip(x, -1.0, 1.0)
    pcm = (x * 32767.0).astype("<i2")
    fd, path = tempfile.mkstemp(suffix=".wav", prefix="acestep_caption_")
    os.close(fd)
    try:
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        with open(path, "rb") as f:
            return f.read()
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def _audio_dict_to_wav_bytes(audio, max_seconds):
    waveform = audio.get("waveform")
    sr = int(audio.get("sample_rate") or _TARGET_SR)
    if waveform is None:
        raise ValueError("[AceStepCaptioner] AUDIO input has no 'waveform'.")
    # ComfyUI AUDIO waveform: [batch, channels, samples] tensor
    try:
        import torch
        t = waveform.detach().cpu().float()
        if t.dim() == 3:
            t = t[0]
        if t.dim() == 2:  # [channels, samples]
            x = t.mean(dim=0).numpy()
        elif t.dim() == 1:
            x = t.numpy()
        else:
            x = np.asarray(t).reshape(-1)
    except Exception:
        x = np.asarray(waveform, dtype=np.float32).reshape(-1)
    x = _resample(np.asarray(x, dtype=np.float32), sr)
    if max_seconds and max_seconds > 0:
        n = int(max_seconds * _TARGET_SR)
        if len(x) > n:
            _log(f"truncating audio {len(x)/_TARGET_SR:.1f}s -> {max_seconds:.0f}s "
                 f"(max_audio_seconds); raise ctx_size + max_audio_seconds for longer clips")
            x = x[:n]
    return _write_wav16_bytes(x, _TARGET_SR)


def _file_to_wav_bytes(path, max_seconds):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"[AceStepCaptioner] audio file not found: {path}")
    low = path.lower()
    if low.endswith(".wav"):
        # decode properly anyway (we need 16 kHz mono); fall through to decoder
        pass
    data, sr = None, None
    if _sf is not None:
        try:
            x, sr = _sf.read(path, always_2d=False)
            x = np.asarray(x, dtype=np.float32)
            if x.ndim == 2:
                x = x.mean(axis=1)
            data = x
        except Exception:
            data = None
    if data is None:
        # ffmpeg fallback (handles mp3 etc. without soundfile)
        ff = shutil.which("ffmpeg")
        if not ff:
            raise RuntimeError(
                "[AceStepCaptioner] cannot decode audio file and ffmpeg not in PATH. "
                "Install soundfile (pip install soundfile) or ffmpeg, or load via LoadAudio."
            )
        fd, tmp = tempfile.mkstemp(suffix=".wav", prefix="acestep_caption_in_")
        os.close(fd)
        try:
            subprocess.run([ff, "-y", "-v", "error", "-i", path,
                            "-ar", str(_TARGET_SR), "-ac", "1", tmp],
                           check=True, capture_output=True, timeout=600)
            with open(tmp, "rb") as f:
                return f.read()
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass
    data = _resample(data, int(sr))
    if max_seconds and max_seconds > 0:
        n = int(max_seconds * _TARGET_SR)
        if len(data) > n:
            _log(f"truncating audio {len(data)/_TARGET_SR:.1f}s -> {max_seconds:.0f}s (max_audio_seconds)")
            data = data[:n]
    return _write_wav16_bytes(data, _TARGET_SR)


# --------------------------------------------------------------------------
# llama-server lifecycle (singleton, reused across queue runs)
# --------------------------------------------------------------------------
class _ServerManager:
    def __init__(self):
        self.key = None
        self.proc = None
        self.port = None
        self.log_path = None

    def _free_port(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        return port

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=10)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        self.proc, self.key, self.port = None, None, None

    def ensure(self, exe, model, mmproj, ctx_size, n_gpu_layers):
        key = (exe, model, mmproj, int(ctx_size), int(n_gpu_layers))
        if self.key == key and self.proc is not None and self.proc.poll() is None:
            return f"http://127.0.0.1:{self.port}"
        self.stop()
        self.port = self._free_port()
        fd, self.log_path = tempfile.mkstemp(suffix=".log", prefix="llama_server_")
        log_fh = os.fdopen(fd, "wb")
        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        cmd = [exe, "-m", model, "--mmproj", mmproj,
               "-ngl", str(int(n_gpu_layers)), "-c", str(int(ctx_size)),
               "--host", "127.0.0.1", "--port", str(self.port)]
        _log("starting server:", " ".join(cmd))
        self.proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, **kwargs)
        self.key = key
        base = f"http://127.0.0.1:{self.port}"
        deadline = time.time() + 600
        while time.time() < deadline:
            if self.proc.poll() is not None:
                tail = self._log_tail()
                self.stop()
                raise RuntimeError(
                    "[AceStepCaptioner] llama-server exited immediately.\n"
                    f"Command: {' '.join(cmd)}\n--- log tail ---\n{tail}"
                )
            try:
                with urllib.request.urlopen(base + "/health", timeout=5) as r:
                    if r.status == 200:
                        _log(f"server ready on {base}")
                        return base
            except Exception:
                pass
            time.sleep(2)
        tail = self._log_tail()
        self.stop()
        raise TimeoutError(f"[AceStepCaptioner] llama-server not healthy after 600s.\n--- log tail ---\n{tail}")

    def _log_tail(self, lines=30):
        try:
            with open(self.log_path, "r", errors="replace") as f:
                return "".join(f.readlines()[-lines:])
        except Exception:
            return "(no log)"


_SERVER = _ServerManager()
atexit.register(_SERVER.stop)


def _caption_via_server(base, wav_bytes, prompt, max_tokens, temperature, top_k, seed):
    body = {
        "messages": [{
            "role": "user",
            "content": [
                {"type": "input_audio",
                 "input_audio": {"data": base64.b64encode(wav_bytes).decode(), "format": "wav"}},
                {"type": "text", "text": prompt},
            ],
        }],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_k": int(top_k),
        "seed": int(seed),
        "stream": False,
        "cache_prompt": False,
    }
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=1800) as r:
        resp = json.load(r)
    try:
        text = resp["choices"][0]["message"]["content"]
    except Exception:
        raise RuntimeError(f"[AceStepCaptioner] unexpected server response: {str(resp)[:800]}")
    return (text or "").strip()


# --------------------------------------------------------------------------
# Output derivation: full text -> caption sentence + tags heuristic
# --------------------------------------------------------------------------
_TAG_VOCAB = [
    "pop", "rock", "electronic", "ambient", "jazz", "folk", "hip-hop", "rap",
    "classical", "lo-fi", "synthwave", "dance", "techno", "house", "trance",
    "metal", "punk", "blues", "country", "soul", "funk", "reggae", "piano",
    "guitar", "violin", "drums", "bass", "synthesizer", "saxophone", "trumpet",
    "flute", "male vocals", "female vocals", "vocal", "choir", "orchestral",
    "acoustic", "electric", "upbeat", "melancholic", "energetic", "calm",
    "dark", "bright", "nostalgic", "cinematic", "minimalist", "looping",
]


def _derive_outputs(full_text):
    full = (full_text or "").strip()
    # caption: first sentence, capped
    m = re.split(r"(?<=[.!?])\s+", full, maxsplit=1)
    caption = m[0].strip() if m else full
    if len(caption) > 220:
        caption = caption[:220].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    # tags: explicit "Tags:"/"Style:" line first, else vocab hits in the text
    tags = ""
    tm = re.search(r"(?im)^\s*(tags?|styles?|genres?)\s*[:\-]\s*(.+)$", full)
    if tm:
        tags = tm.group(2).strip()
    if not tags:
        low = full.lower()
        hits = [v for v in _TAG_VOCAB if v in low]
        tags = ", ".join(hits)
    return caption, tags, full


# --------------------------------------------------------------------------
# The node
# --------------------------------------------------------------------------
class AceStepCaptioner:
    """Caption music/audio with the ACE-Step captioner GGUF (Qwen2.5-Omni).

    Drives a local llama-server subprocess with the matched
    ``acestep-captioner-Q4_K_M.gguf`` + ``acestep-captioner-mmproj-Q8_0.gguf``
    pair. Audio is resampled to 16 kHz mono WAV and sent with the prompt
    ``*Task* Describe this audio in detail``.
    """

    DESCRIPTION = (
        "Describe music with the ACE-Step captioner GGUF pair via a local "
        "llama-server. Outputs: caption (first sentence), style tags "
        "(heuristic), full_description (raw model text)."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO", {"tooltip": "Audio to caption (Load Audio). "
                                                "Leave unconnected when using audio_path."}),
                "model": (_discover_main_models(), {
                    "tooltip": "Main captioner GGUF. The matching mmproj GGUF in the "
                               "same folder is paired automatically."}),
                "llama_server_path": ("STRING", {
                    "default": "auto",
                    "tooltip": "Path to llama-server.exe, or 'auto' (env $ACESTEP_LLAMA_SERVER, "
                               "<package>/llama-server.exe, PATH, winget ggml.llamacpp). "
                               "Point this at a patched build for best accuracy."}),
                "prompt": ("STRING", {
                    "default": "*Task* Describe this audio in detail",
                    "tooltip": "Task prompt sent with the audio. The ACE-Step "
                               "recommended prompt is the default."}),
            },
            "optional": {
                "audio_path": ("STRING", {
                    "default": "",
                    "tooltip": "Optional: path to an audio file to caption instead of "
                               "the AUDIO input (wav/mp3/flac; needs soundfile or ffmpeg)."}),
                "max_tokens": ("INT", {"default": 400, "min": 64, "max": 2048,
                                       "tooltip": "Max generated tokens. 400 matches the "
                                                  "reference GGUF settings."}),
                "temperature": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                          "tooltip": "0 = greedy (recommended with top_k=1)."}),
                "top_k": ("INT", {"default": 1, "min": 1, "max": 200,
                                  "tooltip": "Sampling top-k. 1 = deterministic; "
                                             "raise (e.g. 40) together with temperature for variety."}),
                "seed": ("INT", {"default": 4242, "min": -1, "max": 0x7FFFFFFF,
                                 "tooltip": "Generation seed; ignored at temperature 0."}),
                "ctx_size": ("INT", {"default": 8192, "min": 2048, "max": 32768, "step": 256,
                                     "tooltip": "llama.cpp context. ~32 tokens/sec of audio "
                                                "+ max_tokens must fit."}),
                "n_gpu_layers": ("INT", {"default": 99, "min": 0, "max": 999,
                                         "tooltip": "GPU layers offloaded to the GPU "
                                                    "(99 = all). Lower this on small VRAM cards."}),
                "max_audio_seconds": ("FLOAT", {"default": 240.0, "min": 0.0, "max": 3600.0,
                                                "step": 10.0,
                                                "tooltip": "Truncate audio to this length (0 = no "
                                                           "truncation). 240 s fits an 8192 ctx."}),
                "unload_after_use": ("BOOLEAN", {"default": False,
                                                 "tooltip": "Stop llama-server after each run "
                                                            "(frees VRAM; next run reloads ~10 s)."}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("caption", "tags", "full_description")
    FUNCTION = "caption"
    CATEGORY = "ACE-Step"

    @classmethod
    def IS_CHANGED(cls, audio=None, model="", audio_path="", prompt="",
                   max_tokens=400, temperature=0.0, top_k=1, seed=4242,
                   ctx_size=8192, n_gpu_layers=99, max_audio_seconds=240.0,
                   unload_after_use=False, llama_server_path="auto"):
        parts = [str(model), str(prompt), str(max_tokens), str(temperature),
                 str(top_k), str(seed), str(ctx_size), str(n_gpu_layers),
                 str(max_audio_seconds), str(llama_server_path)]
        if audio_path:
            try:
                st = os.stat(audio_path)
                parts += [audio_path, str(st.st_mtime_ns), str(st.st_size)]
            except OSError:
                parts.append(audio_path + ":missing")
        elif audio is not None:
            try:
                wf = audio.get("waveform")
                parts += [str(getattr(wf, "shape", "")), str(audio.get("sample_rate")),
                          f"{float(wf.float().mean()):.6f}", f"{float(wf.float().std()):.6f}"]
            except Exception:
                parts.append("audio-unhashable")
        return float(abs(hash(tuple(parts))) % (10 ** 9)) + 0.5  # changes => re-run; stable => cache

    def caption(self, audio=None, model="acestep-captioner-Q4_K_M.gguf",
                llama_server_path="auto", prompt="*Task* Describe this audio in detail",
                audio_path="", max_tokens=400, temperature=0.0, top_k=1, seed=4242,
                ctx_size=8192, n_gpu_layers=99, max_audio_seconds=240.0,
                unload_after_use=False):
        # 1. audio bytes (16 kHz mono WAV)
        if audio_path and str(audio_path).strip():
            wav_bytes = _file_to_wav_bytes(str(audio_path).strip(), float(max_audio_seconds))
        elif audio is not None:
            wav_bytes = _audio_dict_to_wav_bytes(audio, float(max_audio_seconds))
        else:
            raise ValueError(
                "[AceStepCaptioner] no audio: connect an AUDIO input or set audio_path."
            )

        # 2. resolve model pair + server binary
        model_path = _resolve_model(model)
        mmproj_path = _resolve_mmproj(model_path)
        exe = _resolve_llama_server(llama_server_path)

        # 3. (re)start server if settings changed, then generate
        base = _SERVER.ensure(exe, model_path, mmproj_path, int(ctx_size), int(n_gpu_layers))
        try:
            text = _caption_via_server(base, wav_bytes, prompt,
                                       int(max_tokens), float(temperature),
                                       int(top_k), int(seed))
        finally:
            if unload_after_use:
                _SERVER.stop()

        if not text:
            raise RuntimeError("[AceStepCaptioner] model returned empty text. "
                               "Check the prompt and that the audio is not silent.")
        caption, tags, full = _derive_outputs(text)
        _log("caption:", caption)
        return (caption, tags, full)


NODE_CLASS_MAPPINGS = {
    "AceStepCaptioner": AceStepCaptioner,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AceStepCaptioner": "ACE-Step Music Captioner (GGUF)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
