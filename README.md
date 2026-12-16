# ACE-Step Music Captioner (GGUF) — ComfyUI node

Describes music with the **ACE-Step captioner** GGUF pair
([dernet/acestep-captioner-GGUF](https://huggingface.co/dernet/acestep-captioner-GGUF):
Qwen2.5-Omni-7B fine-tuned by ACE-Step) through a local `llama-server`
subprocess. One node: audio in → `caption`, `tags`, `full_description` strings out.

Verified on this machine: ComfyUI at `C:\ComfyUI` (venv Python 3.13),
RTX 3070 8 GB, winget llama.cpp build 13004 — a 24 s test clip captioned in
~3 s once the server was warm (model load ~10 s).

## Install

This package is already installed at:

```
C:\ComfyUI\custom_nodes\ComfyUI-AceStepCaptioner\
```

Just (re)start ComfyUI and look under **ACE-Step → ACE-Step Music Captioner (GGUF)**,
or double-click `workflows/ace-step-captioner-example.json`.

No pip dependencies are required (`torch`, `numpy` come with ComfyUI;
`soundfile` is used when present, with a stdlib-WAV fallback). `llama-cpp-python`
and `transformers` are **not** used.

### Models

The node auto-discovers the matched pair in this order:

1. `$ACESTEP_CAPTIONER_DIR`
2. `ComfyUI/models/ace-step-captioner/` (registered by the node)
3. `C:\Users\lelya\Bigroom\llm-models\ace-step-caption\` ← the files already on this machine
4. `<package>/models/`

You need both files together:

| File | Role |
|---|---|
| `acestep-captioner-Q4_K_M.gguf` (4.5 GB) | writes the description |
| `acestep-captioner-mmproj-Q8_0.gguf` (1.5 GB) | listens to the audio |

### llama-server binary

Auto-discovered in this order: the `llama_server_path` widget →
`$ACESTEP_LLAMA_SERVER` → `<package>/llama-server.exe` (drop a build here) →
`PATH` → winget `ggml.llamacpp` package. On this machine the winget build is found automatically.

## Usage

1. **Load Audio** → connect its `AUDIO` output to the node's `audio` input.
2. Pick the model in the `model` dropdown (the mmproj in the same folder is paired automatically).
3. Queue. Outputs:
   - `caption` — first sentence of the description (ready for a text node / CLIP encode)
   - `tags` — `Tags:`/`Style:` line if the model emits one, else genre/instrument keyword hits from a small built-in vocab
   - `full_description` — the raw model text

Alternatively set `audio_path` to a file on disk (wav/mp3/flac — decoded via
`soundfile`, falling back to `ffmpeg`) and leave `audio` unconnected.

A single `llama-server` process is kept warm across queue runs and is only
restarted when model/ctx/offload settings change. Tick **unload_after_use**
to stop it after each run and hand the VRAM back (next run pays a ~10 s reload).
The server is also stopped automatically when ComfyUI exits.

## Recommended settings (defaults)

Matches the reference GGUF recipe:

- prompt: `*Task* Describe this audio in detail`
- `temperature 0`, `top_k 1` (greedy), `max_tokens 400`, `seed 4242`
- `ctx_size 8192`, `n_gpu_layers 99`, `max_audio_seconds 240`

Notes:

- Audio is resampled to 16 kHz mono WAV before sending (~32 prompt tokens/sec of audio, so 240 s + 400 output tokens fits in an 8192 context). Longer clips are truncated, not chunked — raise `ctx_size`/`max_audio_seconds` together for full songs.
- ~6.2 GB of weights: comfy on an 8 GB card at `n_gpu_layers 99`. On smaller cards lower `n_gpu_layers` (CPU offload) — same captions, slower.
- Raise `temperature` to ~0.3 and `top_k` to ~40 only if you want varied wording; greedy is the measured-good setting.

## Accuracy caveat (read this)

The dernet GGUF was measured against a **patched** llama.cpp `b10796`
(`mtmd` overlay from [koda-dernet/acestep-captioner](https://github.com/koda-dernet/acestep-captioner))
because stock llama.cpp mishandles this model's audio encoder (independent
200-frame convolutions, restarted position rows, 100-position attention
blocks) and pads a silent 30 s chunk — on exact 30 s-multiple clips stock
builds tend to hallucinate "…then cuts to silence".

This node was verified end-to-end with the stock winget build on this
machine and produced sensible captions, but for caption-training-grade
accuracy, point `llama_server_path` at a patched build (or drop one into
this package folder as `llama-server.exe` — it is preferred over PATH/winget).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `model file not found` | Put both GGUFs in `ComfyUI/models/ace-step-captioner/` or set `ACESTEP_CAPTIONER_DIR`; the error lists every folder searched. |
| `no mmproj GGUF found` | The mmproj must sit next to the main model (same folder). |
| `could not find llama-server.exe` | `winget install ggml.llamacpp`, or set the `llama_server_path` widget / `ACESTEP_LLAMA_SERVER`. |
| `llama-server exited immediately` | The raised error includes the log tail. Usually VRAM: lower `n_gpu_layers`. |
| Caption mentions silence at the end / is oddly generic | Known stock-encoder artifact (see caveat above); use a patched llama.cpp build. Non-30 s-multiple clips are less affected. |
| `cannot decode audio file` (audio_path mode) | Install `soundfile` in the ComfyUI venv or put `ffmpeg` on PATH, or use Load Audio instead. |
| Caption empty | Audio was silent/too short, or the prompt was changed away from the task prompt. |
