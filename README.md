# ComfyUI-Qwen3TTS-Bridge

Run **Qwen3-TTS** in ComfyUI without touching ComfyUI's own Python packages: preset voices, voices designed from a description, cloned voices, a voice library, and multi-character dialogue with a separate audio track per character.

## Why a bridge?

Current ComfyUI installs with LTX 2.5 need **transformers 5.x**. Qwen3-TTS needs **transformers 4.57.3**:

- The official `qwen-tts` package does not import on transformers 5.
- Nodes that patch around this can load, but may produce garbled or incoherent audio.

A Python process can only load one version of a package, so both cannot live in ComfyUI's environment. This node pack keeps Qwen3-TTS in its **own virtual environment** and runs it as a separate process. The nodes are the bridge: you work in ComfyUI as usual, and they hand each job to the TTS environment and return the audio.

Nothing is installed into ComfyUI's environment.

> **⚠️ Not a copy-and-paste install.**
> Commands use placeholders. Replace them with your own paths:
>
> - `<COMFYUI>`: your ComfyUI folder, e.g. `/home/you/ComfyUI`
> - `<TTS_ENV>`: the TTS environment, e.g. `/home/you/qwen3-tts-env` (the default the nodes look for is `~/qwen3-tts-env`)
>
> Developed and tested on Linux, with ComfyUI running as a systemd service, on an NVIDIA RTX 3060 (12 GB).

## The nodes

| Node | What it does | Model type |
|---|---|---|
| **Qwen3-TTS Bridge (external venv)** | Speech from a preset speaker (Ryan, Vivian, …) | CustomVoice |
| **Qwen3-TTS Bridge: Voice Design** | A new voice from a text description | VoiceDesign |
| **Qwen3-TTS Bridge: Voice Clone** | Speech in a voice from reference audio | Base |
| **Qwen3-TTS Bridge: Make Voice** | Reference audio + its transcript → a reusable voice, optionally saved | none |
| **Qwen3-TTS Bridge: Load Voice** | A saved voice, by dropdown or by path | none |
| **Qwen3-TTS Bridge: Role Bank** | Up to 8 named voices (chainable) for Dialogue | none |
| **Qwen3-TTS Bridge: Dialogue** | A multi-character script → mixed audio + one track per character | Base |

## Requirements

- Linux with an NVIDIA GPU and a working driver
- Python 3.10 or newer (`python3 --version`)
- Roughly 5–15 GB of free disk space, depending on which models you download
- ComfyUI with a CUDA build of PyTorch

## 1. Install the node

```
cd <COMFYUI>/custom_nodes
git clone https://github.com/sd123git/ComfyUI-Qwen3TTS-Bridge
```

## 2. Create the TTS environment

**Match ComfyUI's PyTorch.** Check which torch and CUDA version ComfyUI uses:

```
<COMFYUI>/venv/bin/python -c "import torch; print(torch.__version__, torch.version.cuda)"
```

Use the same torch version and CUDA index below. For example, `2.14.1+cu132` means torch `2.14.1` from the `cu132` index.

```
python3 -m venv <TTS_ENV>
<TTS_ENV>/bin/pip install torch==<VERSION> torchaudio --index-url https://download.pytorch.org/whl/<CUDA_INDEX>
<TTS_ENV>/bin/pip install qwen-tts==0.1.1 transformers==4.57.3 soundfile
```

You don't need to activate the environment. Calling `<TTS_ENV>/bin/pip` by its full path installs into that environment.

## 3. Download models

Models go in `<COMFYUI>/models/qwen-tts/Qwen/`, **including the `Qwen/` level**. Download the ones for the nodes you'll use:

| Use | Model |
|---|---|
| Preset speakers | `Qwen3-TTS-12Hz-1.7B-CustomVoice` or `-0.6B-CustomVoice` |
| Voice Design | `Qwen3-TTS-12Hz-1.7B-VoiceDesign` |
| Voice Clone, Dialogue | `Qwen3-TTS-12Hz-1.7B-Base` or `-0.6B-Base` |

```
<TTS_ENV>/bin/hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --local-dir <COMFYUI>/models/qwen-tts/Qwen/Qwen3-TTS-12Hz-1.7B-Base
```

Repeat for each model. If `hf` is not found, use `<TTS_ENV>/bin/huggingface-cli download` with the same arguments.

1.7B models sound noticeably better; 0.6B models are faster and use less VRAM. Each node's `model` dropdown lists the matching folders, 1.7B first.

## 4. Test the TTS environment on its own

Do this before touching ComfyUI.

**Before running:** stop ComfyUI if it is running, so the test doesn't compete for VRAM. This test needs a CustomVoice model.

```
cd /tmp
HF_HUB_OFFLINE=1 <TTS_ENV>/bin/python - <<'EOF'
import torch, soundfile as sf
from qwen_tts import Qwen3TTSModel
p = "<COMFYUI>/models/qwen-tts/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
m = Qwen3TTSModel.from_pretrained(p, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa")
wavs, sr = m.generate_custom_voice(text="She said she would be here by noon, but the train was running late.",
                                   language="English", speaker="Ryan")
sf.write("qwen3-tts-test.wav", wavs[0], sr)
print("wrote /tmp/qwen3-tts-test.wav")
EOF
```

`/tmp/qwen3-tts-test.wav` should be clear English speech. A "flash-attn is not installed" warning is normal.

## 5. Tell the nodes where the TTS environment is

The nodes look for `~/qwen3-tts-env/bin/python`. If yours is elsewhere, set `QWEN_TTS_PYTHON` in ComfyUI's environment. For ComfyUI as a systemd service, add this to its `[Service]` section:

```
Environment=QWEN_TTS_PYTHON=<TTS_ENV>/bin/python
```

Then run `sudo systemctl daemon-reload` and restart ComfyUI.

## Using the nodes

### Settings shared by all generation nodes

| Setting | Notes |
|---|---|
| `model` | Matching models found in `models/qwen-tts/Qwen/`. `model_path` overrides it. |
| `language` | Set it explicitly. `Auto` can give odd accents. |
| `mode` | `subprocess` or `service` (see below). |
| `unload_after` | Service mode: free VRAM after this run. |
| `free_comfy_vram_first` | Unload ComfyUI's own models first, to make room on the GPU. |
| `precision` | `bf16` recommended; `fp32` only if bf16 misbehaves on your GPU. |
| `seed` | Fixed seed = repeatable delivery for the same text and voice. |
| `max_new_tokens` | Cap on generated audio (about 12 tokens per second of speech). Stops runaway generation. For Dialogue it applies per line; around 600 is a safe ceiling. |
| `top_p`, `top_k`, `temperature`, `repetition_penalty` | Sampling. Defaults: 0.8, 20, 1.0, 1.05. Lower temperature = steadier, flatter delivery. |

Full sentences work much better than one or two words.

### Preset speakers

**Qwen3-TTS Bridge (external venv)**: pick a `speaker`, type `text`, optional `instruct` for style (e.g. `Very happy.`). Pick `custom` to type a fine-tuned speaker name. Its `text` output can feed Make Voice's transcript.

### Building a character voice: design → save → reuse

Voice Design gives the most natural, expressive results, but each run invents a slightly different voice. Cloning repeats one voice consistently, but its delivery comes entirely from the reference audio. Combine them:

1. **Voice Design**: describe the voice (`voice_description`: age, gender, tone, pace, accent, emotion) and give it one or two sentences of `text` in the emotional range you want. Use a fixed `seed`.
2. **Make Voice**: connect Voice Design's `audio` and its `text` output (as `ref_text`). Turn on `save_to_library` and give it a `name`.
3. **Voice Clone** or **Dialogue**: use that voice for every line.

Tips:

- Keep references to about **5–15 seconds** of clean speech.
- `ref_text` must match the reference **word for word**. A mismatch makes the clone speak leftover transcript words before the real line.
- Trimming (`ref_max_seconds`) is off by default, and is refused when it would cut words the transcript still contains.
- Save one voice per mood if a character needs range, e.g. `betty_bored`, `betty_friendly`.

### Saving and loading voices

**Make Voice**

- `save_to_library` saves a `.wav` and a same-name `.txt` transcript. It runs on its own, with nothing connected after it.
- `save_dir` empty: saves to `models/qwen-tts/voices/`. Otherwise a folder inside ComfyUI's `input` folder, e.g. `voices/user123`.
- `on_existing`: `increment` saves `name_01`, `name_02`, …; `overwrite` replaces `name`.
- Names and folders ignore upper/lower case: `george` reuses an existing `George` folder, and `betty` overwrites `Betty`.
- Outputs: `voice`, `saved_name` (in the form Load Voice's `voice_path` accepts), and `audio`. Connect `audio` to a Preview Audio node to hear exactly what was saved.

**Load Voice**

- The `voice_file` dropdown lists library voices by name, then voices in the `input` folder by path (e.g. `Betty/Betty_02.wav`). In `input`, only audio with a same-name `.txt` transcript is listed. The list updates when ComfyUI reloads node definitions.
- `voice_path` overrides the dropdown and always reads what's on disk at run time, relative to `input` first, then the library. The extension is optional and case doesn't matter. Useful from the API, or right after saving a new voice.
- `.wav` and `.flac` are accepted. Avoid MP3 for voices: compression artifacts get cloned into the voice.
- Outputs: `voice`, `audio`, `ref_text`, and `name`. Connect `name` to a Role Bank `role_name` input.

Both nodes only read from or save to ComfyUI's `input` folder and the voice library. Other paths are refused.

### Dialogue

**Role Bank**

- Connect up to 8 voices.
- A `role_name` left at its default (`Role1`, …) or empty takes the connected voice's name. Type a name to override it, or connect Load Voice's `name` output so the name is visible as a wire.
- Chain banks through the `role_bank` input for more characters or reusable groups. The incoming bank's roles come first; this bank's slots number on after them.
- Role names must be unique (ignoring case) and can't contain a colon.

**Dialogue**

- One line per turn: `RoleName: text`. Role names in the script ignore case.
- A line starting with an unknown single-word role (e.g. `ryan_05: …`) stops with an error listing the roles. Other lines without a role continue the previous speaker.
- The model loads once for the whole script, and each voice is prepared once and reused.

| Pause setting | Effect |
|---|---|
| `line_pause` | Silence between lines by the same speaker. |
| `speaker_change_pause` | Silence when the speaker changes. |
| `sentence_pause` | If > 0, split lines at sentence ends and add this silence. |
| `comma_pause` | If > 0, also split at commas. |

Splitting changes how sentences flow into each other, so leave the last two at 0 unless you need longer pauses.

**Outputs**

- `audio`: the full mixed dialogue.
- `stem_1` … `stem_8`: one track per Role Bank slot, each the same length as the mix and silent while others speak. They stay in sync with each other and with video, e.g. for driving one character's lip-sync.
- `roles`: which role is on which stem.
- `stem_name_1` … `stem_name_8`: `stem_prefix` (default `audio/`) plus that stem's role name. Connect to Save Audio's `filename_prefix` so each stem saves as `audio/<role>_0000N`.

Roles past slot 8 are in the mix but get no stem of their own; `roles` lists them.

Voice Clone has the same `line_pause`, `sentence_pause` and `comma_pause` settings for single-voice narration. With all three at 0 it behaves as a plain single generation.

### Choosing a mode

**`subprocess` (default).** Each run starts the TTS environment, generates, and exits. VRAM is always freed afterwards. Expect roughly 10 seconds per run for model loading.

**`service`.** Runs Qwen3-TTS in the background with the model kept loaded, so repeated runs are fast. ComfyUI can't unload a model held by another process, so the service frees its own VRAM:

- `unload_after` frees it after a run.
- The model is released after 5 idle minutes. Change this with `QWEN_TTS_IDLE_SECONDS`; `0` disables it.
- `POST /unload` frees it on demand.

The service holds one model at a time, so switching between node types reloads it.

## Optional: run as a service (Linux, systemd)

Copy `qwen3-tts.service.example` to `/etc/systemd/system/qwen3-tts.service`, then edit:

- `User=` to your username
- the `ExecStart=` paths to your `<TTS_ENV>` and `<COMFYUI>` folders

```
sudo systemctl daemon-reload
sudo systemctl enable --now qwen3-tts.service
curl -s http://127.0.0.1:8190/health
```

The health check should return `{"ok": true, ...}`. Set the nodes' `mode` to `service`.

The service uses `HF_HUB_OFFLINE=1`, so it never downloads anything. Models must already be in place (step 3).

## Audio formats

- Between nodes, audio is uncompressed. The bridge's temporary files are WAV and are deleted after each run.
- Voice references are small (about 0.7 MB for 15 s), so WAV is fine. FLAC also works.
- ComfyUI's Save Audio writes FLAC, which is a good master format.
- Encode lossy formats (MP3, Opus) once, from the master, for playback or delivery. Don't feed lossy audio back into cloning.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `venv python not found` | Set `QWEN_TTS_PYTHON` to `<TTS_ENV>/bin/python` (step 5). |
| `service not reachable` | The service isn't running. Check `systemctl status qwen3-tts.service`, or switch to `subprocess`. |
| `no matching model found` | The model isn't at `models/qwen-tts/Qwen/<model>`. Check the `Qwen/` level. |
| Clone speaks extra words before the line | `ref_text` doesn't match the reference audio word for word. |
| Garbled audio | Check that `<TTS_ENV>` has `transformers==4.57.3`. Use a full sentence with the language set explicitly. |
| Values in the wrong fields after an update | The workflow was saved with an older version. Re-add the node. |
| Out of memory | Lower `max_new_tokens`, turn on `free_comfy_vram_first`, or use a 0.6B model. The node error and the service log show peak VRAM. |
| Any other error | The node shows the last lines of the worker's output. For service mode, see `journalctl -u qwen3-tts.service`. |

## Limitations

- One TTS job at a time in service mode.
- Dialogue outputs up to 8 separate stems.
- Load Voice's dropdown reflects the voices on disk as of the last node-definition reload; `voice_path` always reads the current state.

## License

Node code: Apache License 2.0; see `LICENSE`.

Qwen3-TTS model weights are covered by the Qwen team's own license. Review it before commercial use: https://github.com/QwenLM/Qwen3-TTS
