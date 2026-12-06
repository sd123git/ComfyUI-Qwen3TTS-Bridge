"""
Qwen3-TTS Bridge for ComfyUI.

Runs Qwen3-TTS in a separate venv (transformers 4.57.x) so ComfyUI's own
transformers 5.x is never touched. The nodes only bridge: they send jobs to
tts_worker.py and return AUDIO.

Generation nodes
  Qwen3-TTS Bridge (external venv)  Custom Voice: preset speakers        (*-CustomVoice)
  Qwen3-TTS Bridge: Voice Design     voice from a description             (*-VoiceDesign)
  Qwen3-TTS Bridge: Voice Clone      voice from reference audio           (*-Base)
  Qwen3-TTS Bridge: Dialogue         multi-character script with pauses   (*-Base)

Voice nodes
  Qwen3-TTS Bridge: Make Voice   reference audio + its transcript -> VOICE (optionally saved)
  Qwen3-TTS Bridge: Load Voice   saved voice from models/qwen-tts/voices -> VOICE
  Qwen3-TTS Bridge: Role Bank    up to 8 named VOICEs -> ROLE BANK for Dialogue

Modes
  subprocess : starts the worker per run; VRAM is always freed on exit.
  service    : uses the running qwen3-tts service; the model stays loaded between runs
               unless unload_after is on.

Models: <ComfyUI>/models/qwen-tts/Qwen/<model folder>
Voices: <ComfyUI>/models/qwen-tts/voices/<name>.wav + <name>.txt (transcript)
Set QWEN_TTS_PYTHON in ComfyUI's environment to the TTS venv's python.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request
import uuid
import wave

import numpy as np
import torch

import folder_paths

QWEN_PY = os.environ.get("QWEN_TTS_PYTHON", os.path.expanduser("~/qwen3-tts-env/bin/python"))
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tts_worker.py")
QWEN_DIR = os.path.join(folder_paths.models_dir, "qwen-tts")
MODELS_DIR = os.path.join(QWEN_DIR, "Qwen")
VOICES_DIR = os.path.join(QWEN_DIR, "voices")
DEFAULT_URL = "http://127.0.0.1:8190"
TIMEOUT = 3600
NONE_FOUND = "(no matching model found)"
NO_VOICES = "(no saved voices)"

VOICE_TYPE = "QWEN3_BRIDGE_VOICE"
ROLE_BANK_TYPE = "QWEN3_BRIDGE_ROLE_BANK"
CATEGORY = "audio/qwen3-tts-bridge"

LANGUAGES = ["English", "Chinese", "Japanese", "Korean", "German", "French",
             "Russian", "Portuguese", "Spanish", "Italian", "Auto"]
# Preset speakers of the official CustomVoice models (model card).
SPEAKERS = ["Ryan", "Aiden", "Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric",
            "Ono_Anna", "Sohee", "custom"]
SAMPLING_KEYS = ("max_new_tokens", "top_p", "top_k", "temperature", "repetition_penalty")
DEFAULT_TEXT = "She said she would be here by noon, but the train was running late."


# ---------- models and voices on disk ----------

def _list_models(task):
    def match(name):
        n = name.lower()
        if task == "custom":
            return "customvoice" in n
        if task == "design":
            return "voicedesign" in n
        return n.endswith("-base")
    try:
        names = [d for d in os.listdir(MODELS_DIR)
                 if os.path.isdir(os.path.join(MODELS_DIR, d)) and match(d)]
    except FileNotFoundError:
        names = []
    names.sort(key=lambda d: (0 if "1.7b" in d.lower() else 1, d))  # larger model first
    return names or [NONE_FOUND]


def _model_dir(model, model_path=""):
    if model_path and model_path.strip():
        return model_path.strip()
    if not model or model == NONE_FOUND:
        raise ValueError(f"Qwen3-TTS Bridge: no matching model found in {MODELS_DIR}")
    return os.path.join(MODELS_DIR, model)


AUDIO_EXTS = (".wav", ".flac")  # lossless only: lossy artifacts get cloned into the voice


def _list_voices():
    """Library voices by file name, then voices in ComfyUI's input folder by relative path
    (e.g. 'Betty/Betty_02.wav'). In input/, only audio with a same-name .txt transcript counts
    as a voice, so ordinary audio files don't flood the list."""
    try:
        names = sorted(f for f in os.listdir(VOICES_DIR) if f.lower().endswith(AUDIO_EXTS))
    except FileNotFoundError:
        names = []
    input_dir = folder_paths.get_input_directory()
    found = []
    for root, dirs, files in os.walk(input_dir):
        depth = os.path.relpath(root, input_dir).count(os.sep)
        dirs[:] = [d for d in dirs if not d.startswith(".")] if depth < 3 else []
        lower = {f.lower() for f in files}
        for f in files:
            if f.lower().endswith(AUDIO_EXTS) and os.path.splitext(f)[0].lower() + ".txt" in lower:
                found.append(os.path.relpath(os.path.join(root, f), input_dir).replace(os.sep, "/"))
    names += sorted(found, key=str.lower)
    return names or [NO_VOICES]


def _safe_name(name):
    name = re.sub(r"[^\w\- ]", "_", (name or "").strip()).strip()
    return name or "voice"


# ---------- audio helpers ----------

def _temp_dir():
    d = folder_paths.get_temp_directory()
    os.makedirs(d, exist_ok=True)
    return d


def _load_wav_np(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        channels = w.getnchannels()
        frames = w.readframes(w.getnframes())
    data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    return data.reshape(-1, channels).T, sr  # [C, T]


def _load_audio_any(path):
    """WAV or FLAC -> float32 [C, T]. Uses soundfile when ComfyUI has it, so 24-bit and float WAVs work."""
    try:
        import soundfile as sf
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        return data.T, sr
    except ImportError:
        pass
    if path.lower().endswith(".wav"):
        return _load_wav_np(path)
    import torchaudio
    wav, sr = torchaudio.load(path)
    return wav.numpy(), sr


def _to_audio(data, sr):
    return {"waveform": torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32)).unsqueeze(0),
            "sample_rate": int(sr)}


def _prepare_ref(audio, max_seconds):
    """ComfyUI AUDIO -> (mono int16 PCM trimmed to max_seconds, sample rate, original seconds)."""
    wav = audio["waveform"]
    if wav.dim() == 3:
        wav = wav[0]
    mono = wav.float().mean(dim=0).clamp(-1.0, 1.0).cpu().numpy()
    sr = int(audio["sample_rate"])
    original = len(mono) / float(sr)
    if max_seconds and max_seconds > 0:
        mono = mono[: int(max_seconds * sr)]
    return (mono * 32767.0).astype(np.int16), sr, original


def _save_pcm(pcm, sr, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def _roots():
    """Folders voices may be read from or saved to: ComfyUI's input folder and the voice library."""
    return [os.path.realpath(folder_paths.get_input_directory()), os.path.realpath(VOICES_DIR)]


def _inside_roots(path):
    rp = os.path.realpath(path)
    return any(rp == r or rp.startswith(r + os.sep) for r in _roots())


def _ci_join(base, rel):
    """Join rel onto base, reusing existing folders whose names differ only in case,
    so 'george' lands in an existing 'George' folder instead of making a second one."""
    cur = base
    for part in [p for p in re.split(r"[\\/]+", rel) if p not in ("", ".")]:
        nxt = os.path.join(cur, part)
        if part != ".." and not os.path.exists(nxt):
            try:
                for f in os.listdir(cur):
                    if f.lower() == part.lower() and os.path.isdir(os.path.join(cur, f)):
                        nxt = os.path.join(cur, f)
                        break
            except (FileNotFoundError, NotADirectoryError):
                pass
        cur = nxt
    return cur


def _find_audio(folder, stem):
    """stem.wav / stem.flac in folder (or the exact file if stem has an extension), case-insensitive."""
    names = [stem] if stem.lower().endswith(AUDIO_EXTS) else [stem + e for e in AUDIO_EXTS]
    try:
        listing = os.listdir(folder)
    except (FileNotFoundError, NotADirectoryError):
        return None
    for n in names:
        if n in listing and os.path.isfile(os.path.join(folder, n)):
            return os.path.join(folder, n)
        for f in listing:
            if f.lower() == n.lower():
                return os.path.join(folder, f)
    return None


def _resolve_voice_path(p):
    """A voice by absolute path, or relative to input/ then the voice library. Extension optional."""
    p = (p or "").strip()
    if not p:
        return None
    roots = [os.sep] if os.path.isabs(p) else [folder_paths.get_input_directory(), VOICES_DIR]
    for root in roots:
        folder = _ci_join(root, os.path.dirname(p))
        found = _find_audio(folder, os.path.basename(p))
        if found:
            if not _inside_roots(found):
                raise ValueError(f"Qwen3-TTS Bridge: {p} is outside the input folder and the voice library")
            return found
    raise ValueError(f"Qwen3-TTS Bridge: voice '{p}' not found in {folder_paths.get_input_directory()} "
                     f"or {VOICES_DIR}")


def _save_folder(save_dir):
    """Empty = voice library; otherwise relative to input/ (or absolute inside input/ or the library)."""
    save_dir = (save_dir or "").strip()
    if not save_dir:
        return VOICES_DIR
    root = os.sep if os.path.isabs(save_dir) else folder_paths.get_input_directory()
    folder = _ci_join(root, save_dir)
    if not _inside_roots(folder):
        raise ValueError(f"Qwen3-TTS Bridge: save_dir '{save_dir}' is outside the input folder and the voice library")
    return folder


def _pick_name(folder, name, increment):
    """Case-insensitive naming. overwrite reuses an existing file's casing; increment strips a
    trailing _NN from the name and takes the next free number for that base."""
    name = _safe_name(name)
    try:
        stems = [os.path.splitext(f)[0] for f in os.listdir(folder) if f.lower().endswith(AUDIO_EXTS)]
    except FileNotFoundError:
        stems = []
    if not increment:
        for s in stems:
            if s.lower() == name.lower():
                return s
        return name
    m = re.match(r"^(.*?)_(\d{2,})$", name)
    base = m.group(1) if m else name
    pat = re.compile(re.escape(base.lower()) + r"_(\d{2,})$")
    best, casing = 0, base
    for s in stems:
        pm = pat.match(s.lower())
        if pm and int(pm.group(1)) >= best:
            best, casing = int(pm.group(1)), s[: len(base)]
    return f"{casing}_{best + 1:02d}"


def _voice_from_audio(audio, ref_text, x_vector_only, max_seconds, name="", save=False, increment=False,
                      save_dir=""):
    pcm, sr, original = _prepare_ref(audio, max_seconds)
    kept = len(pcm) / float(sr)
    if kept < original - 0.05 and ref_text.strip() and not x_vector_only:
        raise ValueError(
            f"Qwen3-TTS Bridge: the reference is {original:.1f}s but ref_max_seconds is {max_seconds:g}. "
            "Trimming would cut words the transcript still contains, and the clone would then speak "
            "the leftover transcript. Set ref_max_seconds to 0, or use a shorter clip or shorter text.")
    if kept > 20:
        print(f"[Qwen3-TTS Bridge] note: {kept:.1f}s reference; 5-15 s usually clones best")
    final = _safe_name(name)
    if save:
        folder = _save_folder(save_dir)
        os.makedirs(folder, exist_ok=True)
        final = _pick_name(folder, final, increment)
        base = os.path.join(folder, final)
        path = base + ".wav"
        with open(base + ".txt", "w", encoding="utf-8") as f:
            f.write(ref_text.strip())
    else:
        digest = hashlib.sha1(pcm.tobytes() + str(sr).encode()).hexdigest()[:16]
        path = os.path.join(_temp_dir(), f"qwen3_voice_{digest}.wav")
    _save_pcm(pcm, sr, path)
    return {"name": final, "ref_audio": path, "ref_text": ref_text.strip(),
            "x_vector_only": bool(x_vector_only), "seconds": len(pcm) / float(sr)}


# ---------- dispatch to the worker ----------

def _clean_env():
    # Keep ComfyUI's Python settings from leaking into the worker's venv.
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "PIP_CONSTRAINT")}
    env["HF_HUB_OFFLINE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _via_subprocess(req):
    if not os.path.exists(QWEN_PY):
        raise RuntimeError(f"Qwen3-TTS Bridge: venv python not found at {QWEN_PY} (set QWEN_TTS_PYTHON)")
    job = os.path.join(_temp_dir(), f"qwen3_job_{uuid.uuid4().hex}.json")
    with open(job, "w", encoding="utf-8") as f:
        json.dump(req, f, ensure_ascii=False)
    try:
        proc = subprocess.run([QWEN_PY, WORKER, "--job", job], capture_output=True, text=True,
                              timeout=TIMEOUT, env=_clean_env())
    finally:
        try:
            os.remove(job)
        except OSError:
            pass
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-2000:]
        raise RuntimeError(f"Qwen3-TTS Bridge: worker failed (exit {proc.returncode}):\n{tail}")
    lines = [l for l in (proc.stdout or "").splitlines() if l.strip()]
    try:
        return json.loads(lines[-1])
    except (IndexError, json.JSONDecodeError):
        raise RuntimeError("Qwen3-TTS Bridge: could not read the worker's result:\n"
                           + (proc.stdout or "")[-1000:])


def _via_service(url, req):
    data = json.dumps(req, ensure_ascii=False).encode()
    request = urllib.request.Request(url.rstrip("/") + "/generate", data=data,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as resp:
            return json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read()).get("error", "")
        except Exception:
            detail = str(e)
        raise RuntimeError(f"Qwen3-TTS Bridge: service error: {detail}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"Qwen3-TTS Bridge: service not reachable at {url} ({e.reason}). "
                           f"Start qwen3-tts.service or switch mode to subprocess.")


def _dispatch(req, kw):
    if kw.get("free_comfy_vram_first"):
        import comfy.model_management as mm
        mm.unload_all_models()
        mm.soft_empty_cache()
    if kw.get("mode") == "service":
        return _via_service(kw.get("service_url") or DEFAULT_URL, req)
    return _via_subprocess(req)


def _base_req(task, kw):
    req = {
        "task": task,
        "model": _model_dir(kw.get("model"), kw.get("model_path", "")),
        "language": kw.get("language", "English"),
        "dtype": kw.get("precision", "bf16"),
        "attn": "sdpa",
        "unload_after": kw.get("unload_after", True),
        "seed": kw.get("seed", 0),
    }
    for k in SAMPLING_KEYS:
        if kw.get(k) is not None:
            req[k] = kw[k]
    return req


def _run_segments(segments, kw, line_pause, speaker_change_pause):
    """Generate cloned segments in one worker job and lay them on a timeline.

    segments: [(line_index, role, text, pause_after_within_line, voice)]
    Returns (mix [T], {role: stem [T]}, sample_rate). Stems are time-aligned with the mix,
    silent wherever another role speaks.
    """
    out_dir = os.path.join(_temp_dir(), f"qwen3_segments_{uuid.uuid4().hex}")
    os.makedirs(out_dir, exist_ok=True)
    req = _base_req("dialogue", kw)
    req["out_dir"] = out_dir
    req["lines"] = [{"text": t, "ref_audio": v["ref_audio"], "ref_text": v["ref_text"],
                     "x_vector_only": v["x_vector_only"]} for (_, _, t, _, v) in segments]
    try:
        res = _dispatch(req, kw)
        paths = res.get("paths") or []
        if len(paths) != len(segments):
            raise RuntimeError(f"Qwen3-TTS Bridge: expected {len(segments)} segments, got {len(paths)}")
        timeline, cursor, sr = [], 0, None
        for k, (li, role, _, pause, _) in enumerate(segments):
            data, s = _load_wav_np(paths[k])
            sr = sr or s
            mono = data.mean(axis=0)
            timeline.append((cursor, mono, role))
            cursor += len(mono)
            if k + 1 < len(segments):
                nli, nrole = segments[k + 1][0], segments[k + 1][1]
                gap = pause if nli == li else (speaker_change_pause if nrole != role else line_pause)
                cursor += int(round(max(gap, 0.0) * sr))
        mix = np.zeros(cursor, dtype=np.float32)
        stems = {}
        for start, mono, role in timeline:
            mix[start:start + len(mono)] += mono
            stems.setdefault(role, np.zeros(cursor, dtype=np.float32))[start:start + len(mono)] += mono
        return mix, stems, sr
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


def _single(task, kw, **fields):
    if not (kw.get("text") or "").strip():
        raise ValueError("Qwen3-TTS Bridge: text is empty")
    out = os.path.join(_temp_dir(), f"qwen3_tts_{uuid.uuid4().hex}.wav")
    req = _base_req(task, kw)
    req.update(text=kw["text"], out=out, **fields)
    try:
        _dispatch(req, kw)
        if not os.path.exists(out):
            raise RuntimeError(f"Qwen3-TTS Bridge: worker reported success but {out} is missing")
        return _to_audio(*_load_wav_np(out))
    finally:
        try:
            os.remove(out)
        except OSError:
            pass


# ---------- shared inputs ----------

def _model_input(task):
    models = _list_models(task)
    kind = {"custom": "CustomVoice", "design": "VoiceDesign"}.get(task, "Base")
    return (models, {"default": models[0],
                     "tooltip": f"{kind} models found in {MODELS_DIR}. 1.7B: better quality; 0.6B: faster, less VRAM."})


def _run_inputs():
    return {
        "language": (LANGUAGES, {"default": "English",
                                 "tooltip": "Set it explicitly; Auto can give odd accents."}),
        "mode": (["subprocess", "service"], {"default": "subprocess",
                 "tooltip": "subprocess: load per run, always frees VRAM. service: use the running qwen3-tts service."}),
        "unload_after": ("BOOLEAN", {"default": True,
                         "tooltip": "Service mode: free the TTS model's VRAM after this run. Subprocess mode always frees it."}),
        "free_comfy_vram_first": ("BOOLEAN", {"default": False,
                                  "tooltip": "Unload ComfyUI's own models before TTS runs, to make room on the GPU."}),
        "precision": (["bf16", "fp32"], {"default": "bf16"}),
        "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True,
                         "tooltip": "Fixed seed = repeatable delivery for the same text and voice."}),
    }


def _sampling_inputs():
    return {
        "max_new_tokens": ("INT", {"default": 2048, "min": 64, "max": 8192, "step": 64,
                                   "tooltip": "Cap on generated audio tokens (about 12 per second of speech). "
                                              "Stops runaway generation."}),
        "top_p": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.05}),
        "top_k": ("INT", {"default": 20, "min": 0, "max": 200}),
        "temperature": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 2.0, "step": 0.05,
                                  "tooltip": "Lower = steadier, flatter delivery. Higher = more varied."}),
        "repetition_penalty": ("FLOAT", {"default": 1.05, "min": 1.0, "max": 2.0, "step": 0.01}),
        "model_path": ("STRING", {"default": "", "tooltip": "Overrides the model dropdown when set."}),
        "service_url": ("STRING", {"default": DEFAULT_URL}),
    }


# ---------- generation nodes ----------

class QwenTTSBridge:
    """Custom Voice: preset speakers. Class name kept from v0.1 so saved workflows still find it."""

    @classmethod
    def INPUT_TYPES(cls):
        req = {
            "text": ("STRING", {"multiline": True, "default": DEFAULT_TEXT}),
            "speaker": (SPEAKERS, {"default": "Ryan",
                                   "tooltip": "Preset speaker. Pick 'custom' to type a fine-tuned speaker name below."}),
            "model": _model_input("custom"),
        }
        req.update(_run_inputs())
        opt = {
            "instruct": ("STRING", {"multiline": True, "default": "",
                                    "tooltip": "Optional style instruction, e.g. 'Very happy.'"}),
            "custom_speaker": ("STRING", {"default": "", "tooltip": "Used when speaker is 'custom'."}),
        }
        opt.update(_sampling_inputs())
        return {"required": req, "optional": opt}

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "text")
    OUTPUT_TOOLTIPS = ("Generated speech.",
                       "The text spoken, for wiring straight into Make Voice as the transcript.")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, **kw):
        speaker = kw.get("speaker", "Ryan")
        if speaker == "custom":
            speaker = (kw.get("custom_speaker") or "").strip()
            if not speaker:
                raise ValueError("Qwen3-TTS Bridge: speaker is 'custom' but custom_speaker is empty")
        return (_single("custom", kw, speaker=speaker, instruct=kw.get("instruct", "")), kw.get("text", ""))


class QwenTTSBridgeVoiceDesign:
    @classmethod
    def INPUT_TYPES(cls):
        req = {
            "text": ("STRING", {"multiline": True, "default": DEFAULT_TEXT}),
            "voice_description": ("STRING", {"multiline": True,
                                             "default": "A calm, warm middle-aged male voice with a slight rasp.",
                                             "tooltip": "Describe the voice: age, gender, tone, pace, accent, emotion."}),
            "model": _model_input("design"),
        }
        req.update(_run_inputs())
        return {"required": req, "optional": _sampling_inputs()}

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "text")
    OUTPUT_TOOLTIPS = ("Generated speech.",
                       "The text spoken, for wiring straight into Make Voice as the transcript.")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, **kw):
        desc = (kw.get("voice_description") or "").strip()
        if not desc:
            raise ValueError("Qwen3-TTS Bridge: voice_description is empty")
        return (_single("design", kw, instruct=desc), kw.get("text", ""))


class QwenTTSBridgeVoiceClone:
    @classmethod
    def INPUT_TYPES(cls):
        req = {
            "text": ("STRING", {"multiline": True, "default": DEFAULT_TEXT}),
            "model": _model_input("clone"),
        }
        req.update(_run_inputs())
        opt = {
            "voice": (VOICE_TYPE, {"tooltip": "From Make Voice or Load Voice. Takes priority over ref_audio."}),
            "ref_audio": ("AUDIO", {"tooltip": "5-15 s of clean speech, if no voice is connected."}),
            "ref_text": ("STRING", {"multiline": True, "default": "",
                                    "tooltip": "The exact words spoken in ref_audio."}),
            "x_vector_only": ("BOOLEAN", {"default": False,
                                          "tooltip": "Speaker embedding only; no ref_text needed, lower quality."}),
            "ref_max_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 60.0, "step": 0.5,
                                          "tooltip": "Trim ref_audio to this length. 0 = no trim. With a transcript, "
                                                     "trimming is refused if it would cut words."}),
        }
        opt.update(_sampling_inputs())
        # Appended last so saved v0.3 workflows keep their widget positions.
        opt.update({
            "line_pause": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 10.0, "step": 0.05,
                                     "tooltip": "If > 0, each line of text is generated separately with this silence between."}),
            "sentence_pause": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 5.0, "step": 0.05,
                                         "tooltip": "If > 0, split at sentence ends and add this silence."}),
            "comma_pause": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 5.0, "step": 0.05,
                                      "tooltip": "If > 0, also split at commas and add this silence."}),
        })
        return {"required": req, "optional": opt}

    RETURN_TYPES = ("AUDIO",)
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, **kw):
        voice = kw.get("voice")
        if voice is None:
            if kw.get("ref_audio") is None:
                raise ValueError("Qwen3-TTS Bridge: connect a voice, or ref_audio with its ref_text")
            if not kw.get("x_vector_only") and not (kw.get("ref_text") or "").strip():
                raise ValueError("Qwen3-TTS Bridge: ref_text is empty. Enter the words spoken in "
                                 "ref_audio, or turn on x_vector_only.")
            voice = _voice_from_audio(kw["ref_audio"], kw.get("ref_text", ""), kw.get("x_vector_only", False),
                                      kw.get("ref_max_seconds", 0.0))

        lp, sp, cp = kw.get("line_pause", 0.0), kw.get("sentence_pause", 0.0), kw.get("comma_pause", 0.0)
        if lp <= 0 and sp <= 0 and cp <= 0:
            return (_single("clone", kw, ref_audio=voice["ref_audio"], ref_text=voice["ref_text"],
                            x_vector_only=voice["x_vector_only"]),)

        lines = [l.strip() for l in (kw.get("text") or "").splitlines() if l.strip()]
        if not lines:
            raise ValueError("Qwen3-TTS Bridge: text is empty")
        segments = [(li, "voice", t, p, voice)
                    for li, line in enumerate(lines) for t, p in _split_fragments(line, sp, cp)]
        mix, _, sr = _run_segments(segments, kw, lp, lp)
        return (_to_audio(mix[None, :], sr),)


# ---------- voice nodes ----------

class QwenTTSBridgeMakeVoice:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO", {"tooltip": "Clean speech, ideally 5-15 s. Voice Design output works well."}),
                "ref_text": ("STRING", {"multiline": True, "default": "",
                                        "tooltip": "The exact words spoken in the audio."}),
                "name": ("STRING", {"default": "my_voice"}),
                "save_to_library": ("BOOLEAN", {"default": False,
                                    "tooltip": f"Save to {VOICES_DIR} for Load Voice."}),
                "x_vector_only": ("BOOLEAN", {"default": False}),
                "ref_max_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 60.0, "step": 0.5,
                                              "tooltip": "Trim to this length. 0 = no trim. With a transcript, "
                                                         "trimming is refused if it would cut words."}),
                "on_existing": (["increment", "overwrite"], {"default": "increment",
                                "tooltip": "increment: name_01, name_02, ... (a trailing _NN in the name is replaced). "
                                           "overwrite: replace name.wav. Both ignore upper/lower case."}),
            },
            "optional": {
                "save_dir": ("STRING", {"default": "",
                             "tooltip": "Empty = voice library. Otherwise a folder inside ComfyUI's input folder, "
                                        "e.g. 'voices/user123'."}),
            },
        }

    RETURN_TYPES = (VOICE_TYPE, "STRING", "AUDIO")
    RETURN_NAMES = ("voice", "saved_name", "audio")
    OUTPUT_TOOLTIPS = ("The voice, for Voice Clone or Role Bank.",
                       "Where it was saved, as a path Load Voice's voice_path accepts.",
                       "The reference exactly as saved, for a Preview Audio node.")
    OUTPUT_NODE = True  # runs on its own, without a downstream node
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, audio, ref_text, name, save_to_library, x_vector_only, ref_max_seconds,
            on_existing="increment", save_dir=""):
        if not x_vector_only and not ref_text.strip():
            raise ValueError("Qwen3-TTS Bridge: ref_text is empty. Enter the words spoken in the audio, "
                             "or turn on x_vector_only.")
        voice = _voice_from_audio(audio, ref_text, x_vector_only, ref_max_seconds, name, save_to_library,
                                  increment=(on_existing == "increment"), save_dir=save_dir)
        saved = ""
        if save_to_library:
            if save_dir.strip():  # report the folder as it exists on disk, with its real casing
                folder = os.path.relpath(os.path.dirname(voice["ref_audio"]), folder_paths.get_input_directory())
                saved = os.path.join(folder, voice["name"])
            else:
                saved = voice["name"]
        print(f"[Qwen3-TTS Bridge] voice '{voice['name']}': {voice['seconds']:.1f}s reference"
              + (f", saved to {voice['ref_audio']}" if save_to_library else ""))

        return (voice, saved, _to_audio(*_load_audio_any(voice["ref_audio"])))


class QwenTTSBridgeLoadVoice:
    @classmethod
    def INPUT_TYPES(cls):
        voices = _list_voices()
        return {
            "required": {"voice_file": (voices, {"default": voices[0],
                         "tooltip": "Library voices by name, then voices in ComfyUI's input folder by path. "
                                    "The list updates when ComfyUI reloads node definitions; "
                                    "voice_path always reads what is on disk now."})},
            "optional": {"voice_path": ("STRING", {"default": "",
                         "tooltip": "Overrides the dropdown. A voice name or .wav path, relative to ComfyUI's input "
                                    "folder or the voice library, e.g. 'voices/user123/ryan_amazed'. "
                                    "Case-insensitive; always reads what is on disk now."})},
        }

    RETURN_TYPES = (VOICE_TYPE, "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("voice", "audio", "ref_text", "name")
    OUTPUT_TOOLTIPS = ("The voice, for Voice Clone or Role Bank.",
                       "The reference audio, for a Preview Audio node.",
                       "The transcript saved with the voice.",
                       "The voice's name, for a Role Bank role_name input.")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    @classmethod
    def VALIDATE_INPUTS(cls, voice_file):
        # Skips the dropdown's built-in "value not in list" check, so a stale list never blocks a run.
        return True

    @staticmethod
    def _path(voice_file, voice_path):
        found = _resolve_voice_path(voice_path)
        if found:
            return found
        if voice_file == NO_VOICES:
            raise ValueError(f"Qwen3-TTS Bridge: no saved voices in {VOICES_DIR}; set voice_path")
        # Plain names are library voices; 'Folder/name.wav' entries are in the input folder.
        found = None if "/" in voice_file else _find_audio(VOICES_DIR, voice_file)
        return found or _resolve_voice_path(voice_file)

    @classmethod
    def IS_CHANGED(cls, voice_file, voice_path=""):
        try:
            path = cls._path(voice_file, voice_path)
        except ValueError:
            return float("nan")  # always re-run, so the error shows
        txt = os.path.splitext(path)[0] + ".txt"
        return (path,) + tuple(os.path.getmtime(p) if os.path.exists(p) else 0 for p in (path, txt))

    def run(self, voice_file, voice_path=""):
        path = self._path(voice_file, voice_path)
        voice_file = os.path.basename(path)
        txt = os.path.splitext(path)[0] + ".txt"
        ref_text = ""
        if os.path.exists(txt):
            with open(txt, encoding="utf-8") as f:
                ref_text = f.read().strip()
        x_only = not ref_text
        if x_only:
            print(f"[Qwen3-TTS Bridge] {voice_file}: no transcript found, using x_vector_only")
        data, sr = _load_audio_any(path)
        voice = {"name": os.path.splitext(voice_file)[0], "ref_audio": path, "ref_text": ref_text,
                 "x_vector_only": x_only, "seconds": data.shape[1] / float(sr)}
        return (voice, _to_audio(data, sr), ref_text, voice["name"])


class QwenTTSBridgeRoleBank:
    @classmethod
    def INPUT_TYPES(cls):
        # role_bank is a socket, not a widget, so adding it doesn't shift saved widget values.
        opt = {"role_bank": (ROLE_BANK_TYPE, {"tooltip": "Optional: chain another Role Bank in. "
                                                         "Its roles come first; this bank's slots follow."})}
        for i in range(1, 9):
            opt[f"role_name_{i}"] = ("STRING", {"default": f"Role{i}",
                                     "tooltip": f"Leave as Role{i} (or empty) to use the connected voice's name; "
                                                "type anything else to override it."})
            opt[f"voice_{i}"] = (VOICE_TYPE,)
        return {"required": {}, "optional": opt}

    RETURN_TYPES = (ROLE_BANK_TYPE,)
    RETURN_NAMES = ("role_bank",)
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, **kw):
        bank = dict(kw.get("role_bank") or {})
        offset = max((v.get("slot", 0) for v in bank.values()), default=0)
        for i in range(1, 9):
            voice = kw.get(f"voice_{i}")
            if voice is None:
                continue
            name = (kw.get(f"role_name_{i}") or "").strip()
            if not name or re.fullmatch(r"role\d+", name, re.IGNORECASE):
                name = (voice.get("name") or "").strip() or f"Role{i}"
            if ":" in name or "：" in name:
                raise ValueError(f"Qwen3-TTS Bridge: role name '{name}' can't contain a colon")
            if name.lower() in (n.lower() for n in bank):
                raise ValueError(f"Qwen3-TTS Bridge: role name '{name}' is used twice")
            bank[name] = {**voice, "slot": offset + i}
        if not bank:
            raise ValueError("Qwen3-TTS Bridge: connect at least one voice to the role bank")
        return (bank,)


# ---------- dialogue ----------

_ROLE_RE = re.compile(r"^\s*([^:：]{1,40}?)\s*[:：]\s*(.+)$")
_SENT_END = ".!?。！？…"
_CJK_SENT = "。！？"
_COMMA = ",;，；、"
_CJK_COMMA = "，；、"


def _parse_script(script, bank):
    items, prev = [], None
    lookup = {k.lower(): k for k in bank}  # 'ryan:' matches role 'Ryan'
    for n, raw in enumerate(script.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        m = _ROLE_RE.match(line)
        role = lookup.get(m.group(1).strip().lower()) if m else None
        if role:
            prev = role
            items.append((prev, m.group(2).strip()))
        elif m and not re.search(r"\s", m.group(1).strip()):
            # 'ryan_amazed_04: ...' with no such role: stop, rather than have the previous
            # speaker read the name aloud. (Prefixes with spaces, like 'Then he said:', still
            # count as continuation text.)
            raise ValueError(f"Qwen3-TTS Bridge: script line {n} names '{m.group(1).strip()}', which isn't "
                             f"in the role bank. Roles: {', '.join(bank)}")
        elif prev is not None:
            if m:
                print(f"[Qwen3-TTS Bridge] script line {n}: '{m.group(1).strip()}' is not in the role bank; "
                      f"spoken by {prev}")
            items.append((prev, line))
        else:
            raise ValueError(f"Qwen3-TTS Bridge: script line {n} doesn't start with a known role. "
                             f"Roles: {', '.join(bank)}")
    if not items:
        raise ValueError("Qwen3-TTS Bridge: script is empty")
    return items


def _split_fragments(text, sentence_pause, comma_pause):
    """Split a line at sentence ends / commas when their pause is > 0.
    Returns [(fragment, pause_after)], last pause 0."""
    if sentence_pause <= 0 and comma_pause <= 0:
        return [(text, 0.0)]
    frags, buf = [], ""
    for i, ch in enumerate(text):
        buf += ch
        nxt = text[i + 1] if i + 1 < len(text) else ""
        ends = nxt == "" or nxt.isspace()
        pause = None
        if sentence_pause > 0 and ch in _SENT_END and nxt not in _SENT_END and (ch in _CJK_SENT or ends):
            pause = sentence_pause
        elif comma_pause > 0 and ch in _COMMA and (ch in _CJK_COMMA or ends):
            pause = comma_pause
        if pause is not None and buf.strip():
            frags.append((buf.strip(), pause))
            buf = ""
    if buf.strip():
        frags.append((buf.strip(), 0.0))
    if frags:
        frags[-1] = (frags[-1][0], 0.0)
    return frags or [(text, 0.0)]


class QwenTTSBridgeDialogue:
    @classmethod
    def INPUT_TYPES(cls):
        req = {
            "role_bank": (ROLE_BANK_TYPE,),
            "script": ("STRING", {"multiline": True,
                                  "default": "Role1: Hello there. How was the trip?\nRole2: Long. But worth it.",
                                  "tooltip": "One line per turn: 'RoleName: text'. Lines without a known role "
                                             "continue the previous speaker."}),
            "model": _model_input("clone"),
            "line_pause": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 10.0, "step": 0.05,
                                     "tooltip": "Silence between lines by the same speaker (seconds)."}),
            "speaker_change_pause": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 10.0, "step": 0.05,
                                               "tooltip": "Silence when the speaker changes (seconds)."}),
            "sentence_pause": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 5.0, "step": 0.05,
                                         "tooltip": "If > 0, split lines at sentence ends and add this silence. "
                                                    "Splitting can change the flow between sentences."}),
            "comma_pause": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 5.0, "step": 0.05,
                                      "tooltip": "If > 0, also split at commas and add this silence."}),
        }
        req.update(_run_inputs())
        opt = _sampling_inputs()
        # Appended last so saved workflows keep their widget positions.
        opt["stem_prefix"] = ("STRING", {"default": "audio/",
                              "tooltip": "Put in front of each stem_name output, for Save Audio's filename_prefix."})
        return {"required": req, "optional": opt}

    RETURN_TYPES = ("AUDIO",) + ("AUDIO",) * 8 + ("STRING",) + ("STRING",) * 8
    RETURN_NAMES = (("audio",) + tuple(f"stem_{i}" for i in range(1, 9)) + ("roles",)
                    + tuple(f"stem_name_{i}" for i in range(1, 9)))
    OUTPUT_TOOLTIPS = (("Full mixed dialogue.",)
                       + tuple(f"Role bank slot {i} only: same length as the mix, silent while others speak."
                               for i in range(1, 9))
                       + ("Which role is on which stem.",)
                       + tuple(f"stem_prefix + the role name on stem_{i}, for Save Audio's filename_prefix."
                               for i in range(1, 9)))
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, **kw):
        bank = kw["role_bank"]
        items = _parse_script(kw.get("script", ""), bank)
        segments = []  # (line index, role, text, pause after within the line, voice)
        for li, (role, text) in enumerate(items):
            for t, p in _split_fragments(text, kw.get("sentence_pause", 0.0), kw.get("comma_pause", 0.0)):
                segments.append((li, role, t, p, bank[role]))
        print(f"[Qwen3-TTS Bridge] dialogue: {len(items)} lines, {len(segments)} segments, "
              f"{len(set(s[1] for s in segments))} voices")

        mix, stems, sr = _run_segments(segments, kw, kw.get("line_pause", 0.4),
                                       kw.get("speaker_change_pause", 0.8))
        by_slot = {v.get("slot"): name for name, v in bank.items()}
        silent = np.zeros_like(mix)
        prefix = kw.get("stem_prefix", "audio/") or ""
        outs, labels, names = [], [], []
        for i in range(1, 9):
            name = by_slot.get(i)
            outs.append(_to_audio(stems.get(name, silent)[None, :], sr))
            names.append(prefix + _safe_name(name or f"stem_{i}"))
            if name:
                labels.append(f"stem_{i}: {name}")
        extra = sorted(s for s in by_slot if s > 8)
        if extra:
            labels.append("no stem output (only 8): " + ", ".join(by_slot[s] for s in extra))
        return (_to_audio(mix[None, :], sr), *outs, "\n".join(labels), *names)


NODE_CLASS_MAPPINGS = {
    "QwenTTSBridge": QwenTTSBridge,
    "QwenTTSBridgeVoiceDesign": QwenTTSBridgeVoiceDesign,
    "QwenTTSBridgeVoiceClone": QwenTTSBridgeVoiceClone,
    "QwenTTSBridgeMakeVoice": QwenTTSBridgeMakeVoice,
    "QwenTTSBridgeLoadVoice": QwenTTSBridgeLoadVoice,
    "QwenTTSBridgeRoleBank": QwenTTSBridgeRoleBank,
    "QwenTTSBridgeDialogue": QwenTTSBridgeDialogue,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "QwenTTSBridge": "Qwen3-TTS Bridge (external venv)",
    "QwenTTSBridgeVoiceDesign": "Qwen3-TTS Bridge: Voice Design",
    "QwenTTSBridgeVoiceClone": "Qwen3-TTS Bridge: Voice Clone",
    "QwenTTSBridgeMakeVoice": "Qwen3-TTS Bridge: Make Voice",
    "QwenTTSBridgeLoadVoice": "Qwen3-TTS Bridge: Load Voice",
    "QwenTTSBridgeRoleBank": "Qwen3-TTS Bridge: Role Bank",
    "QwenTTSBridgeDialogue": "Qwen3-TTS Bridge: Dialogue",
}
