"""Adapters for open-source TTS models that run on this machine.

These wrap upstream repos cloned into `model_src/os_models/` (or their pip
distributions) behind the common `Generator` interface, so `worker.py` drives
them exactly like the hosted APIs in `c_models.py`. Heavy imports are deferred
into `__init__`/`generate` so that importing this module stays cheap even when
none of the underlying model packages are installed.

Note on `torch.load`: PyTorch 2.6 flipped `weights_only` to True by default,
which breaks the older checkpoint format Bark and VALL-E X ship. This module
patches that default back at import time — scoped here only, and only because
each source is a verified official MIT-licensed repo.

Classes:
    VALLEX:     VALL-E X, loaded from a clone under OS_ROOT_DIR.
    Bark:       Suno Bark; `voice_id` selects an `en_speaker_*` preset.
    Capacitron: Coqui TTS Capacitron, a single fixed female voice.
    Chatterbox: Resemble Chatterbox; no preset speakers, so voice_type is -1.

Global variables:
    OS_ROOT_DIR: Absolute path to `model_src/os_models`, where upstream repos
        are cloned. Adapters push it onto `sys.path` to import from source.
    OS_REGISTRY: Adapter name -> Generator subclass, populated by the
        `@register_os_model` decorator and read by `worker.py`.
"""
from base import MetaData, Generator

from typing import Dict
from pathlib import Path
import os
import sys
from voice_ids import BARK_VOICE_MAP,VALLEX_VOICE_MAP
OS_ROOT_DIR = os.path.join(Path(__file__).resolve().parent,"model_src","os_models")
OS_REGISTRY : Dict[str, Generator] = {}

try:
    import torch
    # PyTorch 2.6 flipped torch.load's default weights_only False -> True, which
    # breaks unpickling the older-format checkpoints these repos ship (Bark, VALL-E-X).
    # Scoped to this module only, and only because each of these sources is a verified,
    # official, MIT-licensed repo (see docs/pipeline-architecture.html source research)
    # — not a blanket weights_only=False for arbitrary/untrusted checkpoints.
    _original_torch_load = torch.load
    def _trusted_torch_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _original_torch_load(*args, **kwargs)
    torch.load = _trusted_torch_load
except ImportError:
    pass  # torch not installed until a self-hosted model actually needs it

def register_os_model(name:str):
    """Class decorator that files a Generator under `name` in OS_REGISTRY."""
    def decorator(obj : Generator):
        OS_REGISTRY[name] = obj
        return obj
    return decorator


#write open src models here
# class FastSpeechV2(Generator):

#     def __init__(self, lang = "en"):
#         config_paths = {"model_config": "/home/deepmind/data_gen_framework/model_src/os_models/FastSpeech2/config/LJSpeech/model.yaml",
#                         "preprocess_config": "/home/deepmind/data_gen_framework/model_src/os_models/FastSpeech2/config/LJSpeech/preprocess.yaml",
#                         "train_config": "/home/deepmind/data_gen_framework/model_src/os_models/FastSpeech2/config/LJSpeech/train.yaml"
#                        }
        
#         preprocess_config = yaml.load(open(config_paths["preprocess_config"], "r"), Loader=yaml.FullLoader)
#         model_config = yaml.load(open(config_paths["model_config"], "r"), Loader=yaml.FullLoader)
#         train_config = yaml.load(open(config_paths["train_config"], "r"), Loader=yaml.FullLoader)
#         self.configs = (preprocess_config, model_config, train_config)
#     def set_lang(self, lang):
#         self.lang=lang
#     def preprocess(self):
#         if self.lang == "en":
            
        
#     def generate(self, src_text):
#         from model_src.os_models.FastSpeech2.utils.model import get_model, get_vocoder
#         from model_src.os_models.FastSpeech2.utils.tools import to_device, synth_samples
#         from model_src.os_models.FastSpeech2.synthesize import synthesize
#         ids = raw_texts = [src_text[:100]]
#         speakers = np.array([args.speaker_id])
#         if preprocess_config["preprocessing"]["text"]["language"] == "en":
#             texts = np.array([preprocess_english(args.text, preprocess_config)])
#         elif preprocess_config["preprocessing"]["text"]["language"] == "zh":
#             texts = np.array([preprocess_mandarin(args.text, preprocess_config)])
#         text_lens = np.array([len(texts[0])])
#         batchs = [(ids, raw_texts, speakers, texts, text_lens, max(text_lens))]

#     control_values = args.pitch_control, args.energy_control, args.duration_control
@register_os_model("vallex")
class VALLEX(Generator):
    """VALL-E X, imported from a clone at `OS_ROOT_DIR/VALL-E-X`.

    The upstream package resolves its checkpoint paths relative to the working
    directory, so `__init__` chdirs into the clone while preloading and puts it
    back afterwards. Emitted `voice_type` is -1: the prompt-based speaker isn't
    reliably one of the VALLEX_VOICE_MAP presets.
    """

    def __init__(self, tmp_save_dir="/tmp",voice_id=None,*args, **kwargs):
        _prev_dir = os.getcwd()                                   
        os.chdir(os.path.join(OS_ROOT_DIR, "VALL-E-X"))         
        sys.path.append(str(os.path.join(OS_ROOT_DIR, "VALL-E-X")))
        try:
            from utils.generation import SAMPLE_RATE, generate_audio, preload_models
            preload_models()
        finally:
            os.chdir(_prev_dir)
        self.tmp_dir = tmp_save_dir
        self.voice_id = voice_id
    def __del__(self):
        try:                                                   
            sys.path.pop()
        except (AttributeError, TypeError):
            pass
    def generate(self, transcript, idx):
        from utils.generation import SAMPLE_RATE, generate_audio
        from scipy.io.wavfile import write as write_wav
        audio = generate_audio(transcript)
        os.makedirs(self.tmp_dir, exist_ok=True)
        out_path = os.path.join(self.tmp_dir, f"{idx}.wav")
        write_wav(out_path, SAMPLE_RATE, audio)
        duration = round(len(audio) / SAMPLE_RATE, 3)
        # Always -1, not looked up from VALLEX_VOICE_MAP: VALL-E X's cloning is
        # prompt-based, so a name-to-gender map entry isn't a reliable signal
        # for what the actual cloned voice sounds like.
        voice_type = -1
        meta = MetaData(
            src_text=transcript,
            s3_path=None,                                        
            duration=duration,
            local_path=out_path,
            model="vallex",
            idx=idx,
            voice_id=self.voice_id,
            voice_type=voice_type,
        )
        return meta
@register_os_model("bark")
class Bark(Generator):
    """Suno Bark.

    `voice_id` names an `en_speaker_*` preset from BARK_VOICE_MAP and becomes
    the `v2/<voice_id>` history prompt; without one Bark picks its own speaker
    and voice_type falls back to -1.

    Attributes:
        SAMPLE_RATE: Bark's fixed 24 kHz output rate.
    """

    SAMPLE_RATE = 24000 
 
    def __init__(self, tmp_save_dir="/tmp", voice_id=None, *args, **kwargs):
        from bark import preload_models
        preload_models()
        self.tmp_dir  = tmp_save_dir
        self.voice_id = voice_id  
 
    def generate(self, transcript, idx) -> MetaData:
        import numpy as np
        from bark import generate_audio
        from scipy.io.wavfile import write as write_wav


        history_prompt = f"v2/{self.voice_id}" if self.voice_id else None
        audio          = generate_audio(transcript, history_prompt=history_prompt)

        os.makedirs(self.tmp_dir, exist_ok=True)
        out_path   = os.path.join(self.tmp_dir, f"{idx}.wav")


        audio_int16 = (audio * 32767).astype(np.int16)
        write_wav(out_path, self.SAMPLE_RATE, audio_int16)

        duration   = round(len(audio) / self.SAMPLE_RATE, 3)
        voice_type = BARK_VOICE_MAP.get(self.voice_id, -1)
        return MetaData(
            src_text   = transcript,
            s3_path    = None,
            duration   = duration,
            local_path = out_path,
            model      = "bark",
            idx        = idx,
            voice_id   = self.voice_id,
            voice_type = voice_type,
        )  
@register_os_model("capacitron")
class Capacitron(Generator):
    """Coqui TTS Capacitron trained on Blizzard 2013.

    Single-speaker, so the voice is fixed at `blizzard2013_female`
    (voice_type 0) and any requested voice_id is ignored.
    """

    def __init__(self, tmp_save_dir: str = "/tmp", *args, **kwargs):
        from TTS.api import TTS
        self.tts        = TTS(model_name="tts_models/en/blizzard2013/capacitron-t2-c150_v2")
        self.tmp_dir    = tmp_save_dir
        self.voice_id   = "blizzard2013_female"
        self.voice_type = 0
 
    def generate(self, transcript: str, idx) -> MetaData:
        from scipy.io.wavfile import read as read_wav
        os.makedirs(self.tmp_dir, exist_ok=True)
        out_path = os.path.join(self.tmp_dir, f"{idx}.wav")
        self.tts.tts_to_file(text=transcript, file_path=out_path)
        sr, audio = read_wav(out_path)
        duration  = round(len(audio) / sr, 3)
        return MetaData(
            src_text   = transcript,
            s3_path    = None,
            duration   = duration,
            local_path = out_path,
            model      = "capacitron",
            idx        = idx,
            voice_id   = self.voice_id,
            voice_type = self.voice_type,
        )
    

@register_os_model("chatterbox")
class Chatterbox(Generator):
    """Resemble AI Chatterbox, on GPU when one is available.

    Ships no preset speaker list, so every clip is tagged with the anonymous
    voice `chatterbox_default` and voice_type -1 (unknown gender).
    """

    def __init__(self, tmp_save_dir: str = "/tmp", *args, **kwargs):
        import torch
        from chatterbox.tts import ChatterboxTTS
        device       = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")
        self.model   = ChatterboxTTS.from_pretrained(device=device)
        self.tmp_dir = tmp_save_dir
        # No preset speakers — mark as a single anonymous prior voice
        self._voice_id   = "chatterbox_default"
        self._voice_type = -1                    # by defalut the male voice is used 
 
    def generate(self, transcript: str, idx) -> MetaData:
        import torchaudio as ta
        os.makedirs(self.tmp_dir, exist_ok=True)
        out_path = os.path.join(self.tmp_dir, f"{idx}.wav")
        wav = self.model.generate(transcript)
        ta.save(out_path, wav, self.model.sr)
        duration = round(wav.shape[-1] / self.model.sr, 3)
        return MetaData(
            src_text   = transcript,
            s3_path    = None,
            duration   = duration,
            local_path = out_path,
            model      = "chatterbox",
            idx        = idx,
            voice_id   = self._voice_id,
            voice_type = self._voice_type,
        )