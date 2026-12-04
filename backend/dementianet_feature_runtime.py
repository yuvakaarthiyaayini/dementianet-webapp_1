#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
DEMENTIANET: SEVEN-EXPERIMENT MULTI-DOMAIN SPEECH FEATURE EXTRACTION FRAMEWORK
================================================================================
Complete, self-contained, CPU-optimized, restartable feature extraction pipeline
for PhD research on speech-based dementia detection using DementiaNet.

Workflow:
  Original DementiaNet audio (untouched)
    -> Dataset inspection, audio validation & pseudonymization
    -> Participant-independent split manifest (zero leakage)
    -> One-time ASR transcription (faster-whisper CPU INT8)
    -> Speaker diarization (pyannote.audio when authorized / documented fallback)
    -> Seven independent feature-family extraction experiments:
         Exp 1: Acoustic (Time, Frequency, Time-Frequency, Cepstral, Wavelet,
                          Modulation, Nonlinear, Prosodic/Voice Quality)
         Exp 2: Linguistic (Lexical, Morphological, Syntactic, Discourse)
         Exp 3: Semantic (Sentence & Contextual Embeddings, Coherence, Topics)
         Exp 4: Phonetic (Forced Alignment, Syllables, Formant Transitions, Articulation)
         Exp 5: Disfluency (Audio-Derived Pauses & Transcript-Derived Disfluencies)
         Exp 6: Paralinguistic (Prosody Dynamics, Shared Voice Quality Provenance,
                                Emotional Prosody / eGeMAPS, SER Estimates)
         Exp 7: Conversational (Speaker Turns, Latency, Overlap, Interaction)
    -> Independent WavLM-base-plus frozen embedding branch (768 / 768 / 1536)
    -> Independent per-feature, domain-level & recording-level Google Drive storage
    -> Complete Feature Dictionaries, Quality Control & Drive Output Verification

NO MODEL TRAINING IS PERFORMED IN THIS PIPELINE.
================================================================================
"""

from __future__ import annotations

import os
import sys
import gc
import re
import json
import math
import time
import wave
import shutil
import hashlib
import logging
import warnings
import platform
import tempfile
import traceback
import subprocess
import importlib
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple, Union

warnings.filterwarnings("ignore")

# ==============================================================================
# SECTION 0: GLOBAL CONFIGURATION (EDIT HERE IF NEEDED)
# ==============================================================================

CONFIG: Dict[str, Any] = {
    "framework_name": "DementiaNet_Seven_Experiment_Feature_Extraction",
    "framework_version": "1.0.0",

    # --- Google Drive paths (original data is NEVER modified) ---
    "dataset_root": "/content/drive/MyDrive/DementiaNet",
    "dementia_dir": "/content/drive/MyDrive/DementiaNet/dementia",
    "nodementia_dir": "/content/drive/MyDrive/DementiaNet/nodementia",
    "metadata_csv": "/content/drive/MyDrive/DementiaNet/DementiaNet - no dementia.csv",
    "existing_wavlm_dir": "/content/drive/MyDrive/DementiaNet/WavLM_MLP_results",
    "output_root": "/content/drive/MyDrive/DementiaNet/Feature_Extraction_Results",

    # --- Runtime & Colab controls ---
    "mount_drive_if_colab": True,
    "auto_install_dependencies": True,
    "force_recompute": False,          # Set True only if you want to ignore valid cache
    "max_recordings": None,            # Set int (e.g. 5) for quick smoke test; None = all
    "checkpoint_every_n": 5,           # Save incremental Parquet checkpoints every N recordings
    "random_seed": 42,
    "n_cv_folds": 5,

    # --- Enable / disable individual branches ---
    "run_transcription": True,
    "run_diarization": True,
    "run_experiments": [1, 2, 3, 4, 5, 6, 7],
    "run_wavlm": True,
    "run_quality_control": True,

    # --- Audio standardization parameters ---
    "supported_audio_exts": [".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac", ".wma", ".opus"],
    "acoustic_sr": 22050,              # Preserves fricatives/high-freq acoustics up to 11.025 kHz
    "speech_model_sr": 16000,          # Standard 16 kHz for Whisper, WavLM, pyannote, SER
    "frame_length_ms": 25.0,
    "hop_length_ms": 10.0,
    "min_duration_sec": 0.5,
    "max_nonlinear_duration_sec": 30.0,  # Cap voiced segment length for CPU-feasible nonlinear/RQA
    "save_frame_level_h5": True,

    # --- Speech-science justified frequency bands (Hz) ---
    # 0-80: sub-fundamental/rumble; 80-300: F0 pitch range; 300-1000: F1 vowel height;
    # 1000-2500: F2 vowel frontness; 2500-4000: F3-F4 speaker resonance; 4000-8000: fricatives/sibilants
    "frequency_bands_hz": {
        "sub_f0_0_80": (0.0, 80.0),
        "f0_80_300": (80.0, 300.0),
        "f1_300_1000": (300.0, 1000.0),
        "f2_1000_2500": (1000.0, 2500.0),
        "f3_f4_2500_4000": (2500.0, 4000.0),
        "fricative_4000_8000": (4000.0, 8000.0),
    },
    # --- Modulation spectrum bands (Hz) ---
    # 0.5-2: prosodic/phrase; 2-8: syllabic rate; 8-16: phonemic transitions; 16-32: vocal roughness
    "modulation_bands_hz": {
        "prosodic_0p5_2": (0.5, 2.0),
        "syllabic_2_8": (2.0, 8.0),
        "phonemic_8_16": (8.0, 16.0),
        "roughness_16_32": (16.0, 32.0),
    },

    # --- ASR (faster-whisper) settings ---
    "whisper_model_size": "small",     # CPU-friendly balance; options: tiny, base, small, medium
    "whisper_compute_type": "int8",    # INT8 quantization for fast CPU inference
    "whisper_beam_size": 5,
    "whisper_cpu_threads": max(1, min(4, os.cpu_count() or 2)),
    "asr_low_logprob_threshold": -1.0,
    "asr_high_nospeech_threshold": 0.6,

    # --- Semantic & Deep model settings ---
    "sbert_english_model": "sentence-transformers/all-MiniLM-L6-v2",
    "sbert_multilingual_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "bert_english_model": "distilbert-base-uncased",
    "bert_multilingual_model": "distilbert-base-multilingual-cased",
    "wavlm_model_id": "microsoft/wavlm-base-plus",
    "wavlm_chunk_sec": 30.0,
    "wavlm_stride_sec": 25.0,
    "ser_model_id": "superb/wav2vec2-base-superb-er",
    "enable_ser_model": True,
    "enable_forced_alignment": True,
    "enable_pyannote": True,
    "pyannote_model_id": "pyannote/speaker-diarization-3.1",

    # --- Disfluency & pause thresholds ---
    "min_pause_sec": 0.15,             # Preserve meaningful internal pauses >= 150 ms
    "long_pause_sec": 1.00,
    "short_interruption_burst_sec": 0.30,

    # --- Quality control thresholds ---
    "high_corr_threshold": 0.95,
    "preliminary_expected_counts": {
        "total_recordings": 293,
        "dementia_recordings": 131,
        "nodementia_recordings": 162,
        "unique_participants": 186,
        "dementia_participants": 84,
        "nodementia_participants": 102,
    },
}

# Allow optional environment-variable overrides for local dry-run testing
if os.environ.get("DEMENTIANET_DATASET_ROOT"):
    _root = os.environ["DEMENTIANET_DATASET_ROOT"]
    CONFIG["dataset_root"] = _root
    CONFIG["dementia_dir"] = os.path.join(_root, "dementia")
    CONFIG["nodementia_dir"] = os.path.join(_root, "nodementia")
    CONFIG["metadata_csv"] = os.path.join(_root, "DementiaNet - no dementia.csv")
    CONFIG["existing_wavlm_dir"] = os.path.join(_root, "WavLM_MLP_results")
if os.environ.get("DEMENTIANET_OUTPUT_ROOT"):
    CONFIG["output_root"] = os.environ["DEMENTIANET_OUTPUT_ROOT"]
if os.environ.get("DEMENTIANET_SKIP_INSTALL") == "1":
    CONFIG["auto_install_dependencies"] = False
if os.environ.get("DEMENTIANET_NO_DRIVE_MOUNT") == "1":
    CONFIG["mount_drive_if_colab"] = False
if os.environ.get("DEMENTIANET_MAX_RECORDINGS"):
    CONFIG["max_recordings"] = int(os.environ["DEMENTIANET_MAX_RECORDINGS"])


# ==============================================================================
# SECTION 1: ENVIRONMENT SETUP, DRIVE MOUNT, CACHES & DEPENDENCY INSTALLATION
# ==============================================================================

REQUIRED_SUBDIRS: List[str] = [
    "00_Dataset_Inspection",
    "01_Transcriptions",
    "01_Transcriptions/per_recording",
    "02_Speaker_Diarization",
    "02_Speaker_Diarization/per_recording",
    "03_Experiment_01_Acoustic/time_domain",
    "03_Experiment_01_Acoustic/frequency_domain",
    "03_Experiment_01_Acoustic/time_frequency_domain",
    "03_Experiment_01_Acoustic/cepstral_domain",
    "03_Experiment_01_Acoustic/wavelet_domain",
    "03_Experiment_01_Acoustic/modulation_domain",
    "03_Experiment_01_Acoustic/nonlinear_domain",
    "03_Experiment_01_Acoustic/prosodic_voice_quality",
    "03_Experiment_01_Acoustic/frame_level",
    "03_Experiment_01_Acoustic/recording_level",
    "04_Experiment_02_Linguistic/lexical",
    "04_Experiment_02_Linguistic/morphological",
    "04_Experiment_02_Linguistic/syntactic",
    "04_Experiment_02_Linguistic/discourse",
    "04_Experiment_02_Linguistic/recording_level",
    "05_Experiment_03_Semantic/sentence_embeddings",
    "05_Experiment_03_Semantic/contextual_embeddings",
    "05_Experiment_03_Semantic/coherence",
    "05_Experiment_03_Semantic/topic_features",
    "05_Experiment_03_Semantic/recording_level",
    "06_Experiment_04_Phonetic/phoneme_level",
    "06_Experiment_04_Phonetic/syllable_level",
    "06_Experiment_04_Phonetic/formant_transitions",
    "06_Experiment_04_Phonetic/articulation",
    "06_Experiment_04_Phonetic/recording_level",
    "07_Experiment_05_Disfluency/audio_derived",
    "07_Experiment_05_Disfluency/transcript_derived",
    "07_Experiment_05_Disfluency/pause_statistics",
    "07_Experiment_05_Disfluency/recording_level",
    "08_Experiment_06_Paralinguistic/prosody",
    "08_Experiment_06_Paralinguistic/voice_quality",
    "08_Experiment_06_Paralinguistic/emotional_prosody",
    "08_Experiment_06_Paralinguistic/learned_representations",
    "08_Experiment_06_Paralinguistic/recording_level",
    "09_Experiment_07_Conversational/speaker_segments",
    "09_Experiment_07_Conversational/turn_taking",
    "09_Experiment_07_Conversational/response_latency",
    "09_Experiment_07_Conversational/interaction_features",
    "09_Experiment_07_Conversational/recording_level",
    "10_WavLM_Embeddings",
    "10_WavLM_Embeddings/per_recording",
    "11_Feature_Fusion_Ready",
    "12_Manifests_and_Metadata",
    "13_Feature_Dictionaries",
    "14_Quality_Control",
    "14_Quality_Control/plots",
    "15_Extraction_Logs",
    "16_Configuration_and_Versions",
    "Model_Cache",
    "Model_Cache/huggingface",
    "Model_Cache/whisper",
    "Model_Cache/sentence_transformers",
    "Model_Cache/torch",
    "Model_Cache/nltk_data",
    "Model_Cache/spacy",
]


def is_colab_environment() -> bool:
    return "google.colab" in sys.modules or os.path.exists("/content")


def ensure_drive_mounted() -> bool:
    if not CONFIG["mount_drive_if_colab"]:
        return False
    if os.path.exists("/content/drive/MyDrive"):
        print("[ENV] Google Drive already mounted at /content/drive.")
        return True
    if is_colab_environment():
        try:
            from google.colab import drive  # type: ignore
            print("[ENV] Mounting Google Drive at /content/drive ...")
            drive.mount("/content/drive", force_remount=False)
            return os.path.exists("/content/drive/MyDrive")
        except Exception as exc:
            print(f"[WARN] Could not mount Google Drive automatically: {exc}")
            return False
    return False


def get_hf_token_securely() -> Optional[str]:
    """Retrieve optional Hugging Face token without ever printing or logging it."""
    for env_key in ("HF_TOKEN", "HUGGINGFACE_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = os.environ.get(env_key)
        if val and val.strip():
            return val.strip()
    if is_colab_environment():
        try:
            from google.colab import userdata  # type: ignore
            for secret_key in ("HF_TOKEN", "HUGGINGFACE_TOKEN"):
                try:
                    val = userdata.get(secret_key)
                    if val and val.strip():
                        return val.strip()
                except Exception:
                    pass
        except Exception:
            pass
    return None


def setup_directories_and_caches() -> Path:
    output_root = Path(CONFIG["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    for rel in REQUIRED_SUBDIRS:
        (output_root / rel).mkdir(parents=True, exist_ok=True)

    cache_root = output_root / "Model_Cache"
    os.environ["HF_HOME"] = str(cache_root / "huggingface")
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(cache_root / "huggingface" / "hub")
    os.environ["TRANSFORMERS_CACHE"] = str(cache_root / "huggingface" / "transformers")
    os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(cache_root / "sentence_transformers")
    os.environ["TORCH_HOME"] = str(cache_root / "torch")
    os.environ["NLTK_DATA"] = str(cache_root / "nltk_data")
    os.environ["XDG_CACHE_HOME"] = str(cache_root)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    return output_root


def inspect_and_install_dependencies() -> Dict[str, Any]:
    """
    Detect Python/PyTorch/NumPy versions, install only missing compatible
    packages in ONE consolidated pip call (without overwriting Colab's
    preinstalled torch/torchaudio/numpy), and verify imports.
    """
    print("=" * 80)
    print("STAGE 0: ENVIRONMENT INSPECTION & CONSOLIDATED DEPENDENCY CHECK")
    print("=" * 80)
    env_info: Dict[str, Any] = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "is_colab": is_colab_environment(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "preinstalled": {},
        "installed_packages": {},
        "missing_optional": [],
    }

    # Check protected preinstalled packages (never blindly reinstall)
    for pkg in ("numpy", "torch", "torchaudio", "scipy", "pandas", "matplotlib"):
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "unknown")
            env_info["preinstalled"][pkg] = ver
            print(f"  [PREINSTALLED] {pkg} == {ver}")
        except ImportError:
            env_info["preinstalled"][pkg] = None
            print(f"  [MISSING]      {pkg}")

    # Map import_name -> pip_spec (compatible, non-conflicting specs)
    package_specs: List[Tuple[str, str, bool]] = [
        # (import_name, pip_package, required_core)
        ("soundfile", "soundfile", True),
        ("audioread", "audioread", True),
        ("librosa", "librosa", True),
        ("pyarrow", "pyarrow", True),
        ("h5py", "h5py", True),
        ("sklearn", "scikit-learn", True),
        ("tqdm", "tqdm", True),
        ("joblib", "joblib", True),
        ("psutil", "psutil", True),
        ("pywt", "PyWavelets", True),
        ("parselmouth", "praat-parselmouth", False),
        ("opensmile", "opensmile", False),
        ("antropy", "antropy", False),
        ("nolds", "nolds", False),
        ("faster_whisper", "faster-whisper", False),
        ("transformers", "transformers", False),
        ("sentencepiece", "sentencepiece", False),
        ("sentence_transformers", "sentence-transformers", False),
        ("spacy", "spacy", False),
        ("nltk", "nltk", False),
        ("textstat", "textstat", False),
        ("wordfreq", "wordfreq", False),
    ]

    missing_pip_specs: List[str] = []
    for imp_name, pip_name, _ in package_specs:
        try:
            importlib.import_module(imp_name)
        except ImportError:
            missing_pip_specs.append(pip_name)

    if CONFIG["auto_install_dependencies"] and missing_pip_specs:
        print(f"\n[INSTALL] Installing {len(missing_pip_specs)} missing packages in one consolidated pip stage:")
        print("          " + ", ".join(missing_pip_specs))
        cmd = [
            sys.executable, "-m", "pip", "install", "-q",
            "--upgrade-strategy", "only-if-needed",
            *missing_pip_specs,
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                print("[WARN] Consolidated pip install returned non-zero status. Installing individually for resilience...")
                for spec in missing_pip_specs:
                    r2 = subprocess.run(
                        [sys.executable, "-m", "pip", "install", "-q", "--upgrade-strategy", "only-if-needed", spec],
                        capture_output=True, text=True, check=False
                    )
                    if r2.returncode != 0:
                        print(f"  [WARN] Optional package failed to install: {spec}")
        except Exception as exc:
            print(f"[WARN] Pip installation encountered an error: {exc}")

        # Optional pyannote.audio ONLY when HF token is present (avoids heavy dependency conflicts if unauthorized)
        if CONFIG["enable_pyannote"] and get_hf_token_securely():
            try:
                importlib.import_module("pyannote.audio")
            except ImportError:
                print("[INSTALL] HF_TOKEN detected; attempting compatible pyannote.audio install...")
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "-q", "--upgrade-strategy", "only-if-needed", "pyannote.audio"],
                    capture_output=True, text=True, check=False
                )
    elif not missing_pip_specs:
        print("[INSTALL] All target packages are already installed.")
    else:
        print("[INSTALL] Auto-install disabled; proceeding with currently available libraries.")

    # Verify imports & collect versions
    all_check = [
        "numpy", "pandas", "scipy", "librosa", "soundfile", "audioread",
        "parselmouth", "opensmile", "pywt", "antropy", "nolds",
        "sklearn", "pyarrow", "h5py", "matplotlib", "tqdm", "joblib", "psutil",
        "faster_whisper", "transformers", "sentencepiece", "sentence_transformers",
        "spacy", "nltk", "textstat", "wordfreq", "torch", "torchaudio", "pyannote.audio",
    ]
    for mod_name in all_check:
        try:
            m = importlib.import_module(mod_name)
            env_info["installed_packages"][mod_name] = getattr(m, "__version__", "installed")
        except Exception:
            env_info["installed_packages"][mod_name] = None
            env_info["missing_optional"].append(mod_name)

    if env_info["missing_optional"]:
        print(f"[ENV] Unavailable optional packages (graceful fallbacks active): {', '.join(env_info['missing_optional'])}")
    else:
        print("[ENV] All core and optional packages verified successfully.")

    # Download NLTK / spaCy resources into Model_Cache if available
    if env_info["installed_packages"].get("nltk") and CONFIG["auto_install_dependencies"]:
        try:
            import nltk  # type: ignore
            nltk_dir = os.environ.get("NLTK_DATA")
            if nltk_dir and nltk_dir not in nltk.data.path:
                nltk.data.path.insert(0, nltk_dir)
            for res_name in ("punkt", "punkt_tab", "stopwords", "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"):
                try:
                    nltk.download(res_name, download_dir=nltk_dir, quiet=True)
                except Exception:
                    pass
        except Exception:
            pass

    if env_info["installed_packages"].get("spacy") and CONFIG["auto_install_dependencies"]:
        try:
            import spacy  # type: ignore
            if not spacy.util.is_package("en_core_web_sm"):
                print("[INSTALL] Downloading spaCy model en_core_web_sm...")
                subprocess.run(
                    [sys.executable, "-m", "spacy", "download", "en_core_web_sm", "-q"],
                    capture_output=True, text=True, check=False
                )
        except Exception:
            pass

    return env_info


# ==============================================================================
# SECTION 2: ATOMIC I/O, CHECKSUMS, PERSISTENT CACHE, LOGGING & FEATURE REGISTRY
# ==============================================================================

def sha256_file(path: Union[str, Path], chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def stable_dict_hash(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def safe_float(val: Any) -> float:
    try:
        v = float(val)
        return v if math.isfinite(v) else float("nan")
    except Exception:
        return float("nan")


def get_memory_mb() -> float:
    try:
        import psutil  # type: ignore
        return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
    except Exception:
        return float("nan")


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)
    # Verify readable before swap
    with open(tmp_path, "r", encoding="utf-8") as f:
        json.load(f)
    os.replace(tmp_path, path)


def atomic_write_parquet(path: Path, df: "pd.DataFrame") -> None:
    import pandas as pd
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp_path, index=False, engine="pyarrow")
    # Verify readable
    _check = pd.read_parquet(tmp_path, engine="pyarrow")
    if len(_check) != len(df):
        raise IOError(f"Parquet verification row mismatch for {path}")
    os.replace(tmp_path, path)


def atomic_write_csv(path: Path, df: "pd.DataFrame") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, path)


def atomic_write_npy(path: Path, arr: "np.ndarray") -> None:
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / (path.name + ".tmp.npy")
    np.save(tmp_path, arr)
    _check = np.load(tmp_path)
    if _check.shape != arr.shape:
        raise IOError(f"NPY shape verification failed for {path}")
    os.replace(tmp_path, path)


def atomic_write_npz(path: Path, **arrays: Any) -> None:
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / (path.name + ".tmp.npz")
    np.savez_compressed(tmp_path, **arrays)
    with np.load(tmp_path) as z:
        if len(z.files) != len(arrays):
            raise IOError(f"NPZ key count mismatch for {path}")
    os.replace(tmp_path, path)


class ExtractionLogger:
    """Append-only structured JSONL logger persisted directly in Google Drive."""

    def __init__(self, log_dir: Path):
        self.log_path = log_dir / "extraction_log.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(
        self,
        stage: str,
        status: str,
        recording_id: Optional[str] = None,
        feature_group: Optional[str] = None,
        detail: Optional[str] = None,
        duration_sec: Optional[float] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        rec: Dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "stage": stage,
            "status": status,
            "recording_id": recording_id,
            "feature_group": feature_group,
            "detail": detail,
            "duration_sec": round(duration_sec, 4) if duration_sec is not None else None,
            "ram_mb": round(get_memory_mb(), 2) if math.isfinite(get_memory_mb()) else None,
        }
        if extra:
            rec["extra"] = extra
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")


class FeatureDictionaryRegistry:
    """
    Documents every extracted feature with all 15 required research metadata fields.
    """

    def __init__(self, dict_dir: Path):
        self.dict_dir = dict_dir
        self.dict_dir.mkdir(parents=True, exist_ok=True)
        self.entries: Dict[str, Dict[str, Any]] = {}

    def register(
        self,
        feature_name: str,
        feature_family: str,
        signal_processing_domain: str,
        definition: str,
        mathematical_method: str,
        extraction_algorithm: str,
        python_library: str,
        sampling_rate: Optional[int],
        frame_size: Optional[str],
        hop_size: Optional[str],
        aggregation_method: str,
        data_type: str = "float64",
        output_dimensions: str = "scalar",
        source_feature_ref: Optional[str] = None,
        availability_status: str = "available",
    ) -> None:
        key = f"{feature_family}::{signal_processing_domain}::{feature_name}"
        self.entries[key] = {
            "feature_name": feature_name,
            "feature_family": feature_family,
            "signal_processing_domain": signal_processing_domain,
            "definition": definition,
            "mathematical_method": mathematical_method,
            "extraction_algorithm": extraction_algorithm,
            "python_library": python_library,
            "sampling_rate": sampling_rate if sampling_rate is not None else "N/A (text/segment)",
            "frame_size": frame_size or "N/A",
            "hop_size": hop_size or "N/A",
            "aggregation_method": aggregation_method,
            "data_type": data_type,
            "output_dimensions": output_dimensions,
            "source_feature_ref": source_feature_ref or "self",
            "availability_status": availability_status,
        }

    def save_all(self) -> None:
        import pandas as pd
        rows = list(self.entries.values())
        if not rows:
            return
        df = pd.DataFrame(rows).sort_values(["feature_family", "signal_processing_domain", "feature_name"])
        atomic_write_csv(self.dict_dir / "master_feature_dictionary.csv", df)
        atomic_write_json(self.dict_dir / "master_feature_dictionary.json", rows)
        for fam, grp in df.groupby("feature_family"):
            safe_fam = re.sub(r"[^A-Za-z0-9_]+", "_", str(fam))
            atomic_write_csv(self.dict_dir / f"feature_dictionary_{safe_fam}.csv", grp)


class PersistentCacheManager:
    """
    Validates cached outputs using audio SHA-256, config hash, software/model
    versions, dimensions, and finite-value integrity checks.
    """

    def __init__(self, cache_meta_dir: Path, logger: ExtractionLogger, force_recompute: bool = False):
        self.cache_meta_dir = cache_meta_dir
        self.cache_meta_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger
        self.force_recompute = force_recompute
        self.fingerprints_path = cache_meta_dir / "cache_fingerprints.json"
        if self.fingerprints_path.exists():
            try:
                with open(self.fingerprints_path, "r", encoding="utf-8") as f:
                    self.fingerprints: Dict[str, Any] = json.load(f)
            except Exception:
                self.fingerprints = {}
        else:
            self.fingerprints = {}

    def save_fingerprints(self) -> None:
        atomic_write_json(self.fingerprints_path, self.fingerprints)

    def is_valid_json_cache(
        self,
        cache_key: str,
        file_path: Path,
        audio_sha256: str,
        config_hash: str,
    ) -> bool:
        if self.force_recompute or not file_path.exists():
            return False
        fp = self.fingerprints.get(cache_key)
        if not fp:
            return False
        if fp.get("audio_sha256") != audio_sha256 or fp.get("config_hash") != config_hash:
            return False
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return isinstance(data, dict) and data.get("status") in ("completed", "completed_fallback", "completed_low_confidence")
        except Exception:
            return False

    def is_valid_parquet_cache(
        self,
        cache_key: str,
        file_path: Path,
        expected_recordings: List[str],
        audio_hashes: Dict[str, str],
        config_hash: str,
    ) -> bool:
        import pandas as pd
        if self.force_recompute or not file_path.exists():
            return False
        fp = self.fingerprints.get(cache_key)
        if not fp or fp.get("config_hash") != config_hash:
            return False
        if fp.get("audio_hashes_digest") != stable_dict_hash(audio_hashes):
            return False
        try:
            df = pd.read_parquet(file_path, engine="pyarrow")
            if "recording_id" not in df.columns:
                return False
            present = set(df["recording_id"].astype(str).tolist())
            return set(expected_recordings).issubset(present)
        except Exception:
            return False

    def record_fingerprint(
        self,
        cache_key: str,
        file_path: Path,
        config_hash: str,
        audio_sha256: Optional[str] = None,
        audio_hashes: Optional[Dict[str, str]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        entry: Dict[str, Any] = {
            "file_path": str(file_path),
            "config_hash": config_hash,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
        if audio_sha256 is not None:
            entry["audio_sha256"] = audio_sha256
        if audio_hashes is not None:
            entry["audio_hashes_digest"] = stable_dict_hash(audio_hashes)
        if extra:
            entry.update(extra)
        self.fingerprints[cache_key] = entry


def save_experiment_feature_tables(
    exp_dir: Path,
    exp_name: str,
    records: List[Dict[str, Any]],
    domain_feature_map: Dict[str, Dict[str, List[str]]],
) -> "pd.DataFrame":
    """
    Persist:
      1. Individual feature Parquet files inside each domain directory.
      2. Domain-level consolidated Parquet table inside each domain directory.
      3. Experiment-level recording-level consolidated Parquet table inside recording_level/.
    Every saved table retains participant_id, recording_id, feature values, and extraction_status.
    NEVER includes diagnosis labels or raw file paths.
    """
    import pandas as pd
    df_all = pd.DataFrame(records)
    if df_all.empty:
        return df_all

    id_cols = [c for c in ("participant_id", "recording_id", "extraction_status") if c in df_all.columns]

    for domain_name, feat_groups in domain_feature_map.items():
        dom_dir = exp_dir / domain_name
        dom_dir.mkdir(parents=True, exist_ok=True)
        domain_cols: List[str] = []

        for feat_file_stem, cols in feat_groups.items():
            valid_cols = [c for c in cols if c in df_all.columns]
            if not valid_cols:
                continue
            domain_cols.extend(valid_cols)
            sub_df = df_all[id_cols + valid_cols].copy()
            atomic_write_parquet(dom_dir / f"{feat_file_stem}.parquet", sub_df)

        # Save domain-level consolidated table
        unique_dom_cols = list(dict.fromkeys(domain_cols))
        if unique_dom_cols:
            dom_df = df_all[id_cols + unique_dom_cols].copy()
            atomic_write_parquet(dom_dir / f"domain_{domain_name}_consolidated.parquet", dom_df)

    # Save experiment-level recording_level consolidated table
    rec_dir = exp_dir / "recording_level"
    rec_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(rec_dir / f"{exp_name}_recording_level.parquet", df_all)
    return df_all


# ==============================================================================
# SECTION 3: DATASET INSPECTION, VALIDATION, PSEUDONYMIZATION & GROUP SPLITS
# ==============================================================================

def probe_audio_file(audio_path: Path) -> Dict[str, Any]:
    """Validate audio integrity without modifying the file."""
    info: Dict[str, Any] = {
        "file_size_bytes": audio_path.stat().st_size if audio_path.exists() else 0,
        "audio_sha256": None,
        "sample_rate": None,
        "channels": None,
        "duration_sec": None,
        "n_frames": None,
        "peak_amplitude": None,
        "clipping_ratio": None,
        "is_valid": False,
        "validation_error": None,
    }
    if info["file_size_bytes"] == 0:
        info["validation_error"] = "empty_file_0_bytes"
        return info
    try:
        info["audio_sha256"] = sha256_file(audio_path)
    except Exception as exc:
        info["validation_error"] = f"sha256_error: {exc}"
        return info

    # Try soundfile first (fast, lossless metadata)
    try:
        import soundfile as sf  # type: ignore
        import numpy as np
        sf_info = sf.info(str(audio_path))
        info["sample_rate"] = int(sf_info.samplerate)
        info["channels"] = int(sf_info.channels)
        info["n_frames"] = int(sf_info.frames)
        info["duration_sec"] = float(sf_info.duration)
        data, _ = sf.read(str(audio_path), dtype="float32", always_2d=False)
        if data.size > 0 and np.all(np.isfinite(data)):
            abs_d = np.abs(data)
            info["peak_amplitude"] = float(np.max(abs_d))
            info["clipping_ratio"] = float(np.mean(abs_d >= 0.999))
            info["is_valid"] = info["duration_sec"] >= CONFIG["min_duration_sec"]
            if not info["is_valid"]:
                info["validation_error"] = f"duration_below_min_{CONFIG['min_duration_sec']}s"
            return info
    except Exception:
        pass

    # Fallback 1: librosa
    try:
        import librosa  # type: ignore
        import numpy as np
        y, sr = librosa.load(str(audio_path), sr=None, mono=False)
        if y.ndim == 1:
            channels = 1
            n_frames = len(y)
        else:
            channels = y.shape[0]
            n_frames = y.shape[1]
        dur = n_frames / float(sr) if sr > 0 else 0.0
        info["sample_rate"] = int(sr)
        info["channels"] = int(channels)
        info["n_frames"] = int(n_frames)
        info["duration_sec"] = float(dur)
        abs_d = np.abs(y)
        info["peak_amplitude"] = float(np.max(abs_d)) if y.size else 0.0
        info["clipping_ratio"] = float(np.mean(abs_d >= 0.999)) if y.size else 0.0
        info["is_valid"] = dur >= CONFIG["min_duration_sec"] and bool(np.all(np.isfinite(y)))
        if not info["is_valid"]:
            info["validation_error"] = "short_or_nonfinite_audio"
        return info
    except Exception:
        pass

    # Fallback 2: scipy.io.wavfile (for WAV in minimal environments)
    try:
        from scipy.io import wavfile
        import numpy as np
        sr, data = wavfile.read(str(audio_path))
        if data.ndim == 1:
            channels, n_frames = 1, len(data)
        else:
            n_frames, channels = data.shape[0], data.shape[1]
        if np.issubdtype(data.dtype, np.integer):
            max_val = float(np.iinfo(data.dtype).max)
            fdata = data.astype(np.float32) / max(max_val, 1.0)
        else:
            fdata = data.astype(np.float32)
        dur = n_frames / float(sr) if sr > 0 else 0.0
        info["sample_rate"] = int(sr)
        info["channels"] = int(channels)
        info["n_frames"] = int(n_frames)
        info["duration_sec"] = float(dur)
        abs_d = np.abs(fdata)
        info["peak_amplitude"] = float(np.max(abs_d)) if fdata.size else 0.0
        info["clipping_ratio"] = float(np.mean(abs_d >= 0.999)) if fdata.size else 0.0
        info["is_valid"] = dur >= CONFIG["min_duration_sec"] and bool(np.all(np.isfinite(fdata)))
        if not info["is_valid"]:
            info["validation_error"] = "short_or_nonfinite_audio"
        return info
    except Exception as exc:
        info["validation_error"] = f"audio_decode_failed: {exc}"
        return info


def build_participant_splits(
    manifest_df: "pd.DataFrame",
    labels_df: "pd.DataFrame",
    n_folds: int = 5,
    seed: int = 42,
) -> "pd.DataFrame":
    """
    Create reproducible participant-independent splits (5-fold StratifiedGroupKFold
    + 70/15/15 participant-level train/val/test split) with strict zero-leakage assertion.
    """
    import numpy as np
    import pandas as pd

    merged = manifest_df[["recording_id", "participant_id"]].merge(
        labels_df[["recording_id", "label"]], on="recording_id", how="inner"
    )
    # Determine participant-level label (verify consistency)
    part_df = (
        merged.groupby("participant_id", as_index=False)
        .agg(label=("label", "first"), n_recordings=("recording_id", "count"))
        .sort_values("participant_id")
        .reset_index(drop=True)
    )

    n_participants = len(part_df)
    actual_folds = min(n_folds, max(2, n_participants))

    # Try StratifiedGroupKFold if sklearn available
    fold_map: Dict[str, int] = {}
    try:
        from sklearn.model_selection import StratifiedGroupKFold  # type: ignore
        sgkf = StratifiedGroupKFold(n_splits=actual_folds, shuffle=True, random_state=seed)
        X_dummy = np.zeros((len(merged), 1))
        y_vals = merged["label"].values
        g_vals = merged["participant_id"].values
        for fold_idx, (_, val_idx) in enumerate(sgkf.split(X_dummy, y_vals, g_vals)):
            for pid in merged.iloc[val_idx]["participant_id"].unique():
                fold_map[str(pid)] = int(fold_idx)
    except Exception:
        # Deterministic stratified round-robin participant assignment fallback
        rng = np.random.default_rng(seed)
        for lbl, grp in part_df.groupby("label"):
            pids = grp["participant_id"].tolist()
            rng.shuffle(pids)
            for idx, pid in enumerate(pids):
                fold_map[str(pid)] = int(idx % actual_folds)

    # Also create fixed 70/15/15 participant-independent train/val/test split
    rng2 = np.random.default_rng(seed + 101)
    holdout_map: Dict[str, str] = {}
    for lbl, grp in part_df.groupby("label"):
        pids = grp["participant_id"].tolist()
        rng2.shuffle(pids)
        n = len(pids)
        n_test = max(1, int(round(0.15 * n))) if n >= 3 else (1 if n == 2 else 0)
        n_val = max(1, int(round(0.15 * n))) if n >= 3 else 0
        test_pids = set(pids[:n_test])
        val_pids = set(pids[n_test:n_test + n_val])
        for pid in pids:
            if pid in test_pids:
                holdout_map[pid] = "test"
            elif pid in val_pids:
                holdout_map[pid] = "val"
            else:
                holdout_map[pid] = "train"

    splits_df = merged[["recording_id", "participant_id"]].copy()
    splits_df["cv_fold"] = splits_df["participant_id"].map(fold_map).astype(int)
    splits_df["holdout_split"] = splits_df["participant_id"].map(holdout_map).astype(str)

    # Strict zero-leakage verification
    for col in ("cv_fold", "holdout_split"):
        part_per_split = splits_df.groupby("participant_id")[col].nunique()
        if (part_per_split > 1).any():
            raise RuntimeError(f"DATA LEAKAGE DETECTED: Participant appears in multiple {col} partitions!")

    return splits_df


def run_dataset_inspection(
    output_root: Path,
    logger: ExtractionLogger,
) -> Tuple["pd.DataFrame", "pd.DataFrame", "pd.DataFrame", Dict[str, Path]]:
    """
    Independently scan DementiaNet folders, validate audio, build pseudonymous
    IDs, separate confidential identity & label tables, and generate splits.
    Returns:
      manifest_df (pseudonymous, no labels, no raw paths),
      labels_df (recording_id, participant_id, label, class_name),
      splits_df (recording_id, participant_id, cv_fold, holdout_split),
      recording_path_map ({recording_id: Path} kept in memory only, never saved in feature files)
    """
    import pandas as pd
    t0 = time.time()
    print("\n" + "=" * 80)
    print("STAGE 1: DATASET INSPECTION, AUDIO VALIDATION & PSEUDONYMIZATION")
    print("=" * 80)

    dementia_dir = Path(CONFIG["dementia_dir"])
    nodementia_dir = Path(CONFIG["nodementia_dir"])
    metadata_csv = Path(CONFIG["metadata_csv"])
    exts = {e.lower() for e in CONFIG["supported_audio_exts"]}

    if not dementia_dir.exists() and not nodementia_dir.exists():
        raise FileNotFoundError(
            f"Neither dementia directory ({dementia_dir}) nor nodementia directory ({nodementia_dir}) exists. "
            "Verify Google Drive mount and CONFIG paths."
        )

    raw_items: List[Dict[str, Any]] = []
    for class_label, class_name, base_dir in [
        (1, "dementia", dementia_dir),
        (0, "nodementia", nodementia_dir),
    ]:
        if not base_dir.exists():
            print(f"[WARN] Directory not found: {base_dir}")
            continue
        for root_str, _, files in os.walk(base_dir):
            root_path = Path(root_str)
            for fname in sorted(files):
                fpath = root_path / fname
                if fpath.suffix.lower() not in exts:
                    continue
                rel_path = fpath.relative_to(base_dir)
                # Participant folder is the top-level subfolder under dementia/ or nodementia/
                if len(rel_path.parts) >= 2:
                    raw_participant_key = f"{class_name}/{rel_path.parts[0]}"
                else:
                    raw_participant_key = f"{class_name}/{fpath.stem}"
                raw_items.append({
                    "class_label": class_label,
                    "class_name": class_name,
                    "raw_participant_key": raw_participant_key,
                    "raw_rel_path": str(rel_path),
                    "abs_path": str(fpath),
                    "file_ext": fpath.suffix.lower(),
                })

    if not raw_items:
        raise RuntimeError("No audio files discovered under DementiaNet directories.")

    # Deterministic sorting for reproducible pseudonymous IDs
    raw_items.sort(key=lambda x: (x["class_label"], x["raw_participant_key"], x["raw_rel_path"]))
    if CONFIG["max_recordings"] is not None:
        raw_items = raw_items[: int(CONFIG["max_recordings"])]
        print(f"[INFO] Limiting run to max_recordings={CONFIG['max_recordings']} for testing.")

    unique_part_keys = sorted({item["raw_participant_key"] for item in raw_items})
    part_id_map = {k: f"P_{idx + 1:04d}" for idx, k in enumerate(unique_part_keys)}

    manifest_rows: List[Dict[str, Any]] = []
    label_rows: List[Dict[str, Any]] = []
    identity_rows: List[Dict[str, Any]] = []
    recording_path_map: Dict[str, Path] = {}

    n_total = len(raw_items)
    for idx, item in enumerate(raw_items):
        rec_id = f"R_{idx + 1:04d}"
        part_id = part_id_map[item["raw_participant_key"]]
        abs_path = Path(item["abs_path"])
        recording_path_map[rec_id] = abs_path

        probe = probe_audio_file(abs_path)
        manifest_rows.append({
            "recording_id": rec_id,
            "participant_id": part_id,
            "file_ext": item["file_ext"],
            "file_size_bytes": probe["file_size_bytes"],
            "audio_sha256": probe["audio_sha256"],
            "orig_sample_rate": probe["sample_rate"],
            "orig_channels": probe["channels"],
            "duration_sec": probe["duration_sec"],
            "n_frames": probe["n_frames"],
            "peak_amplitude": probe["peak_amplitude"],
            "clipping_ratio": probe["clipping_ratio"],
            "is_valid_audio": probe["is_valid"],
            "validation_error": probe["validation_error"],
        })
        label_rows.append({
            "recording_id": rec_id,
            "participant_id": part_id,
            "label": item["class_label"],
            "class_name": item["class_name"],
        })
        identity_rows.append({
            "recording_id": rec_id,
            "participant_id": part_id,
            "raw_participant_key": item["raw_participant_key"],
            "raw_rel_path": item["raw_rel_path"],
            "abs_path": item["abs_path"],
        })

    manifest_df = pd.DataFrame(manifest_rows)
    labels_df = pd.DataFrame(label_rows)
    identity_df = pd.DataFrame(identity_rows)

    # Inspect metadata CSV read-only if present
    metadata_summary: Dict[str, Any] = {"exists": metadata_csv.exists()}
    if metadata_csv.exists():
        try:
            meta_df = pd.read_csv(metadata_csv)
            metadata_summary.update({
                "n_rows": int(len(meta_df)),
                "columns": list(meta_df.columns),
            })
        except Exception as exc:
            metadata_summary["read_error"] = str(exc)

    # Build participant-independent splits
    splits_df = build_participant_splits(
        manifest_df, labels_df, n_folds=CONFIG["n_cv_folds"], seed=CONFIG["random_seed"]
    )

    # Compute summary statistics and compare with preliminary inventory
    dem_rec = int((labels_df["label"] == 1).sum())
    nodem_rec = int((labels_df["label"] == 0).sum())
    dem_part = int(labels_df.loc[labels_df["label"] == 1, "participant_id"].nunique())
    nodem_part = int(labels_df.loc[labels_df["label"] == 0, "participant_id"].nunique())
    valid_count = int(manifest_df["is_valid_audio"].sum())
    invalid_count = int((~manifest_df["is_valid_audio"]).sum())

    inspection_report = {
        "inspection_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "discovered_counts": {
            "total_recordings": int(len(manifest_df)),
            "valid_recordings": valid_count,
            "invalid_or_corrupted_recordings": invalid_count,
            "dementia_recordings": dem_rec,
            "nodementia_recordings": nodem_rec,
            "unique_participants": int(manifest_df["participant_id"].nunique()),
            "dementia_participants": dem_part,
            "nodementia_participants": nodem_part,
        },
        "preliminary_expected_counts": CONFIG["preliminary_expected_counts"],
        "matches_preliminary_totals": (
            len(manifest_df) == CONFIG["preliminary_expected_counts"]["total_recordings"]
            and dem_rec == CONFIG["preliminary_expected_counts"]["dementia_recordings"]
            and nodem_rec == CONFIG["preliminary_expected_counts"]["nodementia_recordings"]
        ),
        "sample_rates_distribution": manifest_df["orig_sample_rate"].value_counts(dropna=False).to_dict(),
        "channels_distribution": manifest_df["orig_channels"].value_counts(dropna=False).to_dict(),
        "duration_stats_sec": {
            "min": safe_float(manifest_df["duration_sec"].min()),
            "median": safe_float(manifest_df["duration_sec"].median()),
            "mean": safe_float(manifest_df["duration_sec"].mean()),
            "max": safe_float(manifest_df["duration_sec"].max()),
            "total_hours": safe_float(manifest_df["duration_sec"].sum() / 3600.0),
        },
        "metadata_csv_inspection": metadata_summary,
        "existing_wavlm_results_exists": Path(CONFIG["existing_wavlm_dir"]).exists(),
        "participant_split_verification": {
            "n_cv_folds": int(splits_df["cv_fold"].nunique()),
            "holdout_counts": splits_df["holdout_split"].value_counts().to_dict(),
            "zero_participant_leakage_verified": True,
        },
    }

    # Persist all inspection & manifest files safely
    insp_dir = output_root / "00_Dataset_Inspection"
    meta_dir = output_root / "12_Manifests_and_Metadata"

    atomic_write_json(insp_dir / "dataset_inspection_report.json", inspection_report)
    atomic_write_csv(insp_dir / "dataset_inventory.csv", manifest_df)
    atomic_write_parquet(meta_dir / "dataset_manifest.parquet", manifest_df)
    atomic_write_csv(meta_dir / "dataset_manifest.csv", manifest_df)
    atomic_write_parquet(meta_dir / "labels_metadata.parquet", labels_df)
    atomic_write_csv(meta_dir / "labels_metadata.csv", labels_df)
    atomic_write_csv(meta_dir / "identity_mapping_CONFIDENTIAL.csv", identity_df)
    atomic_write_parquet(meta_dir / "participant_splits.parquet", splits_df)
    atomic_write_csv(meta_dir / "participant_splits.csv", splits_df)

    dur = time.time() - t0
    logger.log("dataset_inspection", "completed", detail=f"discovered={len(manifest_df)}, valid={valid_count}", duration_sec=dur)
    print(f"[STAGE 1 COMPLETE] Dataset inspection: completed in {dur:.1f}s")
    print(f"  Recordings: {len(manifest_df)} total ({valid_count} valid, {invalid_count} invalid) | Dementia={dem_rec}, NoDementia={nodem_rec}")
    print(f"  Participants: {manifest_df['participant_id'].nunique()} unique | Dementia={dem_part}, NoDementia={nodem_part}")
    print(f"  Participant-independent splits saved (zero participant overlap verified).")

    return manifest_df, labels_df, splits_df, recording_path_map


# ==============================================================================
# SECTION 4: AUDIO LOADING & SCIENTIFIC STANDARDIZATION
# ==============================================================================

def load_standardized_audio(
    audio_path: Path,
    target_sr: int,
    remove_dc: bool = True,
    peak_normalize: bool = False,
) -> Tuple["np.ndarray", int]:
    """
    Load audio as float32 mono at target_sr, preserving internal pauses.
    No aggressive denoising or silence stripping is performed.
    """
    import numpy as np
    from scipy.signal import resample_poly

    y: Optional[np.ndarray] = None
    sr: int = target_sr

    # Try librosa (handles mp3/m4a/wav/flac seamlessly)
    try:
        import librosa  # type: ignore
        y, sr = librosa.load(str(audio_path), sr=target_sr, mono=True)
        y = y.astype(np.float32)
    except Exception:
        y = None

    # Fallback: soundfile + scipy resample
    if y is None:
        try:
            import soundfile as sf  # type: ignore
            data, orig_sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
            if data.ndim == 2:
                data = np.mean(data, axis=1)
            if orig_sr != target_sr:
                g = math.gcd(int(orig_sr), int(target_sr))
                data = resample_poly(data, target_sr // g, orig_sr // g).astype(np.float32)
            y, sr = data.astype(np.float32), target_sr
        except Exception:
            y = None

    # Fallback: scipy.io.wavfile
    if y is None:
        from scipy.io import wavfile
        orig_sr, data = wavfile.read(str(audio_path))
        if data.ndim == 2:
            data = np.mean(data, axis=1)
        if np.issubdtype(data.dtype, np.integer):
            data = data.astype(np.float32) / float(np.iinfo(data.dtype).max)
        else:
            data = data.astype(np.float32)
        if orig_sr != target_sr:
            g = math.gcd(int(orig_sr), int(target_sr))
            data = resample_poly(data, target_sr // g, orig_sr // g).astype(np.float32)
        y, sr = data.astype(np.float32), target_sr

    if y is None or y.size == 0:
        raise ValueError(f"Loaded empty waveform from {audio_path}")

    # Replace any non-finite samples safely
    if not np.all(np.isfinite(y)):
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    if remove_dc:
        y = y - float(np.mean(y))

    if peak_normalize:
        peak = float(np.max(np.abs(y)))
        if peak > 1e-8:
            y = (y / peak) * 0.99

    return y.astype(np.float32), int(sr)


# ==============================================================================
# SECTION 5: ONE-TIME TRANSCRIPTION PIPELINE (FASTER-WHISPER CPU INT8)
# ==============================================================================

def run_transcription_pipeline(
    manifest_df: "pd.DataFrame",
    recording_path_map: Dict[str, Path],
    output_root: Path,
    cache_mgr: PersistentCacheManager,
    logger: ExtractionLogger,
    env_info: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """
    Transcribe every valid recording ONCE using faster-whisper on CPU (INT8).
    Preserves original language, filled pauses, hesitations, repetitions, and
    word/segment timestamps. Reuses valid cached transcripts automatically.
    """
    import pandas as pd

    print("\n" + "=" * 80)
    print("STAGE 2: ONE-TIME SPEECH TRANSCRIPTION PIPELINE (FASTER-WHISPER)")
    print("=" * 80)

    trans_dir = output_root / "01_Transcriptions"
    per_rec_dir = trans_dir / "per_recording"
    whisper_cache_dir = output_root / "Model_Cache" / "whisper"
    per_rec_dir.mkdir(parents=True, exist_ok=True)
    whisper_cache_dir.mkdir(parents=True, exist_ok=True)

    asr_config_sig = stable_dict_hash({
        "engine": "faster-whisper",
        "model_size": CONFIG["whisper_model_size"],
        "compute_type": CONFIG["whisper_compute_type"],
        "beam_size": CONFIG["whisper_beam_size"],
        "faster_whisper_version": env_info["installed_packages"].get("faster_whisper"),
    })

    valid_rows = manifest_df[manifest_df["is_valid_audio"]].reset_index(drop=True)
    n_total = len(valid_rows)
    transcripts: Dict[str, Dict[str, Any]] = {}

    # Lazy-load faster-whisper only if at least one recording needs transcription
    whisper_model = None
    whisper_unavailable_reason: Optional[str] = None

    def get_whisper_model():
        nonlocal whisper_model, whisper_unavailable_reason
        if whisper_model is not None or whisper_unavailable_reason is not None:
            return whisper_model
        try:
            from faster_whisper import WhisperModel  # type: ignore
            print(f"[ASR] Loading faster-whisper '{CONFIG['whisper_model_size']}' (CPU, {CONFIG['whisper_compute_type']})...")
            try:
                whisper_model = WhisperModel(
                    CONFIG["whisper_model_size"],
                    device="cpu",
                    compute_type=CONFIG["whisper_compute_type"],
                    cpu_threads=CONFIG["whisper_cpu_threads"],
                    download_root=str(whisper_cache_dir),
                )
            except Exception:
                # Fallback to float32 if int8 unsupported on CPU
                whisper_model = WhisperModel(
                    CONFIG["whisper_model_size"],
                    device="cpu",
                    compute_type="float32",
                    cpu_threads=CONFIG["whisper_cpu_threads"],
                    download_root=str(whisper_cache_dir),
                )
            return whisper_model
        except Exception as exc:
            whisper_unavailable_reason = f"faster_whisper_unavailable: {exc}"
            print(f"[WARN] {whisper_unavailable_reason}")
            return None

    summary_rows: List[Dict[str, Any]] = []
    reused_count = 0
    extracted_count = 0
    failed_count = 0

    for idx, row in valid_rows.iterrows():
        rec_id = str(row["recording_id"])
        part_id = str(row["participant_id"])
        audio_sha = str(row["audio_sha256"])
        out_json = per_rec_dir / f"{rec_id}.json"
        cache_key = f"asr::{rec_id}"

        if cache_mgr.is_valid_json_cache(cache_key, out_json, audio_sha, asr_config_sig):
            with open(out_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            transcripts[rec_id] = data
            reused_count += 1
        else:
            print(f"  Transcription: recording {idx + 1} of {n_total} ({rec_id})")
            t0 = time.time()
            model = get_whisper_model()
            if model is None:
                data = {
                    "recording_id": rec_id,
                    "participant_id": part_id,
                    "raw_transcript": "",
                    "segments": [],
                    "words": [],
                    "detected_language": None,
                    "language_probability": None,
                    "avg_logprob": None,
                    "no_speech_prob": None,
                    "low_confidence_flag": True,
                    "asr_model": f"faster-whisper-{CONFIG['whisper_model_size']}",
                    "asr_version": env_info["installed_packages"].get("faster_whisper"),
                    "speaker_attribution_available": False,
                    "status": "unavailable",
                    "error": whisper_unavailable_reason,
                }
                atomic_write_json(out_json, data)
                failed_count += 1
                logger.log("transcription", "unavailable", rec_id, detail=whisper_unavailable_reason)
            else:
                try:
                    audio_path = recording_path_map[rec_id]
                    # Do NOT strip filled pauses/hesitations: keep vad_filter=False & original language
                    segments_gen, info = model.transcribe(
                        str(audio_path),
                        task="transcribe",
                        beam_size=CONFIG["whisper_beam_size"],
                        word_timestamps=True,
                        vad_filter=False,
                        condition_on_previous_text=True,
                        initial_prompt="Um, uh, er, ah, hmm, well, you know, like...",
                    )
                    seg_list: List[Dict[str, Any]] = []
                    word_list: List[Dict[str, Any]] = []
                    logprobs: List[float] = []
                    nospeech_probs: List[float] = []
                    texts: List[str] = []

                    for seg in segments_gen:
                        seg_text = (seg.text or "").strip()
                        texts.append(seg_text)
                        lp = safe_float(getattr(seg, "avg_logprob", float("nan")))
                        nsp = safe_float(getattr(seg, "no_speech_prob", float("nan")))
                        if math.isfinite(lp):
                            logprobs.append(lp)
                        if math.isfinite(nsp):
                            nospeech_probs.append(nsp)
                        seg_words = []
                        if getattr(seg, "words", None):
                            for w in seg.words:
                                w_dict = {
                                    "word": (w.word or "").strip(),
                                    "start": safe_float(w.start),
                                    "end": safe_float(w.end),
                                    "probability": safe_float(getattr(w, "probability", float("nan"))),
                                }
                                seg_words.append(w_dict)
                                word_list.append(w_dict)
                        seg_list.append({
                            "id": int(seg.id),
                            "start": safe_float(seg.start),
                            "end": safe_float(seg.end),
                            "text": seg_text,
                            "avg_logprob": lp,
                            "no_speech_prob": nsp,
                            "compression_ratio": safe_float(getattr(seg, "compression_ratio", float("nan"))),
                            "words": seg_words,
                        })

                    raw_text = " ".join(t for t in texts if t).strip()
                    mean_lp = float(sum(logprobs) / len(logprobs)) if logprobs else float("nan")
                    mean_nsp = float(sum(nospeech_probs) / len(nospeech_probs)) if nospeech_probs else float("nan")
                    low_conf = (
                        not raw_text
                        or (math.isfinite(mean_lp) and mean_lp < CONFIG["asr_low_logprob_threshold"])
                        or (math.isfinite(mean_nsp) and mean_nsp > CONFIG["asr_high_nospeech_threshold"])
                    )

                    data = {
                        "recording_id": rec_id,
                        "participant_id": part_id,
                        "raw_transcript": raw_text,
                        "segments": seg_list,
                        "words": word_list,
                        "n_segments": len(seg_list),
                        "n_words_asr": len(word_list),
                        "detected_language": getattr(info, "language", None),
                        "language_probability": safe_float(getattr(info, "language_probability", float("nan"))),
                        "avg_logprob": mean_lp,
                        "no_speech_prob": mean_nsp,
                        "low_confidence_flag": bool(low_conf),
                        "asr_model": f"faster-whisper-{CONFIG['whisper_model_size']}",
                        "asr_version": env_info["installed_packages"].get("faster_whisper"),
                        "compute_type": CONFIG["whisper_compute_type"],
                        "speaker_attribution_available": False,
                        "status": "completed_low_confidence" if low_conf else "completed",
                        "error": None,
                        "transcribed_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    atomic_write_json(out_json, data)
                    cache_mgr.record_fingerprint(cache_key, out_json, asr_config_sig, audio_sha256=audio_sha)
                    if (idx + 1) % CONFIG["checkpoint_every_n"] == 0:
                        cache_mgr.save_fingerprints()
                    extracted_count += 1
                    logger.log("transcription", data["status"], rec_id, duration_sec=time.time() - t0)
                except Exception as exc:
                    data = {
                        "recording_id": rec_id,
                        "participant_id": part_id,
                        "raw_transcript": "",
                        "segments": [],
                        "words": [],
                        "detected_language": None,
                        "language_probability": None,
                        "avg_logprob": None,
                        "no_speech_prob": None,
                        "low_confidence_flag": True,
                        "asr_model": f"faster-whisper-{CONFIG['whisper_model_size']}",
                        "asr_version": env_info["installed_packages"].get("faster_whisper"),
                        "speaker_attribution_available": False,
                        "status": "failed",
                        "error": str(exc),
                    }
                    atomic_write_json(out_json, data)
                    failed_count += 1
                    logger.log("transcription", "failed", rec_id, detail=str(exc), duration_sec=time.time() - t0)

            transcripts[rec_id] = data

        summary_rows.append({
            "recording_id": rec_id,
            "participant_id": part_id,
            "status": data.get("status"),
            "detected_language": data.get("detected_language"),
            "language_probability": safe_float(data.get("language_probability")),
            "avg_logprob": safe_float(data.get("avg_logprob")),
            "no_speech_prob": safe_float(data.get("no_speech_prob")),
            "low_confidence_flag": bool(data.get("low_confidence_flag", True)),
            "n_segments": int(len(data.get("segments", []))),
            "n_words_asr": int(len(data.get("words", []))),
            "char_count": int(len(data.get("raw_transcript", ""))),
            "asr_model": data.get("asr_model"),
            "error": data.get("error"),
        })

    cache_mgr.save_fingerprints()
    summary_df = pd.DataFrame(summary_rows)
    atomic_write_parquet(trans_dir / "transcriptions_summary.parquet", summary_df)
    atomic_write_csv(trans_dir / "asr_quality_report.csv", summary_df)

    # Save ASR QC summary JSON with methodological caveat on disfluency omission
    asr_qc = {
        "total_eligible_recordings": n_total,
        "reused_from_cache": reused_count,
        "newly_transcribed": extracted_count,
        "failed_or_unavailable": failed_count,
        "low_confidence_count": int(summary_df["low_confidence_flag"].sum()) if not summary_df.empty else 0,
        "language_distribution": summary_df["detected_language"].value_counts(dropna=False).to_dict() if not summary_df.empty else {},
        "methodological_note": (
            "ASR systems (including Whisper) may omit or normalize filled pauses, repetitions, "
            "and false starts. Missing transcript disfluencies are NOT proof of absence; always "
            "interpret transcript-derived disfluencies alongside audio-derived pause metrics "
            "and inspect a representative manual subset."
        ),
    }
    atomic_write_json(trans_dir / "asr_quality_summary.json", asr_qc)

    # Free Whisper model from CPU RAM before next stages
    if whisper_model is not None:
        del whisper_model
        gc.collect()

    print(f"[STAGE 2 COMPLETE] Transcription: reused={reused_count}, newly_transcribed={extracted_count}, failed/unavailable={failed_count}")
    return transcripts


# ==============================================================================
# SECTION 6: SPEAKER DIARIZATION PIPELINE (PYANNOTE OR DOCUMENTED FALLBACK)
# ==============================================================================

def _acoustic_diarization_fallback(y: "np.ndarray", sr: int) -> Dict[str, Any]:
    """
    Lightweight unsupervised energy-VAD + spectral/MFCC clustering fallback when
    pyannote.audio or HF_TOKEN is unavailable. Clearly marked as low-reliability
    so downstream Experiment 7 knows target-speaker attribution is NOT guaranteed.
    """
    import numpy as np
    from scipy.signal import stft

    frame_len = int(0.025 * sr)
    hop_len = int(0.010 * sr)
    n_frames = max(1, 1 + (len(y) - frame_len) // hop_len)
    rms = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = y[i * hop_len: i * hop_len + frame_len]
        rms[i] = float(np.sqrt(np.mean(seg ** 2) + 1e-12))

    # Adaptive speech threshold (30th percentile + 15% of dynamic range)
    thr = float(np.percentile(rms, 30) + 0.15 * (np.percentile(rms, 95) - np.percentile(rms, 30)))
    is_speech = rms > max(thr, 1e-4)

    # Merge contiguous speech frames into segments (>= 0.25s, bridging gaps < 0.25s)
    segments: List[Dict[str, Any]] = []
    in_seg = False
    start_f = 0
    for i, flag in enumerate(is_speech):
        if flag and not in_seg:
            start_f = i
            in_seg = True
        elif not flag and in_seg:
            s_t = start_f * hop_len / float(sr)
            e_t = i * hop_len / float(sr)
            if e_t - s_t >= 0.25:
                segments.append({"start": round(s_t, 3), "end": round(e_t, 3), "speaker": "SPEAKER_00"})
            in_seg = False
    if in_seg:
        s_t = start_f * hop_len / float(sr)
        e_t = len(y) / float(sr)
        if e_t - s_t >= 0.25:
            segments.append({"start": round(s_t, 3), "end": round(e_t, 3), "speaker": "SPEAKER_00"})

    # Merge very close segments (< 0.25s gap)
    merged: List[Dict[str, Any]] = []
    for seg in segments:
        if merged and (seg["start"] - merged[-1]["end"]) < 0.25:
            merged[-1]["end"] = seg["end"]
        else:
            merged.append(seg)

    # Attempt 2-cluster spectral separation only if >= 4 speech segments and sklearn available
    n_speakers_est = 1 if merged else 0
    try:
        if len(merged) >= 4:
            from sklearn.cluster import AgglomerativeClustering  # type: ignore
            from sklearn.metrics import silhouette_score  # type: ignore
            feats = []
            for seg in merged:
                s_idx = max(0, int(seg["start"] * sr))
                e_idx = min(len(y), int(seg["end"] * sr))
                chunk = y[s_idx:e_idx]
                _, _, Z = stft(chunk, fs=sr, nperseg=min(512, max(64, len(chunk))))
                mag = np.abs(Z)
                log_spec = np.log1p(np.mean(mag, axis=1))
                # Downsample spectrum to 16 bins
                bins = np.array_split(log_spec, 16)
                feats.append([float(np.mean(b)) for b in bins])
            X = np.asarray(feats, dtype=np.float32)
            X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-6)
            cl = AgglomerativeClustering(n_clusters=2).fit_predict(X)
            sil = float(silhouette_score(X, cl))
            if sil >= 0.28:
                n_speakers_est = 2
                for seg, lbl in zip(merged, cl):
                    seg["speaker"] = f"SPEAKER_{int(lbl):02d}"
    except Exception:
        pass

    return {
        "segments": merged,
        "n_speakers": n_speakers_est,
        "diarization_method": "acoustic_vad_clustering_fallback",
        "reliability_flag": "low_unsupervised_fallback",
        "target_speaker_attribution_reliable": False,
        "status": "completed_fallback",
        "note": (
            "pyannote.audio unavailable or unauthorized (no HF_TOKEN). Used unsupervised acoustic VAD/clustering; "
            "target-speaker attribution is marked unreliable so interviewer-vs-target ratios are not fabricated."
        ),
    }


def run_speaker_diarization_pipeline(
    manifest_df: "pd.DataFrame",
    recording_path_map: Dict[str, Path],
    transcripts: Dict[str, Dict[str, Any]],
    output_root: Path,
    cache_mgr: PersistentCacheManager,
    logger: ExtractionLogger,
    env_info: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """
    Run speaker diarization once per valid recording. Uses pyannote.audio when
    installed & HF_TOKEN is configured; otherwise runs documented fallback and
    explicitly flags speaker attribution reliability.
    """
    import pandas as pd

    print("\n" + "=" * 80)
    print("STAGE 3: SPEAKER DIARIZATION & CONVERSATIONAL SEGMENTATION")
    print("=" * 80)

    diar_dir = output_root / "02_Speaker_Diarization"
    per_rec_dir = diar_dir / "per_recording"
    per_rec_dir.mkdir(parents=True, exist_ok=True)

    hf_token = get_hf_token_securely()
    use_pyannote = (
        CONFIG["enable_pyannote"]
        and bool(env_info["installed_packages"].get("pyannote.audio"))
        and bool(hf_token)
    )

    diar_config_sig = stable_dict_hash({
        "use_pyannote": use_pyannote,
        "pyannote_model_id": CONFIG["pyannote_model_id"] if use_pyannote else "fallback",
        "pyannote_version": env_info["installed_packages"].get("pyannote.audio"),
    })

    pyannote_pipeline = None
    if use_pyannote:
        try:
            from pyannote.audio import Pipeline  # type: ignore
            print(f"[DIAR] Loading {CONFIG['pyannote_model_id']} on CPU...")
            pyannote_pipeline = Pipeline.from_pretrained(CONFIG["pyannote_model_id"], use_auth_token=hf_token)
        except Exception as exc:
            print(f"[WARN] pyannote.audio failed to initialize ({exc}); switching to documented fallback.")
            pyannote_pipeline = None
            use_pyannote = False
    else:
        print("[DIAR] pyannote.audio not authorized/installed; using documented acoustic VAD fallback (reliability flagged).")

    valid_rows = manifest_df[manifest_df["is_valid_audio"]].reset_index(drop=True)
    diarizations: Dict[str, Dict[str, Any]] = {}
    summary_rows: List[Dict[str, Any]] = []
    reused_count = 0
    extracted_count = 0

    for idx, row in valid_rows.iterrows():
        rec_id = str(row["recording_id"])
        part_id = str(row["participant_id"])
        audio_sha = str(row["audio_sha256"])
        out_json = per_rec_dir / f"{rec_id}.json"
        cache_key = f"diar::{rec_id}"

        if cache_mgr.is_valid_json_cache(cache_key, out_json, audio_sha, diar_config_sig):
            with open(out_json, "r", encoding="utf-8") as f:
                d_data = json.load(f)
            diarizations[rec_id] = d_data
            reused_count += 1
        else:
            t0 = time.time()
            try:
                audio_path = recording_path_map[rec_id]
                if pyannote_pipeline is not None:
                    diar = pyannote_pipeline(str(audio_path))
                    segs = []
                    speakers = set()
                    for turn, _, speaker in diar.itertracks(yield_label=True):
                        speakers.add(str(speaker))
                        segs.append({
                            "start": round(float(turn.start), 3),
                            "end": round(float(turn.end), 3),
                            "speaker": str(speaker),
                        })
                    # Identify dominant speaker as candidate target speaker (heuristic documented)
                    spk_dur: Dict[str, float] = defaultdict(float)
                    for s in segs:
                        spk_dur[s["speaker"]] += max(0.0, s["end"] - s["start"])
                    target_spk = max(spk_dur, key=spk_dur.get) if spk_dur else None

                    # Build target-speaker transcript by aligning ASR segments with dominant speaker
                    tr = transcripts.get(rec_id, {})
                    target_texts = []
                    for aseg in tr.get("segments", []):
                        mid = 0.5 * (safe_float(aseg.get("start")) + safe_float(aseg.get("end")))
                        for dseg in segs:
                            if dseg["start"] <= mid <= dseg["end"] and dseg["speaker"] == target_spk:
                                target_texts.append(aseg.get("text", ""))
                                break

                    d_data = {
                        "recording_id": rec_id,
                        "participant_id": part_id,
                        "segments": segs,
                        "n_speakers": len(speakers),
                        "dominant_speaker_id": target_spk,
                        "target_speaker_transcript": " ".join(target_texts).strip(),
                        "diarization_method": CONFIG["pyannote_model_id"],
                        "reliability_flag": "pyannote_verified",
                        "target_speaker_attribution_reliable": bool(len(speakers) >= 1 and len(segs) >= 1),
                        "status": "completed",
                        "note": "Dominant speaker by total speaking duration designated as candidate target speaker.",
                    }
                else:
                    y16, sr16 = load_standardized_audio(audio_path, CONFIG["speech_model_sr"])
                    fb = _acoustic_diarization_fallback(y16, sr16)
                    d_data = {
                        "recording_id": rec_id,
                        "participant_id": part_id,
                        "dominant_speaker_id": None,
                        "target_speaker_transcript": None,
                        **fb,
                    }

                atomic_write_json(out_json, d_data)
                cache_mgr.record_fingerprint(cache_key, out_json, diar_config_sig, audio_sha256=audio_sha)
                if (idx + 1) % CONFIG["checkpoint_every_n"] == 0:
                    cache_mgr.save_fingerprints()
                extracted_count += 1
                logger.log("diarization", d_data["status"], rec_id, duration_sec=time.time() - t0)
            except Exception as exc:
                d_data = {
                    "recording_id": rec_id,
                    "participant_id": part_id,
                    "segments": [],
                    "n_speakers": 0,
                    "dominant_speaker_id": None,
                    "target_speaker_transcript": None,
                    "diarization_method": "failed",
                    "reliability_flag": "failed",
                    "target_speaker_attribution_reliable": False,
                    "status": "failed",
                    "error": str(exc),
                }
                atomic_write_json(out_json, d_data)
                logger.log("diarization", "failed", rec_id, detail=str(exc), duration_sec=time.time() - t0)

            diarizations[rec_id] = d_data

        summary_rows.append({
            "recording_id": rec_id,
            "participant_id": part_id,
            "status": d_data.get("status"),
            "diarization_method": d_data.get("diarization_method"),
            "reliability_flag": d_data.get("reliability_flag"),
            "n_speakers": int(d_data.get("n_speakers", 0)),
            "n_segments": int(len(d_data.get("segments", []))),
            "target_speaker_attribution_reliable": bool(d_data.get("target_speaker_attribution_reliable", False)),
        })

    cache_mgr.save_fingerprints()
    summary_df = pd.DataFrame(summary_rows)
    atomic_write_parquet(diar_dir / "diarization_summary.parquet", summary_df)
    atomic_write_csv(diar_dir / "diarization_summary.csv", summary_df)

    if pyannote_pipeline is not None:
        del pyannote_pipeline
        gc.collect()

    print(f"[STAGE 3 COMPLETE] Speaker diarization: reused={reused_count}, newly_processed={extracted_count}")
    return diarizations


# ==============================================================================
# SECTION 7: EXPERIMENT 1 — ACOUSTIC FEATURE EXTRACTION (8 DOMAINS)
# ==============================================================================

def _summary_stats(arr: "np.ndarray", prefix: str) -> Dict[str, float]:
    import numpy as np
    from scipy.stats import skew, kurtosis
    a = np.asarray(arr, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {
            f"{prefix}_mean": float("nan"),
            f"{prefix}_std": float("nan"),
            f"{prefix}_median": float("nan"),
            f"{prefix}_min": float("nan"),
            f"{prefix}_max": float("nan"),
            f"{prefix}_iqr": float("nan"),
            f"{prefix}_skew": float("nan"),
            f"{prefix}_kurt": float("nan"),
        }
    return {
        f"{prefix}_mean": safe_float(np.mean(a)),
        f"{prefix}_std": safe_float(np.std(a)),
        f"{prefix}_median": safe_float(np.median(a)),
        f"{prefix}_min": safe_float(np.min(a)),
        f"{prefix}_max": safe_float(np.max(a)),
        f"{prefix}_iqr": safe_float(np.percentile(a, 75) - np.percentile(a, 25)),
        f"{prefix}_skew": safe_float(skew(a)) if a.size > 2 and np.std(a) > 1e-12 else 0.0,
        f"{prefix}_kurt": safe_float(kurtosis(a)) if a.size > 3 and np.std(a) > 1e-12 else 0.0,
    }


def _extract_time_domain(y: "np.ndarray", sr: int) -> Tuple[Dict[str, float], Dict[str, List[str]]]:
    import numpy as np
    from scipy.signal import hilbert

    eps = 1e-12
    n_samples = len(y)
    duration = n_samples / float(sr)
    frame_len = max(64, int(CONFIG["frame_length_ms"] * 1e-3 * sr))
    hop_len = max(32, int(CONFIG["hop_length_ms"] * 1e-3 * sr))
    n_frames = max(1, 1 + max(0, n_samples - frame_len) // hop_len)

    # Frame-level short-time energy, RMS, ZCR
    ste = np.zeros(n_frames, dtype=np.float64)
    rms = np.zeros(n_frames, dtype=np.float64)
    zcr = np.zeros(n_frames, dtype=np.float64)
    for i in range(n_frames):
        seg = y[i * hop_len: i * hop_len + frame_len]
        if seg.size == 0:
            continue
        ste[i] = float(np.sum(seg.astype(np.float64) ** 2))
        rms[i] = float(np.sqrt(ste[i] / seg.size + eps))
        zcr[i] = float(np.mean(np.abs(np.diff(np.signbit(seg).astype(np.int8)))))

    # Energy entropy (10 sub-frames per window across signal)
    sub_blocks = np.array_split(y.astype(np.float64) ** 2, min(100, max(10, n_frames)))
    sub_e = np.array([float(np.sum(b)) for b in sub_blocks], dtype=np.float64)
    p_e = sub_e / (np.sum(sub_e) + eps)
    energy_entropy = float(-np.sum(p_e * np.log2(p_e + eps)))

    # Signal power, peak-to-peak, crest factor
    sig_power = float(np.mean(y.astype(np.float64) ** 2))
    rms_global = math.sqrt(sig_power + eps)
    max_amp = float(np.max(y))
    min_amp = float(np.min(y))
    p2p = max_amp - min_amp
    crest = float(np.max(np.abs(y)) / (rms_global + eps))

    # Autocorrelation & lag-based correlations (1ms, 5ms, 10ms, 20ms)
    y_norm = y.astype(np.float64) - np.mean(y)
    denom = float(np.dot(y_norm, y_norm) + eps)
    lag_corrs = {}
    for lag_ms in (1, 5, 10, 20):
        lag = max(1, int(lag_ms * 1e-3 * sr))
        if lag < len(y_norm):
            lag_corrs[lag_ms] = float(np.dot(y_norm[:-lag], y_norm[lag:]) / denom)
        else:
            lag_corrs[lag_ms] = float("nan")
    ac_peak = max([v for v in lag_corrs.values() if math.isfinite(v)], default=float("nan"))

    # Silence ratio & speech duration (adaptive RMS threshold, preserving internal pauses)
    rms_thr = max(1e-4, float(np.percentile(rms, 20) + 0.12 * (np.percentile(rms, 95) - np.percentile(rms, 20))))
    is_silent = rms <= rms_thr
    silence_ratio = float(np.mean(is_silent))
    speech_ratio = 1.0 - silence_ratio
    est_speech_dur = speech_ratio * duration
    speech_to_silence = float(speech_ratio / (silence_ratio + 1e-6))

    # Signal envelope statistics (decimated analytic Hilbert envelope for CPU efficiency)
    decim = max(1, sr // 1000)
    y_sub = y[::decim].astype(np.float64)
    env = np.abs(hilbert(y_sub)) if y_sub.size > 16 else np.abs(y_sub)

    feats: Dict[str, float] = {
        "td_mean_amplitude": safe_float(np.mean(y)),
        "td_abs_mean_amplitude": safe_float(np.mean(np.abs(y))),
        "td_max_amplitude": safe_float(max_amp),
        "td_min_amplitude": safe_float(min_amp),
        "td_amplitude_std": safe_float(np.std(y)),
        "td_signal_variance": safe_float(np.var(y)),
        "td_rms_energy_global": safe_float(rms_global),
        "td_rms_energy_mean": safe_float(np.mean(rms)),
        "td_rms_energy_std": safe_float(np.std(rms)),
        "td_short_time_energy_mean": safe_float(np.mean(ste)),
        "td_short_time_energy_std": safe_float(np.std(ste)),
        "td_zero_crossing_rate_mean": safe_float(np.mean(zcr)),
        "td_zero_crossing_rate_std": safe_float(np.std(zcr)),
        "td_energy_entropy": safe_float(energy_entropy),
        "td_signal_power": safe_float(sig_power),
        "td_peak_to_peak_amplitude": safe_float(p2p),
        "td_crest_factor": safe_float(crest),
        "td_autocorrelation_peak": safe_float(ac_peak),
        "td_lag_corr_1ms": safe_float(lag_corrs[1]),
        "td_lag_corr_5ms": safe_float(lag_corrs[5]),
        "td_lag_corr_10ms": safe_float(lag_corrs[10]),
        "td_lag_corr_20ms": safe_float(lag_corrs[20]),
        "td_silence_ratio": safe_float(silence_ratio),
        "td_speech_to_silence_ratio": safe_float(speech_to_silence),
        "td_recording_duration_sec": safe_float(duration),
        "td_estimated_speech_duration_sec": safe_float(est_speech_dur),
    }
    feats.update(_summary_stats(env, "td_envelope"))

    groups = {
        "mean_amplitude": ["td_mean_amplitude"],
        "abs_mean_amplitude": ["td_abs_mean_amplitude"],
        "max_amplitude": ["td_max_amplitude"],
        "min_amplitude": ["td_min_amplitude"],
        "amplitude_std": ["td_amplitude_std"],
        "signal_variance": ["td_signal_variance"],
        "rms_energy": ["td_rms_energy_global", "td_rms_energy_mean", "td_rms_energy_std"],
        "short_time_energy": ["td_short_time_energy_mean", "td_short_time_energy_std"],
        "zero_crossing_rate": ["td_zero_crossing_rate_mean", "td_zero_crossing_rate_std"],
        "energy_entropy": ["td_energy_entropy"],
        "signal_power": ["td_signal_power"],
        "peak_to_peak_amplitude": ["td_peak_to_peak_amplitude"],
        "crest_factor": ["td_crest_factor"],
        "autocorrelation": ["td_autocorrelation_peak"],
        "lag_correlation": ["td_lag_corr_1ms", "td_lag_corr_5ms", "td_lag_corr_10ms", "td_lag_corr_20ms"],
        "silence_ratio": ["td_silence_ratio"],
        "speech_to_silence_ratio": ["td_speech_to_silence_ratio"],
        "recording_duration": ["td_recording_duration_sec"],
        "estimated_speech_duration": ["td_estimated_speech_duration_sec"],
        "signal_envelope_stats": [k for k in feats if k.startswith("td_envelope_")],
    }
    return feats, groups


def _extract_frequency_and_tf_domain(
    y: "np.ndarray", sr: int, rec_id: str, frame_dir: Path
) -> Tuple[Dict[str, float], Dict[str, List[str]], Dict[str, float], Dict[str, List[str]]]:
    import numpy as np
    from scipy.signal import welch, stft
    from scipy.stats import skew, kurtosis

    eps = 1e-12
    n_fft = 1024
    hop_len = max(64, int(CONFIG["hop_length_ms"] * 1e-3 * sr))

    # --- Global Welch PSD (Frequency domain) ---
    freqs_psd, psd = welch(y.astype(np.float64), fs=sr, nperseg=min(2048, len(y)))
    psd_sum = float(np.sum(psd) + eps)
    psd_norm = psd / psd_sum

    spec_centroid = float(np.sum(freqs_psd * psd_norm))
    spec_bw = float(np.sqrt(np.sum(((freqs_psd - spec_centroid) ** 2) * psd_norm)))
    cumsum_psd = np.cumsum(psd_norm)
    rolloff_idx = int(np.searchsorted(cumsum_psd, 0.85))
    spec_rolloff = float(freqs_psd[min(rolloff_idx, len(freqs_psd) - 1)])
    spec_flatness = float(np.exp(np.mean(np.log(psd + eps))) / (np.mean(psd) + eps))
    spec_entropy = float(-np.sum(psd_norm * np.log2(psd_norm + eps)) / math.log2(len(psd_norm) + eps))
    spec_skew = float(np.sum(((freqs_psd - spec_centroid) ** 3) * psd_norm) / ((spec_bw ** 3) + eps))
    spec_kurt = float(np.sum(((freqs_psd - spec_centroid) ** 4) * psd_norm) / ((spec_bw ** 4) + eps))
    # Spectral slope via linear regression of log10(PSD) vs frequency (kHz)
    log_psd = np.log10(psd + eps)
    fk = freqs_psd / 1000.0
    slope = float(np.polyfit(fk, log_psd, 1)[0]) if len(fk) > 2 else float("nan")
    dom_freq = float(freqs_psd[int(np.argmax(psd))])

    # --- STFT for time-varying spectral & harmonic/noise decomposition ---
    f_stft, t_stft, Zxx = stft(y.astype(np.float64), fs=sr, nperseg=n_fft, noverlap=max(0, n_fft - hop_len))
    mag = np.abs(Zxx)
    power_spec = mag ** 2
    mag_col_sum = np.sum(mag, axis=0) + eps
    mag_norm = mag / mag_col_sum

    tv_centroid = np.sum(f_stft[:, None] * mag_norm, axis=0)
    tv_bw = np.sqrt(np.sum(((f_stft[:, None] - tv_centroid[None, :]) ** 2) * mag_norm, axis=0))
    tv_cumsum = np.cumsum(mag_norm, axis=0)
    tv_rolloff_idx = np.argmax(tv_cumsum >= 0.85, axis=0)
    tv_rolloff = f_stft[tv_rolloff_idx]
    mag_diff = np.diff(mag_norm, axis=1)
    tv_flux = np.sqrt(np.sum(np.maximum(mag_diff, 0.0) ** 2, axis=0)) if mag.shape[1] > 1 else np.array([0.0])
    frame_energy = np.sum(power_spec, axis=0)

    # Spectral contrast (6 octave-like bands) & harmonic/percussive (noise) energy
    try:
        import librosa  # type: ignore
        contrast = librosa.feature.spectral_contrast(S=mag, sr=sr, n_fft=n_fft)
        contrast_mean = float(np.mean(contrast))
        contrast_std = float(np.std(contrast))
        y_harm, y_perc = librosa.effects.hpss(y)
        harm_energy = float(np.mean(y_harm ** 2))
        noise_energy = float(np.mean(y_perc ** 2))
        mel_spec = librosa.feature.melspectrogram(S=power_spec, sr=sr, n_mels=64)
        log_mel = librosa.power_to_db(mel_spec + eps)
        cqt_mag = np.abs(librosa.cqt(y=y, sr=sr, hop_length=hop_len, n_bins=48))
    except Exception:
        # Clean NumPy/SciPy fallback
        band_edges = np.geomspace(max(20.0, f_stft[1]), f_stft[-1], 7)
        c_vals = []
        for b in range(6):
            mask = (f_stft >= band_edges[b]) & (f_stft < band_edges[b + 1])
            if np.any(mask):
                sub = mag[mask, :]
                c_vals.append(float(np.percentile(sub, 90) - np.percentile(sub, 10)))
        contrast_mean = float(np.mean(c_vals)) if c_vals else float("nan")
        contrast_std = float(np.std(c_vals)) if c_vals else float("nan")
        # Median-filter spectral harmonic/noise separation proxy
        from scipy.ndimage import median_filter
        h_mag = median_filter(mag, size=(1, min(17, max(1, mag.shape[1]))))
        n_mag = np.maximum(mag - h_mag, 0.0)
        harm_energy = float(np.mean(h_mag ** 2))
        noise_energy = float(np.mean(n_mag ** 2))
        mel_spec = power_spec[:64, :] if power_spec.shape[0] >= 64 else power_spec
        log_mel = 10.0 * np.log10(mel_spec + eps)
        cqt_mag = np.empty((0, 0), dtype=np.float32)

    # Frequency-band energies (speech-science justified bands)
    band_energies: Dict[str, float] = {}
    rel_band_energies: Dict[str, float] = {}
    for bname, (f_lo, f_hi) in CONFIG["frequency_bands_hz"].items():
        mask = (freqs_psd >= f_lo) & (freqs_psd < f_hi)
        be = float(np.sum(psd[mask])) if np.any(mask) else 0.0
        band_energies[f"fd_band_energy_{bname}"] = safe_float(be)
        rel_band_energies[f"fd_rel_band_energy_{bname}"] = safe_float(be / psd_sum)

    # Band-energy ratios (low/high, F1/F2, voiced-core/fricative)
    e_low = band_energies["fd_band_energy_f0_80_300"] + band_energies["fd_band_energy_f1_300_1000"]
    e_high = band_energies["fd_band_energy_f3_f4_2500_4000"] + band_energies["fd_band_energy_fricative_4000_8000"]
    band_ratios = {
        "fd_ratio_low_to_high": safe_float(e_low / (e_high + eps)),
        "fd_ratio_f1_to_f2": safe_float(band_energies["fd_band_energy_f1_300_1000"] / (band_energies["fd_band_energy_f2_1000_2500"] + eps)),
        "fd_ratio_f0_to_fricative": safe_float(band_energies["fd_band_energy_f0_80_300"] / (band_energies["fd_band_energy_fricative_4000_8000"] + eps)),
    }

    # Spectral energy distribution quartiles (25%, 50%, 75% energy frequencies)
    q25_f = float(freqs_psd[min(int(np.searchsorted(cumsum_psd, 0.25)), len(freqs_psd) - 1)])
    q50_f = float(freqs_psd[min(int(np.searchsorted(cumsum_psd, 0.50)), len(freqs_psd) - 1)])
    q75_f = float(freqs_psd[min(int(np.searchsorted(cumsum_psd, 0.75)), len(freqs_psd) - 1)])

    fd_feats: Dict[str, float] = {
        "fd_spectral_centroid": safe_float(spec_centroid),
        "fd_spectral_bandwidth": safe_float(spec_bw),
        "fd_spectral_rolloff_85": safe_float(spec_rolloff),
        "fd_spectral_flux_mean": safe_float(np.mean(tv_flux)),
        "fd_spectral_flux_std": safe_float(np.std(tv_flux)),
        "fd_spectral_contrast_mean": safe_float(contrast_mean),
        "fd_spectral_contrast_std": safe_float(contrast_std),
        "fd_spectral_flatness": safe_float(spec_flatness),
        "fd_spectral_entropy": safe_float(spec_entropy),
        "fd_spectral_skewness": safe_float(spec_skew),
        "fd_spectral_kurtosis": safe_float(spec_kurt),
        "fd_spectral_slope": safe_float(slope),
        "fd_dominant_frequency": safe_float(dom_freq),
        "fd_harmonic_energy": safe_float(harm_energy),
        "fd_noise_energy": safe_float(noise_energy),
        "fd_spec_energy_q25_hz": safe_float(q25_f),
        "fd_spec_energy_q50_hz": safe_float(q50_f),
        "fd_spec_energy_q75_hz": safe_float(q75_f),
        **band_energies,
        **rel_band_energies,
        **band_ratios,
    }
    fd_groups = {
        "spectral_centroid": ["fd_spectral_centroid"],
        "spectral_bandwidth": ["fd_spectral_bandwidth"],
        "spectral_rolloff": ["fd_spectral_rolloff_85"],
        "spectral_flux": ["fd_spectral_flux_mean", "fd_spectral_flux_std"],
        "spectral_contrast": ["fd_spectral_contrast_mean", "fd_spectral_contrast_std"],
        "spectral_flatness": ["fd_spectral_flatness"],
        "spectral_entropy": ["fd_spectral_entropy"],
        "spectral_skewness": ["fd_spectral_skewness"],
        "spectral_kurtosis": ["fd_spectral_kurtosis"],
        "spectral_slope": ["fd_spectral_slope"],
        "dominant_frequency": ["fd_dominant_frequency"],
        "harmonic_energy": ["fd_harmonic_energy"],
        "noise_energy": ["fd_noise_energy"],
        "frequency_band_energy": list(band_energies.keys()),
        "relative_frequency_band_energy": list(rel_band_energies.keys()),
        "band_energy_ratios": list(band_ratios.keys()),
        "spectral_energy_distribution": ["fd_spec_energy_q25_hz", "fd_spec_energy_q50_hz", "fd_spec_energy_q75_hz"],
    }

    # --- Save large Time-Frequency matrices to HDF5 (never CSV) ---
    if CONFIG["save_frame_level_h5"]:
        h5_path = frame_dir / f"{rec_id}_time_frequency.h5"
        try:
            import h5py  # type: ignore
            tmp_h5 = h5_path.with_suffix(".h5.tmp")
            with h5py.File(tmp_h5, "w") as hf:
                hf.attrs["recording_id"] = rec_id
                hf.attrs["sampling_rate"] = sr
                hf.create_dataset("stft_magnitude", data=mag.astype(np.float32), compression="gzip", compression_opts=4)
                hf.create_dataset("stft_power", data=power_spec.astype(np.float32), compression="gzip", compression_opts=4)
                hf.create_dataset("mel_spectrogram", data=mel_spec.astype(np.float32), compression="gzip", compression_opts=4)
                hf.create_dataset("log_mel_spectrogram", data=log_mel.astype(np.float32), compression="gzip", compression_opts=4)
                if cqt_mag.size > 0:
                    hf.create_dataset("cqt_magnitude", data=cqt_mag.astype(np.float32), compression="gzip", compression_opts=4)
            os.replace(tmp_h5, h5_path)
        except Exception:
            # Fallback to compressed NPZ if h5py unavailable
            npz_path = frame_dir / f"{rec_id}_time_frequency.npz"
            atomic_write_npz(
                npz_path,
                stft_magnitude=mag.astype(np.float32),
                stft_power=power_spec.astype(np.float32),
                mel_spectrogram=mel_spec.astype(np.float32),
                log_mel_spectrogram=log_mel.astype(np.float32),
            )

    # Time-frequency recording-level summary features
    tf_feats: Dict[str, float] = {}
    tf_feats.update(_summary_stats(tv_centroid, "tf_centroid"))
    tf_feats.update(_summary_stats(tv_bw, "tf_bandwidth"))
    tf_feats.update(_summary_stats(tv_rolloff, "tf_rolloff"))
    tf_feats.update(_summary_stats(tv_flux, "tf_flux"))
    tf_feats.update(_summary_stats(frame_energy, "tf_frame_energy"))
    tf_feats.update(_summary_stats(log_mel.mean(axis=0), "tf_logmel_frame"))
    if cqt_mag.size > 0:
        tf_feats.update(_summary_stats(cqt_mag.mean(axis=0), "tf_cqt_frame"))
    else:
        tf_feats["tf_cqt_frame_mean"] = float("nan")
        tf_feats["tf_cqt_frame_std"] = float("nan")

    # Sub-band frame energy stats (4 equal log-mel sub-bands)
    sub_bands = np.array_split(log_mel, 4, axis=0)
    for sb_i, sb in enumerate(sub_bands):
        tf_feats[f"tf_subband_{sb_i + 1}_mean"] = safe_float(np.mean(sb))
        tf_feats[f"tf_subband_{sb_i + 1}_std"] = safe_float(np.std(sb))

    tf_groups = {
        "time_varying_spectral_centroid": [k for k in tf_feats if k.startswith("tf_centroid_")],
        "time_varying_bandwidth": [k for k in tf_feats if k.startswith("tf_bandwidth_")],
        "time_varying_rolloff": [k for k in tf_feats if k.startswith("tf_rolloff_")],
        "time_varying_spectral_flux": [k for k in tf_feats if k.startswith("tf_flux_")],
        "frame_level_energy_distributions": [k for k in tf_feats if k.startswith("tf_frame_energy_")],
        "log_mel_and_cqt_summary": [k for k in tf_feats if k.startswith("tf_logmel_") or k.startswith("tf_cqt_")],
        "subband_energy_features": [k for k in tf_feats if k.startswith("tf_subband_")],
    }
    return fd_feats, fd_groups, tf_feats, tf_groups


def _lpc_to_lpcc(lpc_coeffs: "np.ndarray", n_ceps: int = 13) -> "np.ndarray":
    import numpy as np
    a = -lpc_coeffs[1:]
    p = len(a)
    c = np.zeros(n_ceps, dtype=np.float64)
    for m in range(1, n_ceps + 1):
        val = a[m - 1] if m <= p else 0.0
        for k in range(1, min(m, p + 1)):
            if m - k - 1 >= 0:
                val += (k / float(m)) * c[k - 1] * a[m - k - 1]
        c[m - 1] = val
    return c


def _extract_cepstral_domain(y: "np.ndarray", sr: int) -> Tuple[Dict[str, float], Dict[str, List[str]]]:
    """
    Extract MFCC, Delta MFCC, Delta-Delta MFCC, LFCC, GFCC, PLP, LPCC, CQCC,
    and RASTA-PLP, preserving individual coefficient statistics.
    """
    import numpy as np
    from scipy.fftpack import dct
    from scipy.signal import stft, lfilter

    eps = 1e-12
    n_ceps = 13
    n_fft = 1024
    hop_len = max(64, int(CONFIG["hop_length_ms"] * 1e-3 * sr))

    feats: Dict[str, float] = {}
    groups: Dict[str, List[str]] = defaultdict(list)

    def _add_coeff_matrix(mat: "np.ndarray", prefix: str, group_name: str) -> None:
        # mat shape: (n_coeffs, n_frames)
        for i in range(mat.shape[0]):
            k_m = f"{prefix}_c{i + 1:02d}_mean"
            k_s = f"{prefix}_c{i + 1:02d}_std"
            feats[k_m] = safe_float(np.mean(mat[i]))
            feats[k_s] = safe_float(np.std(mat[i]))
            groups[group_name].extend([k_m, k_s])

    f_stft, _, Zxx = stft(y.astype(np.float64), fs=sr, nperseg=n_fft, noverlap=max(0, n_fft - hop_len))
    power_spec = np.abs(Zxx) ** 2

    # 1-3. MFCC, Delta, Delta-Delta
    try:
        import librosa  # type: ignore
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_ceps, n_fft=n_fft, hop_length=hop_len)
        d1 = librosa.feature.delta(mfcc, order=1) if mfcc.shape[1] >= 9 else np.zeros_like(mfcc)
        d2 = librosa.feature.delta(mfcc, order=2) if mfcc.shape[1] >= 9 else np.zeros_like(mfcc)
    except Exception:
        # Pure SciPy Mel-filterbank MFCC fallback
        n_mels = 40
        mel_lo = 2595.0 * np.log10(1.0 + 0.0 / 700.0)
        mel_hi = 2595.0 * np.log10(1.0 + (sr / 2.0) / 700.0)
        mel_pts = np.linspace(mel_lo, mel_hi, n_mels + 2)
        hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
        fb = np.zeros((n_mels, len(f_stft)), dtype=np.float64)
        for m in range(n_mels):
            l_f, c_f, r_f = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
            up = (f_stft - l_f) / max(c_f - l_f, eps)
            dn = (r_f - f_stft) / max(r_f - c_f, eps)
            fb[m] = np.maximum(0.0, np.minimum(up, dn))
        mel_e = np.dot(fb, power_spec) + eps
        mfcc = dct(np.log(mel_e), type=2, axis=0, norm="ortho")[:n_ceps]
        d1 = np.gradient(mfcc, axis=1) if mfcc.shape[1] > 1 else np.zeros_like(mfcc)
        d2 = np.gradient(d1, axis=1) if mfcc.shape[1] > 2 else np.zeros_like(mfcc)

    _add_coeff_matrix(mfcc, "cep_mfcc", "mfcc_features")
    _add_coeff_matrix(d1, "cep_delta_mfcc", "delta_mfcc_features")
    _add_coeff_matrix(d2, "cep_delta2_mfcc", "delta2_mfcc_features")

    # 4. LFCC (Linear-spaced triangular filterbank cepstral coefficients)
    n_lin = 32
    lin_pts = np.linspace(0.0, sr / 2.0, n_lin + 2)
    lin_fb = np.zeros((n_lin, len(f_stft)), dtype=np.float64)
    for m in range(n_lin):
        l_f, c_f, r_f = lin_pts[m], lin_pts[m + 1], lin_pts[m + 2]
        lin_fb[m] = np.maximum(0.0, np.minimum((f_stft - l_f) / max(c_f - l_f, eps), (r_f - f_stft) / max(r_f - c_f, eps)))
    lfcc = dct(np.log(np.dot(lin_fb, power_spec) + eps), type=2, axis=0, norm="ortho")[:n_ceps]
    _add_coeff_matrix(lfcc, "cep_lfcc", "lfcc_features")

    # 5. GFCC (ERB/Gammatone-approximated auditory filterbank cepstral coefficients)
    n_gt = 32
    erb_lo = 21.4 * np.log10(0.00437 * 50.0 + 1.0)
    erb_hi = 21.4 * np.log10(0.00437 * (sr / 2.0) + 1.0)
    erb_pts = np.linspace(erb_lo, erb_hi, n_gt)
    cf_hz = (10.0 ** (erb_pts / 21.4) - 1.0) / 0.00437
    gt_fb = np.zeros((n_gt, len(f_stft)), dtype=np.float64)
    for m, cf in enumerate(cf_hz):
        bw = 1.019 * (24.7 * (0.00437 * cf + 1.0))
        gt_fb[m] = (1.0 + ((f_stft - cf) / max(bw, 1.0)) ** 2) ** (-2.0)
    gt_fb /= (np.sum(gt_fb, axis=1, keepdims=True) + eps)
    gfcc = dct((np.dot(gt_fb, power_spec) + eps) ** (1.0 / 3.0), type=2, axis=0, norm="ortho")[:n_ceps]
    _add_coeff_matrix(gfcc, "cep_gfcc", "gfcc_features")

    # 6. PLP (Bark filterbank + equal-loudness pre-emphasis + cube-root compression + DCT cepstra)
    n_bark = 24
    bark_max = 6.0 * np.arcsinh((sr / 2.0) / 600.0)
    bark_pts = np.linspace(0.0, bark_max, n_bark)
    bark_f = 6.0 * np.arcsinh(f_stft / 600.0)
    bark_fb = np.zeros((n_bark, len(f_stft)), dtype=np.float64)
    for m, bc in enumerate(bark_pts):
        d = bark_f - bc
        bark_fb[m] = np.where(d < -0.5, 10.0 ** (1.0 * (d + 0.5)), np.where(d > 0.5, 10.0 ** (-2.5 * (d - 0.5)), 1.0))
    # Equal-loudness curve approximation
    w2 = (2.0 * np.pi * f_stft) ** 2
    eql = ((w2 + 56.8e6) * (w2 ** 2)) / (((w2 + 6.3e6) ** 2) * (w2 + 0.38e9) + eps)
    eql = eql / (np.max(eql) + eps)
    bark_spec = np.dot(bark_fb, power_spec * eql[:, None]) + eps
    plp = dct(bark_spec ** 0.33, type=2, axis=0, norm="ortho")[:n_ceps]
    _add_coeff_matrix(plp, "cep_plp", "plp_features")

    # 7. RASTA-PLP (RASTA IIR band-pass filter along temporal axis of log-Bark spectrum)
    log_bark = np.log(bark_spec)
    b_rasta = np.array([0.2, 0.1, 0.0, -0.1, -0.2], dtype=np.float64)
    a_rasta = np.array([1.0, -0.94], dtype=np.float64)
    if log_bark.shape[1] >= 6:
        rasta_log = lfilter(b_rasta, a_rasta, log_bark, axis=1)
        rasta_plp = dct(np.exp(np.clip(rasta_log, -20.0, 20.0)) ** 0.33, type=2, axis=0, norm="ortho")[:n_ceps]
    else:
        rasta_plp = plp.copy()
    _add_coeff_matrix(rasta_plp, "cep_rasta_plp", "rasta_plp_features")

    # 8. LPCC (Linear Predictive Cepstral Coefficients on sampled frames)
    frame_len = max(128, int(CONFIG["frame_length_ms"] * 1e-3 * sr))
    n_frames = max(1, 1 + max(0, len(y) - frame_len) // hop_len)
    sample_idx = np.linspace(0, n_frames - 1, min(n_frames, 120), dtype=int)
    lpcc_list = []
    try:
        import librosa  # type: ignore
        for fi in sample_idx:
            seg = y[fi * hop_len: fi * hop_len + frame_len].astype(np.float64)
            if np.std(seg) < 1e-6:
                continue
            seg = seg * np.hamming(len(seg))
            lpc_c = librosa.lpc(seg, order=n_ceps)
            lpcc_list.append(_lpc_to_lpcc(lpc_c, n_ceps=n_ceps))
    except Exception:
        # Levinson-Durbin via Toeplitz solve fallback
        from scipy.linalg import solve_toeplitz
        for fi in sample_idx:
            seg = y[fi * hop_len: fi * hop_len + frame_len].astype(np.float64)
            if np.std(seg) < 1e-6 or len(seg) <= n_ceps + 2:
                continue
            seg = seg * np.hamming(len(seg))
            ac = np.correlate(seg, seg, mode="full")[len(seg) - 1: len(seg) + n_ceps]
            if ac[0] <= eps:
                continue
            try:
                a_sol = solve_toeplitz(ac[:n_ceps], -ac[1: n_ceps + 1])
                lpc_c = np.concatenate(([1.0], a_sol))
                lpcc_list.append(_lpc_to_lpcc(lpc_c, n_ceps=n_ceps))
            except Exception:
                pass
    lpcc_mat = np.asarray(lpcc_list, dtype=np.float64).T if lpcc_list else np.full((n_ceps, 1), np.nan)
    _add_coeff_matrix(lpcc_mat, "cep_lpcc", "lpcc_features")

    # 9. CQCC (Constant-Q Cepstral Coefficients)
    try:
        import librosa  # type: ignore
        cqt_pow = np.abs(librosa.cqt(y=y, sr=sr, hop_length=hop_len, n_bins=48)) ** 2
        cqcc = dct(np.log(cqt_pow + eps), type=2, axis=0, norm="ortho")[:n_ceps]
    except Exception:
        # Log-frequency resampled power spectrum fallback
        log_f = np.geomspace(max(20.0, f_stft[1]), f_stft[-1], 48)
        idx_map = np.searchsorted(f_stft, log_f).clip(0, len(f_stft) - 1)
        cqcc = dct(np.log(power_spec[idx_map, :] + eps), type=2, axis=0, norm="ortho")[:n_ceps]
    _add_coeff_matrix(cqcc, "cep_cqcc", "cqcc_features")

    return feats, dict(groups)


def _extract_wavelet_domain(y: "np.ndarray", sr: int) -> Tuple[Dict[str, float], Dict[str, List[str]]]:
    """
    Extract DWT (Daubechies db4, Symlets sym5, Coiflets coif3), WPT, and CWT
    wavelet energy, relative energy, entropy, variance, coefficient stats, and
    cross-level energy ratios.
    """
    import numpy as np
    eps = 1e-12
    feats: Dict[str, float] = {}
    groups: Dict[str, List[str]] = defaultdict(list)

    # Cap signal length to 60s for CPU wavelet efficiency while preserving structure
    y_w = y[: min(len(y), sr * 60)].astype(np.float64)

    try:
        import pywt  # type: ignore
        level = 4
        for wname in ("db4", "sym5", "coif3"):
            coeffs = pywt.wavedec(y_w, wname, level=level)
            # coeffs = [cA_L, cD_L, ..., cD_1]
            energies = [float(np.sum(c ** 2)) for c in coeffs]
            total_e = sum(energies) + eps
            rel_e = [e / total_e for e in energies]
            w_entropy = float(-sum(p * math.log2(p + eps) for p in rel_e))

            # Approximation (index 0) and Detail (indices 1..level) stats
            ca = coeffs[0]
            feats[f"wav_{wname}_approx_mean"] = safe_float(np.mean(ca))
            feats[f"wav_{wname}_approx_std"] = safe_float(np.std(ca))
            feats[f"wav_{wname}_approx_var"] = safe_float(np.var(ca))
            feats[f"wav_{wname}_approx_energy"] = safe_float(energies[0])
            feats[f"wav_{wname}_approx_rel_energy"] = safe_float(rel_e[0])
            groups["dwt_approximation_coeffs"].extend([
                f"wav_{wname}_approx_mean", f"wav_{wname}_approx_std", f"wav_{wname}_approx_var"
            ])
            groups["wavelet_energy"].append(f"wav_{wname}_approx_energy")
            groups["relative_wavelet_energy"].append(f"wav_{wname}_approx_rel_energy")
            groups["wavelet_variance"].append(f"wav_{wname}_approx_var")

            for idx_d, cd in enumerate(coeffs[1:], start=1):
                lvl_tag = f"d{level - idx_d + 1}"
                feats[f"wav_{wname}_{lvl_tag}_std"] = safe_float(np.std(cd))
                feats[f"wav_{wname}_{lvl_tag}_var"] = safe_float(np.var(cd))
                feats[f"wav_{wname}_{lvl_tag}_energy"] = safe_float(energies[idx_d])
                feats[f"wav_{wname}_{lvl_tag}_rel_energy"] = safe_float(rel_e[idx_d])
                groups["dwt_detail_coeffs"].append(f"wav_{wname}_{lvl_tag}_std")
                groups["wavelet_variance"].append(f"wav_{wname}_{lvl_tag}_var")
                groups["wavelet_energy"].append(f"wav_{wname}_{lvl_tag}_energy")
                groups["relative_wavelet_energy"].append(f"wav_{wname}_{lvl_tag}_rel_energy")

            feats[f"wav_{wname}_entropy"] = safe_float(w_entropy)
            feats[f"wav_{wname}_ratio_approx_to_detail"] = safe_float(energies[0] / (sum(energies[1:]) + eps))
            feats[f"wav_{wname}_ratio_low_to_high_detail"] = safe_float(energies[1] / (energies[-1] + eps))
            groups["wavelet_entropy"].append(f"wav_{wname}_entropy")
            groups["wavelet_level_energy_ratios"].extend([
                f"wav_{wname}_ratio_approx_to_detail", f"wav_{wname}_ratio_low_to_high_detail"
            ])

        # Wavelet Packet Transform (db4, level 3 -> 8 terminal nodes)
        wp = pywt.WaveletPacket(data=y_w, wavelet="db4", mode="symmetric", maxlevel=3)
        nodes = [node.data for node in wp.get_level(3, "freq")]
        wp_energies = [float(np.sum(n ** 2)) for n in nodes]
        wp_tot = sum(wp_energies) + eps
        wp_rel = [e / wp_tot for e in wp_energies]
        wp_ent = float(-sum(p * math.log2(p + eps) for p in wp_rel))
        feats["wav_wpt_entropy"] = safe_float(wp_ent)
        groups["wavelet_packet_transform"].append("wav_wpt_entropy")
        for ni, (we, wre) in enumerate(zip(wp_energies, wp_rel)):
            feats[f"wav_wpt_node{ni + 1}_rel_energy"] = safe_float(wre)
            groups["wavelet_packet_transform"].append(f"wav_wpt_node{ni + 1}_rel_energy")

        # CWT on decimated signal (2000 Hz max) for CPU efficiency
        dec = max(1, sr // 2000)
        y_cwt = y_w[::dec][:4000]
        scales = np.arange(1, 17)
        cwt_mat, _ = pywt.cwt(y_cwt, scales, "morl")
        cwt_pow = np.abs(cwt_mat) ** 2
        cwt_scale_e = np.sum(cwt_pow, axis=1)
        cwt_rel = cwt_scale_e / (np.sum(cwt_scale_e) + eps)
        feats["wav_cwt_mean_power"] = safe_float(np.mean(cwt_pow))
        feats["wav_cwt_std_power"] = safe_float(np.std(cwt_pow))
        feats["wav_cwt_scale_entropy"] = safe_float(-np.sum(cwt_rel * np.log2(cwt_rel + eps)))
        feats["wav_cwt_dominant_scale"] = safe_float(scales[int(np.argmax(cwt_scale_e))])
        groups["cwt_features"].extend([
            "wav_cwt_mean_power", "wav_cwt_std_power", "wav_cwt_scale_entropy", "wav_cwt_dominant_scale"
        ])
    except Exception:
        # Mark unavailable cleanly rather than fabricating values
        for key, grp in [
            ("wav_db4_entropy", "wavelet_entropy"),
            ("wav_sym5_entropy", "wavelet_entropy"),
            ("wav_coif3_entropy", "wavelet_entropy"),
            ("wav_wpt_entropy", "wavelet_packet_transform"),
            ("wav_cwt_scale_entropy", "cwt_features"),
        ]:
            feats[key] = float("nan")
            groups[grp].append(key)

    return feats, dict(groups)


def _extract_modulation_domain(y: "np.ndarray", sr: int) -> Tuple[Dict[str, float], Dict[str, List[str]]]:
    """
    Extract modulation spectrum features from amplitude envelope (0.5 - 32 Hz).
    """
    import numpy as np
    from scipy.signal import hilbert, welch, resample_poly

    eps = 1e-12
    # Downsample amplitude envelope to 100 Hz for clean 0.5-32 Hz modulation PSD
    target_env_sr = 100
    decim = max(1, sr // target_env_sr)
    env_raw = np.abs(hilbert(y[::decim].astype(np.float64)))
    env_sr = sr / float(decim)
    env_centered = env_raw - np.mean(env_raw)

    nperseg = min(len(env_centered), int(env_sr * 4))
    if nperseg < 16:
        return {
            "mod_spectral_energy": float("nan"),
            "mod_spectral_centroid": float("nan"),
            "mod_spectral_bandwidth": float("nan"),
            "mod_spectral_entropy": float("nan"),
        }, {"modulation_spectrum": ["mod_spectral_energy", "mod_spectral_centroid", "mod_spectral_bandwidth", "mod_spectral_entropy"]}

    f_mod, p_mod = welch(env_centered, fs=env_sr, nperseg=nperseg)
    mask = (f_mod >= 0.5) & (f_mod <= 32.0)
    f_m = f_mod[mask]
    p_m = p_mod[mask]
    tot_e = float(np.sum(p_m) + eps)
    p_norm = p_m / tot_e

    m_cent = float(np.sum(f_m * p_norm))
    m_bw = float(np.sqrt(np.sum(((f_m - m_cent) ** 2) * p_norm)))
    m_ent = float(-np.sum(p_norm * np.log2(p_norm + eps)) / math.log2(len(p_norm) + eps))
    m_peak_f = float(f_m[int(np.argmax(p_m))]) if p_m.size > 0 else float("nan")

    feats: Dict[str, float] = {
        "mod_peak_frequency_hz": safe_float(m_peak_f),
        "mod_spectral_energy": safe_float(tot_e),
        "mod_spectral_centroid": safe_float(m_cent),
        "mod_spectral_bandwidth": safe_float(m_bw),
        "mod_spectral_entropy": safe_float(m_ent),
    }
    band_cols = []
    for bname, (lo, hi) in CONFIG["modulation_bands_hz"].items():
        bmask = (f_m >= lo) & (f_m < hi)
        be = float(np.sum(p_m[bmask])) if np.any(bmask) else 0.0
        k_abs = f"mod_band_energy_{bname}"
        k_rel = f"mod_rel_band_energy_{bname}"
        feats[k_abs] = safe_float(be)
        feats[k_rel] = safe_float(be / tot_e)
        band_cols.extend([k_abs, k_rel])

    groups = {
        "modulation_spectrum": ["mod_peak_frequency_hz"],
        "modulation_spectral_energy": ["mod_spectral_energy"],
        "modulation_spectral_centroid": ["mod_spectral_centroid"],
        "modulation_bandwidth": ["mod_spectral_bandwidth"],
        "modulation_entropy": ["mod_spectral_entropy"],
        "modulation_band_energy": band_cols,
    }
    return feats, groups


def _extract_nonlinear_domain(y: "np.ndarray", sr: int) -> Tuple[Dict[str, float], Dict[str, List[str]]]:
    """
    Extract nonlinear complexity features on a CPU-feasible decimated speech
    segment with validated parameter lengths:
      ApEn, SampEn, PermEn, Higuchi FD, Katz FD, Hurst exponent, LZC, RQA.
    """
    import numpy as np

    feats: Dict[str, float] = {}
    # Decimate to ~2000 Hz and cap to 2000 samples (1s central active window) for exact O(N^2) feasibility
    dec = max(1, sr // 2000)
    y_dec = y[::dec].astype(np.float64)
    if len(y_dec) > 2000:
        # Select highest-energy 2000-sample active speech window
        win = 2000
        step = 500
        best_i, best_e = 0, -1.0
        for i in range(0, len(y_dec) - win + 1, step):
            e = float(np.sum(y_dec[i: i + win] ** 2))
            if e > best_e:
                best_e, best_i = e, i
        seg = y_dec[best_i: best_i + win]
    else:
        seg = y_dec

    if len(seg) < 128 or np.std(seg) < 1e-8:
        keys = [
            "nl_approx_entropy", "nl_sample_entropy", "nl_perm_entropy",
            "nl_higuchi_fd", "nl_katz_fd", "nl_hurst_exponent",
            "nl_lempel_ziv_complexity", "nl_rqa_recurrence_rate",
            "nl_rqa_determinism", "nl_rqa_laminarity",
        ]
        for k in keys:
            feats[k] = float("nan")
        return feats, {k.replace("nl_", ""): [k] for k in keys}

    # Standardize segment for scale-invariant tolerance
    seg_z = (seg - np.mean(seg)) / (np.std(seg) + 1e-12)
    seg_short = seg_z[: min(len(seg_z), 1000)]

    # antropy features
    apen = sampen = permen = hfd = kfd = lzc = float("nan")
    try:
        import antropy as ant  # type: ignore
        apen = safe_float(ant.app_entropy(seg_short, order=2))
        sampen = safe_float(ant.sample_entropy(seg_short, order=2))
        permen = safe_float(ant.perm_entropy(seg_z, order=3, delay=1, normalize=True))
        hfd = safe_float(ant.higuchi_fd(seg_z, kmax=10))
        kfd = safe_float(ant.katz_fd(seg_z))
        bin_seq = (seg_z > np.median(seg_z)).astype(int)
        lzc = safe_float(ant.lziv_complexity("".join(map(str, bin_seq)), normalize=True))
    except Exception:
        # Verified mathematical fallbacks for Katz FD, PermEn, and LZC
        L = float(np.sum(np.abs(np.diff(seg_z))))
        d = float(np.max(np.abs(seg_z - seg_z[0])))
        n_k = len(seg_z) - 1
        if L > 0 and d > 0:
            kfd = safe_float(math.log10(n_k) / (math.log10(n_k) + math.log10(d / L)))
        # Order-3 permutation entropy
        if len(seg_z) >= 10:
            pats = Counter(tuple(np.argsort(seg_z[i: i + 3])) for i in range(len(seg_z) - 2))
            tot = sum(pats.values())
            probs = [c / tot for c in pats.values()]
            permen = safe_float(-sum(p * math.log2(p) for p in probs) / math.log2(6.0))
        # Binary Lempel-Ziv complexity (Kaspar & Schuster 1987)
        s_bin = "".join("1" if v > 0 else "0" for v in seg_short)
        i, k, l_len, c_lzc, n_s = 0, 1, 1, 1, len(s_bin)
        while k + l_len <= n_s:
            if s_bin[i + k - 1] == s_bin[l_len + k - 1]:
                k += 1
            else:
                i += 1
                if i == l_len:
                    c_lzc += 1
                    l_len += k
                    i, k = 0, 1
        lzc = safe_float(c_lzc * math.log2(n_s) / n_s)

    # Hurst exponent (nolds or R/S fallback)
    hurst = float("nan")
    try:
        import nolds  # type: ignore
        hurst = safe_float(nolds.hurst_rs(seg_short))
    except Exception:
        # Rescaled range (R/S) Hurst estimator
        try:
            lags = [16, 32, 64, 128, 256]
            rs_vals, valid_lags = [], []
            for lag in lags:
                if lag * 2 > len(seg_z):
                    continue
                n_chunks = len(seg_z) // lag
                rs_c = []
                for ci in range(n_chunks):
                    ch = seg_z[ci * lag: (ci + 1) * lag]
                    dev = np.cumsum(ch - np.mean(ch))
                    r_val = float(np.max(dev) - np.min(dev))
                    s_val = float(np.std(ch))
                    if s_val > 1e-8:
                        rs_c.append(r_val / s_val)
                if rs_c:
                    rs_vals.append(math.log(float(np.mean(rs_c))))
                    valid_lags.append(math.log(lag))
            if len(valid_lags) >= 3:
                hurst = safe_float(np.polyfit(valid_lags, rs_vals, 1)[0])
        except Exception:
            pass

    # Recurrence Quantification Analysis (RQA) on phase-space embedded 300-point slice
    rqa_rr = rqa_det = rqa_lam = float("nan")
    try:
        x_r = seg_short[: min(len(seg_short), 300)]
        tau, emb_m = 2, 3
        n_vec = len(x_r) - (emb_m - 1) * tau
        if n_vec >= 30:
            emb = np.column_stack([x_r[j * tau: j * tau + n_vec] for j in range(emb_m)])
            dist = np.linalg.norm(emb[:, None, :] - emb[None, :, :], axis=2)
            eps_r = float(np.percentile(dist, 10))
            rec = (dist <= eps_r).astype(np.int8)
            np.fill_diagonal(rec, 0)
            total_rec = int(np.sum(rec))
            rqa_rr = safe_float(total_rec / float(n_vec * (n_vec - 1)))
            if total_rec > 0:
                # Determinism: fraction of recurrence points forming diagonal lines >= 2
                diag_pts = 0
                for k_off in range(-n_vec + 2, n_vec - 1):
                    if k_off == 0:
                        continue
                    d_line = np.diagonal(rec, offset=k_off)
                    run = 0
                    for v in d_line:
                        if v:
                            run += 1
                        else:
                            if run >= 2:
                                diag_pts += run
                            run = 0
                    if run >= 2:
                        diag_pts += run
                rqa_det = safe_float(diag_pts / float(total_rec))
                # Laminarity: fraction forming vertical lines >= 2
                vert_pts = 0
                for col in range(n_vec):
                    run = 0
                    for v in rec[:, col]:
                        if v:
                            run += 1
                        else:
                            if run >= 2:
                                vert_pts += run
                            run = 0
                    if run >= 2:
                        vert_pts += run
                rqa_lam = safe_float(vert_pts / float(total_rec))
    except Exception:
        pass

    feats = {
        "nl_approx_entropy": apen,
        "nl_sample_entropy": sampen,
        "nl_perm_entropy": permen,
        "nl_higuchi_fd": hfd,
        "nl_katz_fd": kfd,
        "nl_hurst_exponent": hurst,
        "nl_lempel_ziv_complexity": lzc,
        "nl_rqa_recurrence_rate": rqa_rr,
        "nl_rqa_determinism": rqa_det,
        "nl_rqa_laminarity": rqa_lam,
    }
    groups = {
        "approximate_entropy": ["nl_approx_entropy"],
        "sample_entropy": ["nl_sample_entropy"],
        "permutation_entropy": ["nl_perm_entropy"],
        "higuchi_fractal_dimension": ["nl_higuchi_fd"],
        "katz_fractal_dimension": ["nl_katz_fd"],
        "hurst_exponent": ["nl_hurst_exponent"],
        "lempel_ziv_complexity": ["nl_lempel_ziv_complexity"],
        "recurrence_quantification": ["nl_rqa_recurrence_rate", "nl_rqa_determinism", "nl_rqa_laminarity"],
    }
    return feats, groups


def _extract_prosodic_voice_quality(y: "np.ndarray", sr: int) -> Tuple[Dict[str, float], Dict[str, List[str]]]:
    """
    Domain H: Core F0, Intensity, Jitter, Shimmer, HNR, NHR, CPP, Formants F1-F4,
    Formant Bandwidths B1-B4, Spectral Tilt, and Voiced/Unvoiced characteristics.
    Computed ONCE here and referenced by Exp 4 & Exp 6 via provenance.
    """
    import numpy as np
    from scipy.signal import stft

    feats: Dict[str, float] = {
        "pvq_f0_mean": float("nan"), "pvq_f0_median": float("nan"),
        "pvq_f0_min": float("nan"), "pvq_f0_max": float("nan"),
        "pvq_f0_std": float("nan"), "pvq_f0_range": float("nan"),
        "pvq_f0_iqr": float("nan"), "pvq_f0_cv": float("nan"),
        "pvq_intensity_mean_db": float("nan"), "pvq_intensity_std_db": float("nan"),
        "pvq_jitter_local": float("nan"), "pvq_jitter_rap": float("nan"), "pvq_jitter_ppq5": float("nan"),
        "pvq_shimmer_local": float("nan"), "pvq_shimmer_apq3": float("nan"), "pvq_shimmer_apq5": float("nan"),
        "pvq_hnr_db": float("nan"), "pvq_nhr": float("nan"),
        "pvq_cpp_db": float("nan"),
        "pvq_f1_mean": float("nan"), "pvq_f2_mean": float("nan"), "pvq_f3_mean": float("nan"), "pvq_f4_mean": float("nan"),
        "pvq_b1_mean": float("nan"), "pvq_b2_mean": float("nan"), "pvq_b3_mean": float("nan"), "pvq_b4_mean": float("nan"),
        "pvq_spectral_tilt": float("nan"),
        "pvq_voiced_fraction": float("nan"), "pvq_unvoiced_fraction": float("nan"),
    }

    # --- Praat-Parselmouth (gold standard for F0, Jitter, Shimmer, HNR, Formants, CPP) ---
    parselmouth_ok = False
    try:
        import parselmouth  # type: ignore
        from parselmouth.praat import call  # type: ignore
        snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=float(sr))
        pitch = snd.to_pitch(time_step=0.01, pitch_floor=75.0, pitch_ceiling=500.0)
        f0_vals = pitch.selected_array["frequency"]
        voiced_mask = f0_vals > 0
        feats["pvq_voiced_fraction"] = safe_float(np.mean(voiced_mask))
        feats["pvq_unvoiced_fraction"] = safe_float(1.0 - np.mean(voiced_mask))
        f0_v = f0_vals[voiced_mask]
        if f0_v.size > 0:
            f0_m = float(np.mean(f0_v))
            f0_s = float(np.std(f0_v))
            feats["pvq_f0_mean"] = safe_float(f0_m)
            feats["pvq_f0_median"] = safe_float(np.median(f0_v))
            feats["pvq_f0_min"] = safe_float(np.min(f0_v))
            feats["pvq_f0_max"] = safe_float(np.max(f0_v))
            feats["pvq_f0_std"] = safe_float(f0_s)
            feats["pvq_f0_range"] = safe_float(np.max(f0_v) - np.min(f0_v))
            feats["pvq_f0_iqr"] = safe_float(np.percentile(f0_v, 75) - np.percentile(f0_v, 25))
            feats["pvq_f0_cv"] = safe_float(f0_s / (f0_m + 1e-12))

        intensity = snd.to_intensity(time_step=0.01)
        int_vals = intensity.values[0]
        int_vals = int_vals[np.isfinite(int_vals)]
        if int_vals.size > 0:
            feats["pvq_intensity_mean_db"] = safe_float(np.mean(int_vals))
            feats["pvq_intensity_std_db"] = safe_float(np.std(int_vals))

        # PointProcess for Jitter & Shimmer
        pp = call(snd, "To PointProcess (periodic, cc)", 75.0, 500.0)
        feats["pvq_jitter_local"] = safe_float(call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3))
        feats["pvq_jitter_rap"] = safe_float(call(pp, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3))
        feats["pvq_jitter_ppq5"] = safe_float(call(pp, "Get jitter (ppq5)", 0, 0, 0.0001, 0.02, 1.3))
        feats["pvq_shimmer_local"] = safe_float(call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
        feats["pvq_shimmer_apq3"] = safe_float(call([snd, pp], "Get shimmer (apq3)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
        feats["pvq_shimmer_apq5"] = safe_float(call([snd, pp], "Get shimmer (apq5)", 0, 0, 0.0001, 0.02, 1.3, 1.6))

        # HNR & NHR
        harm = call(snd, "To Harmonicity (cc)", 0.01, 75.0, 0.1, 1.0)
        hnr_val = safe_float(call(harm, "Get mean", 0, 0))
        feats["pvq_hnr_db"] = hnr_val
        if math.isfinite(hnr_val):
            feats["pvq_nhr"] = safe_float(10.0 ** (-hnr_val / 10.0))

        # Cepstral Peak Prominence (CPPS via Praat PowerCepstrogram)
        try:
            pcg = call(snd, "To PowerCepstrogram", 60.0, 0.002, 5000.0, 50.0)
            feats["pvq_cpp_db"] = safe_float(call(pcg, "Get CPPS", False, 0.01, 0.001, 60.0, 330.0, 0.05, "Parabolic", 0.001, 0.0, "Straight", "Robust"))
        except Exception:
            pass

        # Formants F1-F4 & Bandwidths B1-B4 (Burg method)
        formant = snd.to_formant_burg(time_step=0.02, max_number_of_formants=5, maximum_formant=5500.0)
        ts = formant.ts()
        for fi in range(1, 5):
            f_list, b_list = [], []
            for t_val in ts[:: max(1, len(ts) // 250)]:
                fv = formant.get_value_at_time(fi, t_val)
                bv = formant.get_bandwidth_at_time(fi, t_val)
                if fv is not None and math.isfinite(fv) and fv > 0:
                    f_list.append(fv)
                if bv is not None and math.isfinite(bv) and bv > 0:
                    b_list.append(bv)
            if f_list:
                feats[f"pvq_f{fi}_mean"] = safe_float(np.median(f_list))
            if b_list:
                feats[f"pvq_b{fi}_mean"] = safe_float(np.median(b_list))
        parselmouth_ok = True
    except Exception:
        pass

    # If parselmouth was unavailable, compute acoustic F0/intensity/CPP fallbacks cleanly
    if not parselmouth_ok:
        # Intensity (dB SPL proxy)
        hop = max(64, int(0.01 * sr))
        win = max(128, int(0.025 * sr))
        n_f = max(1, 1 + max(0, len(y) - win) // hop)
        db_arr = np.array([
            10.0 * math.log10(float(np.mean(y[i * hop: i * hop + win] ** 2)) + 1e-12)
            for i in range(n_f)
        ])
        feats["pvq_intensity_mean_db"] = safe_float(np.mean(db_arr))
        feats["pvq_intensity_std_db"] = safe_float(np.std(db_arr))
        try:
            import librosa  # type: ignore
            f0, vflag, _ = librosa.pyin(y, fmin=75.0, fmax=500.0, sr=sr, hop_length=hop)
            v_ok = np.isfinite(f0) & (f0 > 0)
            feats["pvq_voiced_fraction"] = safe_float(np.mean(v_ok))
            feats["pvq_unvoiced_fraction"] = safe_float(1.0 - np.mean(v_ok))
            f0_v = f0[v_ok]
            if f0_v.size > 0:
                feats["pvq_f0_mean"] = safe_float(np.mean(f0_v))
                feats["pvq_f0_median"] = safe_float(np.median(f0_v))
                feats["pvq_f0_min"] = safe_float(np.min(f0_v))
                feats["pvq_f0_max"] = safe_float(np.max(f0_v))
                feats["pvq_f0_std"] = safe_float(np.std(f0_v))
                feats["pvq_f0_range"] = safe_float(np.max(f0_v) - np.min(f0_v))
                feats["pvq_f0_iqr"] = safe_float(np.percentile(f0_v, 75) - np.percentile(f0_v, 25))
                feats["pvq_f0_cv"] = safe_float(np.std(f0_v) / (np.mean(f0_v) + 1e-12))
        except Exception:
            pass

    # Spectral tilt (dB/octave regression slope on log-power spectrum between 100 Hz and 4000 Hz)
    f_stft, _, Zxx = stft(y.astype(np.float64), fs=sr, nperseg=1024)
    mean_pow = np.mean(np.abs(Zxx) ** 2, axis=1) + 1e-12
    mask_tilt = (f_stft >= 100.0) & (f_stft <= min(4000.0, sr / 2.0))
    if np.sum(mask_tilt) > 4:
        log_f = np.log2(f_stft[mask_tilt])
        db_p = 10.0 * np.log10(mean_pow[mask_tilt])
        feats["pvq_spectral_tilt"] = safe_float(np.polyfit(log_f, db_p, 1)[0])

    # CPP fallback via real cepstrum if Praat CPPS wasn't computed
    if not math.isfinite(feats["pvq_cpp_db"]):
        try:
            log_spec = np.log(np.abs(Zxx) + 1e-12)
            ceps = np.fft.irfft(log_spec, axis=0)
            q_lo = max(1, int(sr / 500.0))
            q_hi = min(ceps.shape[0] // 2, int(sr / 60.0))
            if q_hi > q_lo + 4:
                c_slice = ceps[q_lo:q_hi, :]
                peaks = np.max(c_slice, axis=0)
                meds = np.median(c_slice, axis=0)
                feats["pvq_cpp_db"] = safe_float(20.0 * np.mean(peaks - meds))
        except Exception:
            pass

    groups = {
        "f0_pitch_statistics": [
            "pvq_f0_mean", "pvq_f0_median", "pvq_f0_min", "pvq_f0_max",
            "pvq_f0_std", "pvq_f0_range", "pvq_f0_iqr", "pvq_f0_cv",
        ],
        "intensity_statistics": ["pvq_intensity_mean_db", "pvq_intensity_std_db"],
        "jitter_features": ["pvq_jitter_local", "pvq_jitter_rap", "pvq_jitter_ppq5"],
        "shimmer_features": ["pvq_shimmer_local", "pvq_shimmer_apq3", "pvq_shimmer_apq5"],
        "hnr_nhr_features": ["pvq_hnr_db", "pvq_nhr"],
        "cepstral_peak_prominence": ["pvq_cpp_db"],
        "formants_f1_to_f4": ["pvq_f1_mean", "pvq_f2_mean", "pvq_f3_mean", "pvq_f4_mean"],
        "formant_bandwidths": ["pvq_b1_mean", "pvq_b2_mean", "pvq_b3_mean", "pvq_b4_mean"],
        "spectral_tilt": ["pvq_spectral_tilt"],
        "voiced_unvoiced_characteristics": ["pvq_voiced_fraction", "pvq_unvoiced_fraction"],
    }
    return feats, groups


def _register_exp1_dictionary(dict_reg: FeatureDictionaryRegistry) -> None:
    sr = CONFIG["acoustic_sr"]
    fs = f"{CONFIG['frame_length_ms']}ms"
    hs = f"{CONFIG['hop_length_ms']}ms"
    specs = [
        ("time_domain", "td_*", "Time-domain waveform amplitude, energy, ZCR, autocorrelation, silence & envelope stats", "Direct waveform & Hilbert envelope moments", "Framed RMS/ZCR/STE + Hilbert transform", "numpy/scipy", sr, fs, hs, "mean/std/global/quartiles"),
        ("frequency_domain", "fd_*", "Welch PSD & STFT spectral shape, harmonic/noise energy & justified speech-science band energies", "Welch PSD & STFT magnitude statistics", "Welch FFT + HPSS + band integration", "scipy/librosa", sr, "1024 samples", hs, "global PSD & frame mean/std"),
        ("time_frequency_domain", "tf_*", "Time-varying STFT, Mel, Log-Mel, CQT & sub-band energy trajectories (+ HDF5 matrices)", "STFT, Mel-filterbank, Constant-Q Transform", "librosa/scipy STFT + HDF5 storage", "librosa/scipy/h5py", sr, "1024 samples", hs, "frame-wise summary stats + HDF5"),
        ("cepstral_domain", "cep_*", "MFCC, Delta, Delta-Delta, LFCC, GFCC, PLP, RASTA-PLP, LPCC & CQCC coefficients", "Filterbank log/cube-root power + DCT-II / LPC recursion", "Multi-filterbank cepstral analysis", "librosa/scipy", sr, "1024 samples", hs, "per-coefficient mean & std"),
        ("wavelet_domain", "wav_*", "DWT (db4, sym5, coif3), WPT (level 3) & CWT (Morlet) energies, entropy & ratios", "Multi-resolution orthogonal & continuous wavelet transforms", "PyWavelets wavedec/WaveletPacket/cwt", "PyWavelets", sr, "multi-scale", "dyadic", "per-level energy/var/entropy"),
        ("modulation_domain", "mod_*", "Amplitude-envelope modulation spectrum (0.5-32 Hz) & prosodic/syllabic/phonemic/roughness bands", "Hilbert envelope Welch PSD", "Envelope demodulation + band integration", "scipy", 100, "4s Welch", "2s", "global modulation PSD"),
        ("nonlinear_domain", "nl_*", "ApEn, SampEn, PermEn, Higuchi FD, Katz FD, Hurst exponent, LZC & RQA", "Phase-space embedding, fractal scaling & symbolic complexity", "antropy/nolds + phase-space RQA", "antropy/nolds/numpy", 2000, "active 1s window", "N/A", "window scalar"),
        ("prosodic_voice_quality", "pvq_*", "Core F0, Intensity, Jitter, Shimmer, HNR, NHR, CPP, Formants F1-F4, Bandwidths, Spectral Tilt, Voiced/Unvoiced", "Autocorrelation pitch, Burg LPC formants, cepstral peak prominence", "Praat-Parselmouth (primary) / librosa fallback", "praat-parselmouth/librosa", sr, "10-25ms", "10ms", "recording median/mean/std/IQR"),
    ]
    for dom, fname, defn, mth, alg, lib, s_r, f_s, h_s, agg in specs:
        dict_reg.register(fname, "Experiment_01_Acoustic", dom, defn, mth, alg, lib, s_r, f_s, h_s, agg)


def run_experiment_01_acoustic(
    manifest_df: "pd.DataFrame",
    recording_path_map: Dict[str, Path],
    output_root: Path,
    cache_mgr: PersistentCacheManager,
    logger: ExtractionLogger,
    dict_reg: FeatureDictionaryRegistry,
    env_info: Dict[str, Any],
) -> "pd.DataFrame":
    import pandas as pd

    print("\n" + "=" * 80)
    print("EXPERIMENT 1: ACOUSTIC FEATURE EXTRACTION (8 DOMAINS)")
    print("=" * 80)
    t_exp = time.time()
    exp_dir = output_root / "03_Experiment_01_Acoustic"
    frame_dir = exp_dir / "frame_level"
    rec_out = exp_dir / "recording_level" / "experiment_01_acoustic_recording_level.parquet"

    _register_exp1_dictionary(dict_reg)

    valid_rows = manifest_df[manifest_df["is_valid_audio"]].reset_index(drop=True)
    rec_ids = valid_rows["recording_id"].astype(str).tolist()
    audio_hashes = dict(zip(valid_rows["recording_id"].astype(str), valid_rows["audio_sha256"].astype(str)))

    exp1_sig = stable_dict_hash({
        "exp": 1,
        "acoustic_sr": CONFIG["acoustic_sr"],
        "frame_ms": CONFIG["frame_length_ms"],
        "hop_ms": CONFIG["hop_length_ms"],
        "freq_bands": CONFIG["frequency_bands_hz"],
        "mod_bands": CONFIG["modulation_bands_hz"],
        "libs": {k: env_info["installed_packages"].get(k) for k in ("librosa", "pywt", "parselmouth", "antropy", "nolds")},
    })

    if cache_mgr.is_valid_parquet_cache("exp01_acoustic", rec_out, rec_ids, audio_hashes, exp1_sig):
        print("[CACHE HIT] Reusing validated Experiment 1 Acoustic features from Google Drive.")
        logger.log("experiment_01_acoustic", "reused")
        return pd.read_parquet(rec_out, engine="pyarrow")

    # Resume from partial checkpoint if available
    ckpt_path = exp_dir / "recording_level" / "_checkpoint_exp01.parquet"
    completed_map: Dict[str, Dict[str, Any]] = {}
    if ckpt_path.exists() and not CONFIG["force_recompute"]:
        try:
            prev_df = pd.read_parquet(ckpt_path, engine="pyarrow")
            for r in prev_df.to_dict(orient="records"):
                if r.get("_audio_sha256") == audio_hashes.get(str(r.get("recording_id"))):
                    completed_map[str(r["recording_id"])] = r
            print(f"[RESUME] Loaded {len(completed_map)} cached recordings from Experiment 1 checkpoint.")
        except Exception:
            completed_map = {}

    domain_feature_map: Dict[str, Dict[str, List[str]]] = defaultdict(dict)
    records: List[Dict[str, Any]] = []
    n_total = len(valid_rows)

    for idx, row in valid_rows.iterrows():
        rec_id = str(row["recording_id"])
        part_id = str(row["participant_id"])
        audio_sha = str(row["audio_sha256"])

        if rec_id in completed_map:
            rec_dict = dict(completed_map[rec_id])
            rec_dict.pop("_audio_sha256", None)
            records.append(rec_dict)
            continue

        print(f"  Acoustic extraction: recording {idx + 1} of {n_total} ({rec_id})")
        t0 = time.time()
        rec_dict = {
            "participant_id": part_id,
            "recording_id": rec_id,
            "extraction_status": "completed",
        }
        try:
            y, sr = load_standardized_audio(recording_path_map[rec_id], CONFIG["acoustic_sr"])
            td_f, td_g = _extract_time_domain(y, sr)
            fd_f, fd_g, tf_f, tf_g = _extract_frequency_and_tf_domain(y, sr, rec_id, frame_dir)
            cep_f, cep_g = _extract_cepstral_domain(y, sr)
            wav_f, wav_g = _extract_wavelet_domain(y, sr)
            mod_f, mod_g = _extract_modulation_domain(y, sr)
            nl_f, nl_g = _extract_nonlinear_domain(y, sr)
            pvq_f, pvq_g = _extract_prosodic_voice_quality(y, sr)

            for d in (td_f, fd_f, tf_f, cep_f, wav_f, mod_f, nl_f, pvq_f):
                rec_dict.update(d)

            domain_feature_map["time_domain"].update(td_g)
            domain_feature_map["frequency_domain"].update(fd_g)
            domain_feature_map["time_frequency_domain"].update(tf_g)
            domain_feature_map["cepstral_domain"].update(cep_g)
            domain_feature_map["wavelet_domain"].update(wav_g)
            domain_feature_map["modulation_domain"].update(mod_g)
            domain_feature_map["nonlinear_domain"].update(nl_g)
            domain_feature_map["prosodic_voice_quality"].update(pvq_g)

            logger.log("experiment_01_acoustic", "extracted", rec_id, duration_sec=time.time() - t0)
        except Exception as exc:
            rec_dict["extraction_status"] = f"failed: {exc}"
            logger.log("experiment_01_acoustic", "failed", rec_id, detail=str(exc), duration_sec=time.time() - t0)

        records.append(rec_dict)
        if (idx + 1) % CONFIG["checkpoint_every_n"] == 0:
            ck_rows = [{**r, "_audio_sha256": audio_hashes.get(str(r["recording_id"]))} for r in records]
            atomic_write_parquet(ckpt_path, pd.DataFrame(ck_rows))
            gc.collect()

    # If all records came from checkpoint, rebuild domain_feature_map from column prefixes
    if not domain_feature_map and records:
        all_cols = [c for c in records[0].keys() if c not in ("participant_id", "recording_id", "extraction_status")]
        prefix_to_dom = [
            ("td_", "time_domain"), ("fd_", "frequency_domain"), ("tf_", "time_frequency_domain"),
            ("cep_", "cepstral_domain"), ("wav_", "wavelet_domain"), ("mod_", "modulation_domain"),
            ("nl_", "nonlinear_domain"), ("pvq_", "prosodic_voice_quality"),
        ]
        for col in all_cols:
            for pref, dom in prefix_to_dom:
                if col.startswith(pref):
                    domain_feature_map[dom].setdefault(dom + "_features", []).append(col)
                    break

    df_exp1 = save_experiment_feature_tables(exp_dir, "experiment_01_acoustic", records, dict(domain_feature_map))
    if ckpt_path.exists():
        try:
            ckpt_path.unlink()
        except Exception:
            pass

    cache_mgr.record_fingerprint(
        "exp01_acoustic", rec_out, exp1_sig, audio_hashes=audio_hashes,
        extra={"n_recordings": len(df_exp1), "n_columns": len(df_exp1.columns)}
    )
    cache_mgr.save_fingerprints()
    print(f"[EXPERIMENT 1 COMPLETE] Shape={df_exp1.shape} in {time.time() - t_exp:.1f}s")
    return df_exp1


# ==============================================================================
# SECTION 8: EXPERIMENT 2 — LINGUISTIC FEATURE EXTRACTION (FROM TRANSCRIPTS)
# ==============================================================================

_DISCOURSE_MARKERS = {
    "well", "so", "actually", "basically", "literally", "anyway", "anyhow",
    "like", "okay", "right", "now", "then", "also", "still", "however",
    "therefore", "moreover", "furthermore", "meanwhile", "besides", "otherwise",
}
_CONNECTIVES = {
    "additive": {"and", "also", "moreover", "furthermore", "besides", "plus"},
    "adversative": {"but", "however", "yet", "although", "though", "whereas", "nevertheless"},
    "causal": {"because", "since", "so", "therefore", "thus", "consequently"},
    "temporal": {"when", "while", "before", "after", "then", "until", "meanwhile"},
}
_PRONOUNS = {
    "i", "me", "my", "mine", "myself", "you", "your", "yours", "yourself",
    "he", "him", "his", "himself", "she", "her", "hers", "herself",
    "it", "its", "itself", "we", "us", "our", "ours", "ourselves",
    "they", "them", "their", "theirs", "themselves", "this", "that", "these", "those",
}
_FUNCTION_WORDS = _PRONOUNS | {
    "the", "a", "an", "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "about", "as", "into", "through", "during", "before", "after", "above", "below",
    "is", "am", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "shall", "should", "can", "could", "may", "might", "must",
    "and", "or", "but", "if", "because", "while", "not", "no", "very", "just",
}


def _count_syllables_en(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    vowels = re.findall(r"[aeiouy]{1,2}", w)
    return max(1, len(vowels))


def _compute_mattr(tokens: List[str], window: int = 50) -> float:
    n = len(tokens)
    if n == 0:
        return float("nan")
    if n <= window:
        return len(set(tokens)) / float(n)
    ttrs = [len(set(tokens[i: i + window])) / float(window) for i in range(0, n - window + 1)]
    return float(sum(ttrs) / len(ttrs))


def _extract_linguistic_for_text(
    text: str,
    lang: Optional[str],
    nlp: Any,
) -> Tuple[Dict[str, float], Dict[str, List[str]]]:
    import numpy as np

    feats: Dict[str, float] = {}
    words_raw = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ']+", text)
    words = [w.lower().strip("'") for w in words_raw if w.strip("'")]
    n_words = len(words)

    if n_words == 0:
        empty_keys = [
            "lex_total_word_count", "lex_unique_word_count", "lex_ttr", "lex_mattr_50",
            "lex_rttr", "lex_honore_r", "lex_brunet_w", "lex_yule_k",
            "lex_word_zipf_mean", "lex_word_zipf_std", "lex_avg_word_length",
            "lex_pronoun_freq", "lex_function_word_freq", "lex_repetition_freq",
            "lex_content_word_ratio", "lex_lexical_density",
            "morph_avg_syllables_per_word", "morph_polysyllabic_ratio",
            "morph_surface_to_lemma_ratio", "morph_inflection_ratio",
            "morph_suffix_diversity", "morph_morphological_complexity",
            "syn_avg_sentence_length", "syn_avg_clause_length",
            "syn_mean_dep_depth", "syn_max_dep_depth", "syn_mean_dep_distance",
            "syn_noun_ratio", "syn_verb_ratio", "syn_adj_ratio", "syn_adv_ratio",
            "syn_subordinate_clause_freq", "syn_grammatical_complexity_fk",
            "syn_pos_trigram_entropy",
            "disc_marker_freq", "disc_connective_total_freq",
            "disc_connective_additive", "disc_connective_adversative",
            "disc_connective_causal", "disc_connective_temporal",
            "disc_referential_expr_freq", "disc_pronoun_to_noun_ratio",
            "disc_adjacent_sent_overlap", "disc_bigram_repetition_rate",
            "disc_linguistic_cohesion",
        ]
        for k in empty_keys:
            feats[k] = float("nan")
        groups = {
            "lexical": [k for k in empty_keys if k.startswith("lex_")],
            "morphological": [k for k in empty_keys if k.startswith("morph_")],
            "syntactic": [k for k in empty_keys if k.startswith("syn_")],
            "discourse": [k for k in empty_keys if k.startswith("disc_")],
        }
        return feats, {dom: {f"{dom}_features": cols} for dom, cols in groups.items()}

    # --- A. Lexical ---
    counts = Counter(words)
    n_unique = len(counts)
    ttr = n_unique / float(n_words)
    mattr = _compute_mattr(words, window=50)
    rttr = n_unique / math.sqrt(n_words)
    v1 = sum(1 for c in counts.values() if c == 1)  # hapax legomena
    honore_r = 100.0 * math.log(max(n_words, 2)) / max(1.0 - (v1 / max(n_unique, 1)), 0.01)
    brunet_w = n_words ** (n_unique ** (-0.172)) if n_unique > 0 else float("nan")
    m2 = sum((freq ** 2) * num_words for freq, num_words in Counter(counts.values()).items())
    yule_k = 1e4 * (m2 - n_words) / float(n_words ** 2) if n_words > 1 else 0.0

    # Word frequency distribution (wordfreq if available)
    zipf_vals = []
    try:
        from wordfreq import zipf_frequency  # type: ignore
        wf_lang = (lang or "en")[:2].lower()
        for w in words:
            zf = zipf_frequency(w, wf_lang)
            if zf > 0:
                zipf_vals.append(zf)
    except Exception:
        pass
    zipf_mean = safe_float(np.mean(zipf_vals)) if zipf_vals else float("nan")
    zipf_std = safe_float(np.std(zipf_vals)) if zipf_vals else float("nan")

    avg_word_len = float(sum(len(w) for w in words) / n_words)
    pron_freq = sum(1 for w in words if w in _PRONOUNS) / float(n_words)
    func_freq = sum(1 for w in words if w in _FUNCTION_WORDS) / float(n_words)
    content_ratio = 1.0 - func_freq
    imm_rep = sum(1 for i in range(1, n_words) if words[i] == words[i - 1]) / float(max(1, n_words - 1))

    # --- B, C, D via spaCy if available, else clean regex/statistical fallback ---
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    if not sentences:
        sentences = [text]

    syl_counts = [_count_syllables_en(w) for w in words]
    avg_syl = float(np.mean(syl_counts))
    poly_ratio = float(sum(1 for s in syl_counts if s >= 3) / n_words)

    surface_to_lemma = float("nan")
    inflection_ratio = float("nan")
    suffix_div = len({w[-3:] for w in words if len(w) >= 5}) / float(max(1, n_unique))
    mean_dep_depth = max_dep_depth = mean_dep_dist = float("nan")
    noun_r = verb_r = adj_r = adv_r = subord_freq = pos_tri_ent = float("nan")
    avg_clause_len = float("nan")
    fk_grade = float("nan")
    sent_word_sets: List[set] = []

    if nlp is not None:
        try:
            doc = nlp(text[:100000])
            toks = [t for t in doc if t.is_alpha]
            n_t = max(1, len(toks))
            lemmas = {t.lemma_.lower() for t in toks}
            surfaces = {t.text.lower() for t in toks}
            surface_to_lemma = len(surfaces) / float(max(1, len(lemmas)))
            inflected = sum(1 for t in toks if t.text.lower() != t.lemma_.lower())
            inflection_ratio = inflected / float(n_t)

            pos_counts = Counter(t.pos_ for t in toks)
            noun_r = (pos_counts["NOUN"] + pos_counts["PROPN"]) / float(n_t)
            verb_r = (pos_counts["VERB"] + pos_counts["AUX"]) / float(n_t)
            adj_r = pos_counts["ADJ"] / float(n_t)
            adv_r = pos_counts["ADV"] / float(n_t)
            content_pos = pos_counts["NOUN"] + pos_counts["PROPN"] + pos_counts["VERB"] + pos_counts["ADJ"] + pos_counts["ADV"]
            content_ratio = content_pos / float(n_t)

            # Dependency tree depths, distances, clauses
            depths, dists = [], []
            n_clauses = 0
            n_subord = 0
            for sent in doc.sents:
                s_toks = [t for t in sent if t.is_alpha]
                if not s_toks:
                    continue
                sent_word_sets.append({t.lemma_.lower() for t in s_toks if t.pos_ in ("NOUN", "PROPN", "VERB", "ADJ", "ADV")})
                for t in s_toks:
                    d = 0
                    cur = t
                    while cur.head != cur and d < 50:
                        d += 1
                        cur = cur.head
                    depths.append(d)
                    dists.append(abs(t.i - t.head.i))
                    if t.dep_ in ("ROOT", "advcl", "relcl", "ccomp", "xcomp", "acl", "conj"):
                        n_clauses += 1
                    if t.dep_ in ("advcl", "relcl", "ccomp", "mark"):
                        n_subord += 1
            if depths:
                mean_dep_depth = float(np.mean(depths))
                max_dep_depth = float(np.max(depths))
                mean_dep_dist = float(np.mean(dists))
            n_sents_spacy = max(1, len(list(doc.sents)))
            avg_clause_len = n_t / float(max(1, n_clauses))
            subord_freq = n_subord / float(n_sents_spacy)

            # POS trigram entropy
            pos_seq = [t.pos_ for t in toks]
            if len(pos_seq) >= 3:
                tris = Counter(tuple(pos_seq[i: i + 3]) for i in range(len(pos_seq) - 2))
                tot_tri = sum(tris.values())
                pos_tri_ent = float(-sum((c / tot_tri) * math.log2(c / tot_tri) for c in tris.values()))
        except Exception:
            pass

    if not sent_word_sets:
        for s in sentences:
            sw = {w.lower() for w in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]+", s) if w.lower() not in _FUNCTION_WORDS}
            sent_word_sets.append(sw)

    avg_sent_len = n_words / float(max(1, len(sentences)))
    try:
        import textstat  # type: ignore
        fk_grade = safe_float(textstat.flesch_kincaid_grade(text))
    except Exception:
        fk_grade = safe_float(0.39 * avg_sent_len + 11.8 * avg_syl - 15.59)

    morph_complexity = safe_float(
        np.nanmean([avg_syl, poly_ratio * 10.0, suffix_div * 5.0])
    )

    # --- D. Discourse ---
    disc_marker_freq = sum(1 for w in words if w in _DISCOURSE_MARKERS) / float(n_words)
    conn_rates = {
        cname: sum(1 for w in words if w in cset) / float(n_words)
        for cname, cset in _CONNECTIVES.items()
    }
    conn_total = sum(conn_rates.values())
    ref_words = {"this", "that", "these", "those", "here", "there", "he", "she", "they", "it"}
    ref_freq = sum(1 for w in words if w in ref_words) / float(n_words)
    pron_to_noun = safe_float(pron_freq / max(noun_r, 1e-4)) if math.isfinite(noun_r) else float("nan")

    overlaps = []
    for i in range(len(sent_word_sets) - 1):
        s1, s2 = sent_word_sets[i], sent_word_sets[i + 1]
        union = s1 | s2
        if union:
            overlaps.append(len(s1 & s2) / float(len(union)))
    adj_overlap = float(np.mean(overlaps)) if overlaps else float("nan")

    bigrams = [(words[i], words[i + 1]) for i in range(n_words - 1)]
    if bigrams:
        bg_counts = Counter(bigrams)
        bg_rep = sum(c - 1 for c in bg_counts.values() if c > 1) / float(len(bigrams))
    else:
        bg_rep = 0.0

    feats = {
        # Lexical
        "lex_total_word_count": float(n_words),
        "lex_unique_word_count": float(n_unique),
        "lex_ttr": safe_float(ttr),
        "lex_mattr_50": safe_float(mattr),
        "lex_rttr": safe_float(rttr),
        "lex_honore_r": safe_float(honore_r),
        "lex_brunet_w": safe_float(brunet_w),
        "lex_yule_k": safe_float(yule_k),
        "lex_word_zipf_mean": zipf_mean,
        "lex_word_zipf_std": zipf_std,
        "lex_avg_word_length": safe_float(avg_word_len),
        "lex_pronoun_freq": safe_float(pron_freq),
        "lex_function_word_freq": safe_float(func_freq),
        "lex_repetition_freq": safe_float(imm_rep),
        "lex_content_word_ratio": safe_float(content_ratio),
        "lex_lexical_density": safe_float(content_ratio),
        # Morphological
        "morph_avg_syllables_per_word": safe_float(avg_syl),
        "morph_polysyllabic_ratio": safe_float(poly_ratio),
        "morph_surface_to_lemma_ratio": safe_float(surface_to_lemma),
        "morph_inflection_ratio": safe_float(inflection_ratio),
        "morph_suffix_diversity": safe_float(suffix_div),
        "morph_morphological_complexity": morph_complexity,
        # Syntactic
        "syn_avg_sentence_length": safe_float(avg_sent_len),
        "syn_avg_clause_length": safe_float(avg_clause_len),
        "syn_mean_dep_depth": safe_float(mean_dep_depth),
        "syn_max_dep_depth": safe_float(max_dep_depth),
        "syn_mean_dep_distance": safe_float(mean_dep_dist),
        "syn_noun_ratio": safe_float(noun_r),
        "syn_verb_ratio": safe_float(verb_r),
        "syn_adj_ratio": safe_float(adj_r),
        "syn_adv_ratio": safe_float(adv_r),
        "syn_subordinate_clause_freq": safe_float(subord_freq),
        "syn_grammatical_complexity_fk": fk_grade,
        "syn_pos_trigram_entropy": safe_float(pos_tri_ent),
        # Discourse
        "disc_marker_freq": safe_float(disc_marker_freq),
        "disc_connective_total_freq": safe_float(conn_total),
        "disc_connective_additive": safe_float(conn_rates["additive"]),
        "disc_connective_adversative": safe_float(conn_rates["adversative"]),
        "disc_connective_causal": safe_float(conn_rates["causal"]),
        "disc_connective_temporal": safe_float(conn_rates["temporal"]),
        "disc_referential_expr_freq": safe_float(ref_freq),
        "disc_pronoun_to_noun_ratio": pron_to_noun,
        "disc_adjacent_sent_overlap": safe_float(adj_overlap),
        "disc_bigram_repetition_rate": safe_float(bg_rep),
        "disc_linguistic_cohesion": safe_float(adj_overlap),
    }

    domain_groups = {
        "lexical": {
            "word_counts": ["lex_total_word_count", "lex_unique_word_count"],
            "type_token_ratio": ["lex_ttr", "lex_mattr_50"],
            "lexical_diversity_richness": ["lex_rttr", "lex_honore_r", "lex_brunet_w", "lex_yule_k"],
            "word_frequency_distribution": ["lex_word_zipf_mean", "lex_word_zipf_std"],
            "word_length_and_classes": ["lex_avg_word_length", "lex_pronoun_freq", "lex_function_word_freq", "lex_repetition_freq", "lex_content_word_ratio", "lex_lexical_density"],
        },
        "morphological": {
            "morphological_complexity": ["morph_avg_syllables_per_word", "morph_polysyllabic_ratio", "morph_morphological_complexity"],
            "inflection_and_word_form_diversity": ["morph_surface_to_lemma_ratio", "morph_inflection_ratio", "morph_suffix_diversity"],
        },
        "syntactic": {
            "sentence_and_clause_length": ["syn_avg_sentence_length", "syn_avg_clause_length"],
            "dependency_complexity": ["syn_mean_dep_depth", "syn_max_dep_depth", "syn_mean_dep_distance", "syn_subordinate_clause_freq"],
            "pos_distributions": ["syn_noun_ratio", "syn_verb_ratio", "syn_adj_ratio", "syn_adv_ratio"],
            "grammatical_and_syntactic_diversity": ["syn_grammatical_complexity_fk", "syn_pos_trigram_entropy"],
        },
        "discourse": {
            "discourse_markers_and_connectives": ["disc_marker_freq", "disc_connective_total_freq", "disc_connective_additive", "disc_connective_adversative", "disc_connective_causal", "disc_connective_temporal"],
            "reference_and_pronoun_consistency": ["disc_referential_expr_freq", "disc_pronoun_to_noun_ratio"],
            "transitions_repetition_cohesion": ["disc_adjacent_sent_overlap", "disc_bigram_repetition_rate", "disc_linguistic_cohesion"],
        },
    }
    return feats, domain_groups


def run_experiment_02_linguistic(
    manifest_df: "pd.DataFrame",
    transcripts: Dict[str, Dict[str, Any]],
    output_root: Path,
    cache_mgr: PersistentCacheManager,
    logger: ExtractionLogger,
    dict_reg: FeatureDictionaryRegistry,
    env_info: Dict[str, Any],
) -> "pd.DataFrame":
    import pandas as pd

    print("\n" + "=" * 80)
    print("EXPERIMENT 2: LINGUISTIC FEATURE EXTRACTION (FROM SAVED TRANSCRIPTS)")
    print("=" * 80)
    t_exp = time.time()
    exp_dir = output_root / "04_Experiment_02_Linguistic"
    rec_out = exp_dir / "recording_level" / "experiment_02_linguistic_recording_level.parquet"

    for dom, pref, desc in [
        ("lexical", "lex_*", "Word counts, TTR, MATTR, Honore R, Brunet W, Yule K, Zipf frequency, word classes"),
        ("morphological", "morph_*", "Syllable complexity, surface-to-lemma ratio, inflection ratio, suffix diversity"),
        ("syntactic", "syn_*", "Sentence/clause length, dependency depth/distance, POS distributions, subordinate clauses, POS entropy"),
        ("discourse", "disc_*", "Discourse markers, connectives, referential expressions, pronoun-to-noun ratio, lexical cohesion"),
    ]:
        dict_reg.register(pref, "Experiment_02_Linguistic", dom, desc, "NLP tokenization, POS/dependency parsing & lexical statistics", "spaCy + wordfreq + textstat", "spacy/wordfreq/textstat", None, None, None, "recording-level transcript scalar")

    valid_rows = manifest_df[manifest_df["is_valid_audio"]].reset_index(drop=True)
    rec_ids = valid_rows["recording_id"].astype(str).tolist()
    audio_hashes = dict(zip(valid_rows["recording_id"].astype(str), valid_rows["audio_sha256"].astype(str)))

    exp2_sig = stable_dict_hash({
        "exp": 2,
        "spacy_ver": env_info["installed_packages"].get("spacy"),
        "wordfreq_ver": env_info["installed_packages"].get("wordfreq"),
        "whisper_size": CONFIG["whisper_model_size"],
    })
    if cache_mgr.is_valid_parquet_cache("exp02_linguistic", rec_out, rec_ids, audio_hashes, exp2_sig):
        print("[CACHE HIT] Reusing validated Experiment 2 Linguistic features from Google Drive.")
        logger.log("experiment_02_linguistic", "reused")
        return pd.read_parquet(rec_out, engine="pyarrow")

    nlp = None
    try:
        import spacy  # type: ignore
        nlp = spacy.load("en_core_web_sm")
    except Exception:
        print("[WARN] spaCy 'en_core_web_sm' unavailable; morphological/syntactic features will use regex fallback where possible and NaN for parser-only metrics.")

    records: List[Dict[str, Any]] = []
    domain_feature_map: Dict[str, Dict[str, List[str]]] = {}
    n_total = len(valid_rows)

    for idx, row in valid_rows.iterrows():
        rec_id = str(row["recording_id"])
        part_id = str(row["participant_id"])
        print(f"  Linguistic extraction: recording {idx + 1} of {n_total} ({rec_id})")
        tr = transcripts.get(rec_id, {})
        text = tr.get("raw_transcript", "") or ""
        lang = tr.get("detected_language")
        feats, dom_groups = _extract_linguistic_for_text(text, lang, nlp)
        if not domain_feature_map:
            domain_feature_map = dom_groups
        status = "completed" if text.strip() else "unavailable_empty_transcript"
        records.append({
            "participant_id": part_id,
            "recording_id": rec_id,
            "extraction_status": status,
            **feats,
        })

    df_exp2 = save_experiment_feature_tables(exp_dir, "experiment_02_linguistic", records, domain_feature_map)
    cache_mgr.record_fingerprint("exp02_linguistic", rec_out, exp2_sig, audio_hashes=audio_hashes, extra={"n_columns": len(df_exp2.columns)})
    cache_mgr.save_fingerprints()
    logger.log("experiment_02_linguistic", "completed", duration_sec=time.time() - t_exp)
    print(f"[EXPERIMENT 2 COMPLETE] Shape={df_exp2.shape} in {time.time() - t_exp:.1f}s")
    return df_exp2


# ==============================================================================
# SECTION 9: EXPERIMENT 3 — SEMANTIC FEATURE EXTRACTION (EMBEDDINGS & COHERENCE)
# ==============================================================================

def run_experiment_03_semantic(
    manifest_df: "pd.DataFrame",
    transcripts: Dict[str, Dict[str, Any]],
    output_root: Path,
    cache_mgr: PersistentCacheManager,
    logger: ExtractionLogger,
    dict_reg: FeatureDictionaryRegistry,
    env_info: Dict[str, Any],
) -> "pd.DataFrame":
    import numpy as np
    import pandas as pd

    print("\n" + "=" * 80)
    print("EXPERIMENT 3: SEMANTIC FEATURE EXTRACTION (SBERT + CONTEXTUAL BERT)")
    print("=" * 80)
    t_exp = time.time()
    exp_dir = output_root / "05_Experiment_03_Semantic"
    sent_emb_dir = exp_dir / "sentence_embeddings"
    ctx_emb_dir = exp_dir / "contextual_embeddings"
    rec_out = exp_dir / "recording_level" / "experiment_03_semantic_recording_level.parquet"

    for dom, pref, desc in [
        ("sentence_embeddings", "sbert_emb_384d (.npy/.npz)", "Sentence-BERT dense sentence & recording-level mean/std embeddings"),
        ("contextual_embeddings", "bert_ctx_768d (.npy/.npz)", "Frozen BERT/DistilBERT contextual token-level mean/std embeddings"),
        ("coherence", "sem_*", "Local/global semantic coherence, similarity distribution, repetition, diversity, idea density, conceptual completeness"),
        ("topic_features", "sem_topic_*", "Recording-internal semantic topic consistency, SVD effective rank & topic cluster entropy (zero cross-split leakage)"),
    ]:
        dict_reg.register(pref, "Experiment_03_Semantic", dom, desc, "Pretrained transformer embeddings + cosine geometry", "Sentence-BERT + DistilBERT", "sentence-transformers/transformers", None, None, None, "mean/std/percentiles/cosine")

    valid_rows = manifest_df[manifest_df["is_valid_audio"]].reset_index(drop=True)
    rec_ids = valid_rows["recording_id"].astype(str).tolist()
    audio_hashes = dict(zip(valid_rows["recording_id"].astype(str), valid_rows["audio_sha256"].astype(str)))

    # Choose English vs Multilingual model based on languages actually detected in dataset
    detected_langs = {
        (transcripts.get(rid, {}).get("detected_language") or "en").lower()
        for rid in rec_ids
        if transcripts.get(rid, {}).get("raw_transcript")
    }
    is_multilingual = any(lg not in ("en", "english", "") for lg in detected_langs)
    sbert_model_id = CONFIG["sbert_multilingual_model"] if is_multilingual else CONFIG["sbert_english_model"]
    bert_model_id = CONFIG["bert_multilingual_model"] if is_multilingual else CONFIG["bert_english_model"]
    print(f"[SEMANTIC] Detected languages={sorted(detected_langs) or ['unknown']} -> SBERT={sbert_model_id}, BERT={bert_model_id}")

    exp3_sig = stable_dict_hash({
        "exp": 3,
        "sbert_model_id": sbert_model_id,
        "bert_model_id": bert_model_id,
        "st_ver": env_info["installed_packages"].get("sentence_transformers"),
        "tr_ver": env_info["installed_packages"].get("transformers"),
    })
    if cache_mgr.is_valid_parquet_cache("exp03_semantic", rec_out, rec_ids, audio_hashes, exp3_sig):
        print("[CACHE HIT] Reusing validated Experiment 3 Semantic features from Google Drive.")
        logger.log("experiment_03_semantic", "reused")
        return pd.read_parquet(rec_out, engine="pyarrow")

    # Load SBERT on CPU
    sbert_model = None
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
        sbert_model = SentenceTransformer(sbert_model_id, device="cpu")
    except Exception as exc:
        print(f"[WARN] Sentence-BERT unavailable ({exc}); sentence embeddings & cosine coherence will be marked NaN.")

    # Load DistilBERT/BERT contextual encoder on CPU
    bert_tok = bert_model = None
    try:
        import torch  # type: ignore
        from transformers import AutoTokenizer, AutoModel  # type: ignore
        bert_tok = AutoTokenizer.from_pretrained(bert_model_id)
        bert_model = AutoModel.from_pretrained(bert_model_id)
        bert_model.eval()
    except Exception as exc:
        print(f"[WARN] Contextual BERT unavailable ({exc}); contextual word embeddings will be marked unavailable.")

    sbert_rec_embs: List[np.ndarray] = []
    bert_rec_embs: List[np.ndarray] = []
    emb_index_rows: List[Dict[str, Any]] = []
    records: List[Dict[str, Any]] = []
    n_total = len(valid_rows)

    for idx, row in valid_rows.iterrows():
        rec_id = str(row["recording_id"])
        part_id = str(row["participant_id"])
        print(f"  Semantic extraction: recording {idx + 1} of {n_total} ({rec_id})")
        tr = transcripts.get(rec_id, {})
        text = (tr.get("raw_transcript") or "").strip()

        # Split into sentences (prefer ASR segments if punctuation is sparse)
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip().split()) >= 2]
        if len(sents) < 2 and tr.get("segments"):
            sents = [seg["text"].strip() for seg in tr["segments"] if len((seg.get("text") or "").strip().split()) >= 2]
        if not sents and text:
            sents = [text]

        feats: Dict[str, float] = {
            "sem_coherence_local_mean": float("nan"),
            "sem_coherence_local_min": float("nan"),
            "sem_coherence_local_std": float("nan"),
            "sem_sim_lag2_mean": float("nan"),
            "sem_sim_pairwise_mean": float("nan"),
            "sem_sim_pairwise_std": float("nan"),
            "sem_sim_p25": float("nan"),
            "sem_sim_p50": float("nan"),
            "sem_sim_p75": float("nan"),
            "sem_topic_consistency": float("nan"),
            "sem_topic_effective_rank": float("nan"),
            "sem_topic_entropy": float("nan"),
            "sem_idea_density": float("nan"),
            "sem_conceptual_completeness": float("nan"),
            "sem_contextual_relevance_mean": float("nan"),
            "sem_repetition_rate": float("nan"),
            "sem_diversity": float("nan"),
            "sem_discourse_coherence_score": float("nan"),
            "sem_representation_variability": float("nan"),
        }

        # Idea density & conceptual completeness proxy from text structure
        words = [w.lower() for w in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]+", text)]
        if words:
            content_w = [w for w in words if w not in _FUNCTION_WORDS]
            feats["sem_idea_density"] = safe_float(len(content_w) / float(len(words)) * 10.0)
            # Conceptual completeness: fraction of sentences having >= 4 words (predicate-argument proxy)
            feats["sem_conceptual_completeness"] = safe_float(
                sum(1 for s in sents if len(s.split()) >= 4) / float(max(1, len(sents)))
            )

        # Sentence-BERT embeddings & semantic geometry
        sbert_dim = 384
        rec_sbert_vec = np.full((sbert_dim * 2,), np.nan, dtype=np.float32)
        if sbert_model is not None and sents:
            try:
                embs = sbert_model.encode(sents, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
                embs = np.asarray(embs, dtype=np.float32)
                sbert_dim = embs.shape[1]
                mean_e = np.mean(embs, axis=0)
                std_e = np.std(embs, axis=0)
                rec_sbert_vec = np.concatenate([mean_e, std_e]).astype(np.float32)
                atomic_write_npz(sent_emb_dir / f"{rec_id}_sentence_embeddings.npz", sentence_embeddings=embs, mean_embedding=mean_e, std_embedding=std_e)

                # Representation variability
                feats["sem_representation_variability"] = safe_float(np.linalg.norm(std_e))

                # Centroid & contextual relevance / topic consistency
                centroid = mean_e / (np.linalg.norm(mean_e) + 1e-12)
                cent_sims = embs @ centroid
                feats["sem_contextual_relevance_mean"] = safe_float(np.mean(cent_sims))
                feats["sem_topic_consistency"] = safe_float(np.mean(cent_sims) - np.std(cent_sims))

                if len(embs) >= 2:
                    # Consecutive sentence cosine similarities (local coherence)
                    sim_mat = embs @ embs.T
                    lag1 = np.diag(sim_mat, k=1)
                    feats["sem_coherence_local_mean"] = safe_float(np.mean(lag1))
                    feats["sem_coherence_local_min"] = safe_float(np.min(lag1))
                    feats["sem_coherence_local_std"] = safe_float(np.std(lag1))
                    if len(embs) >= 3:
                        lag2 = np.diag(sim_mat, k=2)
                        feats["sem_sim_lag2_mean"] = safe_float(np.mean(lag2))

                    # Upper-triangular pairwise similarities
                    iu = np.triu_indices(len(embs), k=1)
                    pw = sim_mat[iu]
                    feats["sem_sim_pairwise_mean"] = safe_float(np.mean(pw))
                    feats["sem_sim_pairwise_std"] = safe_float(np.std(pw))
                    feats["sem_sim_p25"] = safe_float(np.percentile(pw, 25))
                    feats["sem_sim_p50"] = safe_float(np.percentile(pw, 50))
                    feats["sem_sim_p75"] = safe_float(np.percentile(pw, 75))
                    feats["sem_diversity"] = safe_float(1.0 - np.mean(pw))
                    feats["sem_discourse_coherence_score"] = safe_float(0.5 * np.mean(lag1) + 0.5 * np.mean(cent_sims))

                    # Non-adjacent semantic repetition (sim > 0.80 with |i-j| >= 2)
                    non_adj = [sim_mat[i, j] for i in range(len(embs)) for j in range(i + 2, len(embs))]
                    if non_adj:
                        feats["sem_repetition_rate"] = safe_float(np.mean(np.array(non_adj) > 0.80))

                    # Recording-internal topic entropy & effective rank via SVD (zero cross-recording leakage)
                    _, svals, _ = np.linalg.svd(embs - mean_e, full_matrices=False)
                    sv2 = (svals ** 2)
                    if np.sum(sv2) > 1e-12:
                        p_sv = sv2 / np.sum(sv2)
                        t_ent = float(-np.sum(p_sv * np.log2(p_sv + 1e-12)))
                        feats["sem_topic_entropy"] = safe_float(t_ent)
                        feats["sem_topic_effective_rank"] = safe_float(2.0 ** t_ent)
            except Exception as exc:
                logger.log("experiment_03_semantic", "sbert_error", rec_id, detail=str(exc))

        # Contextual word embeddings (DistilBERT/BERT frozen on CPU)
        bert_dim = 768
        rec_bert_vec = np.full((bert_dim * 2,), np.nan, dtype=np.float32)
        if bert_model is not None and bert_tok is not None and text:
            try:
                import torch  # type: ignore
                # Chunk long transcripts into <= 450-token windows
                tok_ids = bert_tok.encode(text, add_special_tokens=False)
                chunk_vecs = []
                for start_i in range(0, max(1, len(tok_ids)), 450):
                    sub_ids = tok_ids[start_i: start_i + 450]
                    inp_ids = torch.tensor([[bert_tok.cls_token_id] + sub_ids + [bert_tok.sep_token_id]], dtype=torch.long)
                    with torch.no_grad():
                        out = bert_model(input_ids=inp_ids)
                        h = out.last_hidden_state[0, 1:-1, :].cpu().numpy()
                        if h.size > 0:
                            chunk_vecs.append(h)
                if chunk_vecs:
                    all_h = np.vstack(chunk_vecs).astype(np.float32)
                    bert_dim = all_h.shape[1]
                    b_mean = np.mean(all_h, axis=0)
                    b_std = np.std(all_h, axis=0)
                    rec_bert_vec = np.concatenate([b_mean, b_std]).astype(np.float32)
                    atomic_write_npz(ctx_emb_dir / f"{rec_id}_contextual_embeddings.npz", mean_embedding=b_mean, std_embedding=b_std)
            except Exception as exc:
                logger.log("experiment_03_semantic", "bert_error", rec_id, detail=str(exc))

        sbert_rec_embs.append(rec_sbert_vec)
        bert_rec_embs.append(rec_bert_vec)
        emb_index_rows.append({"row_index": idx, "participant_id": part_id, "recording_id": rec_id})

        status = "completed" if text else "unavailable_empty_transcript"
        records.append({
            "participant_id": part_id,
            "recording_id": rec_id,
            "extraction_status": status,
            **feats,
        })

    # Save stacked dense embedding matrices + explicit recording_id mapping
    if sbert_rec_embs:
        atomic_write_npy(sent_emb_dir / "sbert_recording_mean_std_embeddings.npy", np.vstack(sbert_rec_embs))
        atomic_write_parquet(sent_emb_dir / "sbert_recording_index.parquet", pd.DataFrame(emb_index_rows))
    if bert_rec_embs:
        atomic_write_npy(ctx_emb_dir / "bert_recording_mean_std_embeddings.npy", np.vstack(bert_rec_embs))
        atomic_write_parquet(ctx_emb_dir / "bert_recording_index.parquet", pd.DataFrame(emb_index_rows))

    domain_groups = {
        "coherence": {
            "semantic_coherence": ["sem_coherence_local_mean", "sem_coherence_local_min", "sem_coherence_local_std", "sem_discourse_coherence_score"],
            "sentence_similarity_distribution": ["sem_sim_lag2_mean", "sem_sim_pairwise_mean", "sem_sim_pairwise_std", "sem_sim_p25", "sem_sim_p50", "sem_sim_p75"],
            "semantic_repetition_and_diversity": ["sem_repetition_rate", "sem_diversity", "sem_representation_variability"],
            "idea_density_and_completeness": ["sem_idea_density", "sem_conceptual_completeness", "sem_contextual_relevance_mean"],
        },
        "topic_features": {
            "topic_consistency_and_distribution": ["sem_topic_consistency", "sem_topic_effective_rank", "sem_topic_entropy"],
        },
    }
    df_exp3 = save_experiment_feature_tables(exp_dir, "experiment_03_semantic", records, domain_groups)

    if sbert_model is not None:
        del sbert_model
    if bert_model is not None:
        del bert_model, bert_tok
    gc.collect()

    cache_mgr.record_fingerprint("exp03_semantic", rec_out, exp3_sig, audio_hashes=audio_hashes, extra={"n_columns": len(df_exp3.columns)})
    cache_mgr.save_fingerprints()
    logger.log("experiment_03_semantic", "completed", duration_sec=time.time() - t_exp)
    print(f"[EXPERIMENT 3 COMPLETE] Shape={df_exp3.shape} in {time.time() - t_exp:.1f}s")
    return df_exp3


# ==============================================================================
# SECTION 10: EXPERIMENT 4 — PHONETIC FEATURE EXTRACTION
# ==============================================================================

def _detect_syllable_nuclei(y: "np.ndarray", sr: int) -> Tuple[List[float], List[float]]:
    """
    Acoustic syllable-nuclei detector (de Jong & Wempe 2009 intensity-peak principle).
    Returns (nucleus_times_sec, inter_nucleus_durations_sec).
    """
    import numpy as np
    from scipy.signal import find_peaks

    hop = max(64, int(0.010 * sr))
    win = max(128, int(0.025 * sr))
    n_f = max(1, 1 + max(0, len(y) - win) // hop)
    db = np.array([
        10.0 * math.log10(float(np.mean(y[i * hop: i * hop + win] ** 2)) + 1e-12)
        for i in range(n_f)
    ], dtype=np.float64)
    if db.size < 10:
        return [], []
    # Smooth intensity contour (~50 ms moving average)
    kernel = np.ones(5) / 5.0
    db_smooth = np.convolve(db, kernel, mode="same")
    # Threshold: 25 dB below 99th percentile, min distance 80 ms, prominence >= 2 dB
    thr = float(np.percentile(db_smooth, 99) - 25.0)
    peaks, _ = find_peaks(db_smooth, height=thr, distance=8, prominence=2.0)
    times = [float(p * hop / float(sr)) for p in peaks]
    durs = [times[i + 1] - times[i] for i in range(len(times) - 1) if 0.06 <= (times[i + 1] - times[i]) <= 1.2]
    return times, durs


def _try_torchaudio_ctc_alignment(
    y16: "np.ndarray",
    text: str,
    align_bundle_cache: Dict[str, Any],
) -> Tuple[Optional[List[Dict[str, Any]]], str]:
    """
    Attempt real CTC forced alignment (torchaudio wav2vec2) on English speech.
    NEVER invents timestamps if alignment fails or dependencies are unavailable.
    """
    import numpy as np
    if not CONFIG["enable_forced_alignment"]:
        return None, "disabled_by_config"
    if not text or len(text.split()) < 2:
        return None, "unavailable_insufficient_transcript"

    try:
        import torch  # type: ignore
        import torchaudio  # type: ignore
        if "model" not in align_bundle_cache:
            bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
            model = bundle.get_model().to("cpu")
            model.eval()
            align_bundle_cache["model"] = model
            align_bundle_cache["labels"] = bundle.get_labels()
            align_bundle_cache["dict"] = {c: i for i, c in enumerate(bundle.get_labels())}

        model = align_bundle_cache["model"]
        labels = align_bundle_cache["labels"]
        dictionary = align_bundle_cache["dict"]

        # Clean uppercase characters matching wav2vec2 dictionary
        clean = re.sub(r"[^A-Z' ]+", "", text.upper())
        clean = re.sub(r"\s+", "|", clean.strip())
        tokens = [dictionary[c] for c in clean if c in dictionary]
        if len(tokens) < 3:
            return None, "unavailable_no_alignable_tokens"

        # Cap to first 45s on CPU to avoid memory spikes
        max_len = 16000 * 45
        wav_t = torch.from_numpy(y16[:max_len]).unsqueeze(0).float()
        with torch.no_grad():
            emissions, _ = model(wav_t)
            emissions = torch.log_softmax(emissions, dim=-1)[0].cpu().numpy()

        # Simple greedy CTC frame-to-character path for real non-blank acoustic unit durations
        pred_ids = np.argmax(emissions, axis=-1)
        frame_dur = (len(y16[:max_len]) / 16000.0) / float(len(pred_ids))
        units: List[Dict[str, Any]] = []
        prev_id = -1
        start_f = 0
        for fi, pid in enumerate(pred_ids):
            if pid != prev_id:
                if prev_id > 0 and labels[prev_id] not in ("|", "-"):
                    units.append({
                        "unit": labels[prev_id],
                        "start": start_f * frame_dur,
                        "end": fi * frame_dur,
                        "duration": (fi - start_f) * frame_dur,
                    })
                prev_id = int(pid)
                start_f = fi
        if not units:
            return None, "unavailable_alignment_empty"
        return units, "aligned_wav2vec2_ctc"
    except Exception as exc:
        return None, f"unavailable_alignment_failed: {type(exc).__name__}"


def run_experiment_04_phonetic(
    manifest_df: "pd.DataFrame",
    recording_path_map: Dict[str, Path],
    transcripts: Dict[str, Dict[str, Any]],
    exp1_df: Optional["pd.DataFrame"],
    output_root: Path,
    cache_mgr: PersistentCacheManager,
    logger: ExtractionLogger,
    dict_reg: FeatureDictionaryRegistry,
    env_info: Dict[str, Any],
) -> "pd.DataFrame":
    import numpy as np
    import pandas as pd

    print("\n" + "=" * 80)
    print("EXPERIMENT 4: PHONETIC FEATURE EXTRACTION (ALIGNMENT, SYLLABLES & FORMANTS)")
    print("=" * 80)
    t_exp = time.time()
    exp_dir = output_root / "06_Experiment_04_Phonetic"
    rec_out = exp_dir / "recording_level" / "experiment_04_phonetic_recording_level.parquet"

    for dom, pref, desc, ref in [
        ("phoneme_level", "phon_unit_*", "Forced-aligned phonetic unit duration, variability, VOT proxy & phoneme spectral centroid (NaN when alignment fails)", "self"),
        ("syllable_level", "phon_syl_*", "Acoustic syllable nuclei count, syllable duration mean/std/CV & syllable rate", "self"),
        ("formant_transitions", "phon_fmt_*", "Formant transition velocities (|dF1/dt|, |dF2/dt|, |dF3/dt|), Vowel Space Area (VSA) & VAI", "Experiment_01_Acoustic::prosodic_voice_quality (base F1-F4)"),
        ("articulation", "phon_art_*", "Consonant-vowel transition flux, articulation rate & voiced/unvoiced phonetic ratio", "Experiment_01_Acoustic::prosodic_voice_quality (voiced_fraction)"),
    ]:
        dict_reg.register(pref, "Experiment_04_Phonetic", dom, desc, "Praat Burg formants, intensity-peak syllable nuclei, wav2vec2 CTC alignment", "Parselmouth + torchaudio CTC + scipy", "praat-parselmouth/torchaudio/scipy", CONFIG["speech_model_sr"], "25ms", "10ms", "recording mean/std/rate", source_feature_ref=ref)

    valid_rows = manifest_df[manifest_df["is_valid_audio"]].reset_index(drop=True)
    rec_ids = valid_rows["recording_id"].astype(str).tolist()
    audio_hashes = dict(zip(valid_rows["recording_id"].astype(str), valid_rows["audio_sha256"].astype(str)))

    exp4_sig = stable_dict_hash({
        "exp": 4,
        "enable_forced_alignment": CONFIG["enable_forced_alignment"],
        "parselmouth": env_info["installed_packages"].get("parselmouth"),
        "torchaudio": env_info["installed_packages"].get("torchaudio"),
    })
    if cache_mgr.is_valid_parquet_cache("exp04_phonetic", rec_out, rec_ids, audio_hashes, exp4_sig):
        print("[CACHE HIT] Reusing validated Experiment 4 Phonetic features from Google Drive.")
        logger.log("experiment_04_phonetic", "reused")
        return pd.read_parquet(rec_out, engine="pyarrow")

    # Map shared Exp1 voiced_fraction & speech duration without recomputing
    exp1_lookup: Dict[str, Dict[str, Any]] = {}
    if exp1_df is not None and not exp1_df.empty:
        exp1_lookup = exp1_df.set_index("recording_id").to_dict(orient="index")

    align_cache: Dict[str, Any] = {}
    records: List[Dict[str, Any]] = []
    n_total = len(valid_rows)

    for idx, row in valid_rows.iterrows():
        rec_id = str(row["recording_id"])
        part_id = str(row["participant_id"])
        print(f"  Phonetic extraction: recording {idx + 1} of {n_total} ({rec_id})")
        t0 = time.time()

        tr = transcripts.get(rec_id, {})
        text = (tr.get("raw_transcript") or "").strip()
        lang = (tr.get("detected_language") or "en").lower()
        e1 = exp1_lookup.get(rec_id, {})

        feats: Dict[str, Any] = {
            "phon_alignment_status": "unavailable",
            "phon_unit_count": float("nan"),
            "phon_unit_dur_mean_sec": float("nan"),
            "phon_unit_dur_std_sec": float("nan"),
            "phon_unit_dur_cv": float("nan"),
            "phon_vot_plosive_proxy_sec": float("nan"),
            "phon_unit_spectral_centroid_mean": float("nan"),
            "phon_syl_count": float("nan"),
            "phon_syl_dur_mean_sec": float("nan"),
            "phon_syl_dur_std_sec": float("nan"),
            "phon_syl_rate_per_sec": float("nan"),
            "phon_fmt_f1_slope_mean": float("nan"),
            "phon_fmt_f2_slope_mean": float("nan"),
            "phon_fmt_f3_slope_mean": float("nan"),
            "phon_fmt_vsa_hz2": float("nan"),
            "phon_fmt_vai": float("nan"),
            "phon_art_cv_transition_flux": float("nan"),
            "phon_art_rate_syl_per_speech_sec": float("nan"),
            "phon_art_voiced_to_unvoiced_ratio_ref_exp1": float("nan"),
        }

        try:
            y16, sr16 = load_standardized_audio(recording_path_map[rec_id], CONFIG["speech_model_sr"])
            dur_total = len(y16) / float(sr16)
            speech_dur = safe_float(e1.get("td_estimated_speech_duration_sec", dur_total))
            if not math.isfinite(speech_dur) or speech_dur <= 0.1:
                speech_dur = dur_total

            # Shared voiced/unvoiced ratio referenced from Exp 1
            vf = safe_float(e1.get("pvq_voiced_fraction"))
            uvf = safe_float(e1.get("pvq_unvoiced_fraction"))
            if math.isfinite(vf) and math.isfinite(uvf):
                feats["phon_art_voiced_to_unvoiced_ratio_ref_exp1"] = safe_float(vf / (uvf + 1e-6))

            # 1. Syllable nuclei & articulation rate
            nuc_times, syl_durs = _detect_syllable_nuclei(y16, sr16)
            feats["phon_syl_count"] = float(len(nuc_times))
            feats["phon_syl_rate_per_sec"] = safe_float(len(nuc_times) / max(dur_total, 0.1))
            feats["phon_art_rate_syl_per_speech_sec"] = safe_float(len(nuc_times) / max(speech_dur, 0.1))
            if syl_durs:
                feats["phon_syl_dur_mean_sec"] = safe_float(np.mean(syl_durs))
                feats["phon_syl_dur_std_sec"] = safe_float(np.std(syl_durs))

            # 2. Consonant-vowel transition spectral flux (high-slope spectral transitions)
            from scipy.signal import stft
            f_s, _, Z = stft(y16.astype(np.float64), fs=sr16, nperseg=512, noverlap=352)
            mag = np.abs(Z)
            mag_n = mag / (np.sum(mag, axis=0, keepdims=True) + 1e-12)
            flux = np.sqrt(np.sum(np.diff(mag_n, axis=1) ** 2, axis=0)) if mag.shape[1] > 1 else np.array([0.0])
            feats["phon_art_cv_transition_flux"] = safe_float(np.percentile(flux, 90))

            # 3. Formant transitions & Vowel Space Area (Praat-Parselmouth)
            try:
                import parselmouth  # type: ignore
                snd = parselmouth.Sound(y16.astype(np.float64), sampling_frequency=float(sr16))
                formant = snd.to_formant_burg(time_step=0.015, max_number_of_formants=5, maximum_formant=5500.0)
                ts = formant.ts()
                step_t = max(1, len(ts) // 400)
                f1_seq, f2_seq, f3_seq = [], [], []
                for tv in ts[::step_t]:
                    v1 = formant.get_value_at_time(1, tv)
                    v2 = formant.get_value_at_time(2, tv)
                    v3 = formant.get_value_at_time(3, tv)
                    if v1 and v2 and math.isfinite(v1) and math.isfinite(v2) and 150 < v1 < 1200 and 500 < v2 < 3200:
                        f1_seq.append(v1)
                        f2_seq.append(v2)
                        if v3 and math.isfinite(v3):
                            f3_seq.append(v3)
                dt = 0.015 * step_t
                if len(f1_seq) >= 5:
                    f1_a, f2_a = np.array(f1_seq), np.array(f2_seq)
                    feats["phon_fmt_f1_slope_mean"] = safe_float(np.mean(np.abs(np.diff(f1_a))) / dt)
                    feats["phon_fmt_f2_slope_mean"] = safe_float(np.mean(np.abs(np.diff(f2_a))) / dt)
                    if len(f3_seq) >= 5:
                        feats["phon_fmt_f3_slope_mean"] = safe_float(np.mean(np.abs(np.diff(np.array(f3_seq)))) / dt)
                    # Robust percentile triangular Vowel Space Area (VSA) & VAI proxy
                    f1_lo, f1_hi = np.percentile(f1_a, 10), np.percentile(f1_a, 90)
                    f2_lo, f2_hi = np.percentile(f2_a, 10), np.percentile(f2_a, 90)
                    feats["phon_fmt_vsa_hz2"] = safe_float(0.5 * abs((f1_hi - f1_lo) * (f2_hi - f2_lo)))
                    feats["phon_fmt_vai"] = safe_float((f2_hi + f1_hi) / max(f1_lo + f2_lo + f1_hi, 1.0))
            except Exception:
                pass

            # 4. Forced alignment (only for English transcripts; NEVER fabricate when unavailable)
            if lang.startswith("en") and text:
                units, a_status = _try_torchaudio_ctc_alignment(y16, text, align_cache)
                feats["phon_alignment_status"] = a_status
                if units:
                    u_durs = [u["duration"] for u in units if u["duration"] > 0]
                    feats["phon_unit_count"] = float(len(u_durs))
                    if u_durs:
                        feats["phon_unit_dur_mean_sec"] = safe_float(np.mean(u_durs))
                        feats["phon_unit_dur_std_sec"] = safe_float(np.std(u_durs))
                        feats["phon_unit_dur_cv"] = safe_float(np.std(u_durs) / (np.mean(u_durs) + 1e-12))
                    # Plosive unit duration proxy (P, T, K, B, D, G)
                    plos = [u["duration"] for u in units if u["unit"] in ("P", "T", "K", "B", "D", "G")]
                    if plos:
                        feats["phon_vot_plosive_proxy_sec"] = safe_float(np.mean(plos))
                    # Phoneme-level spectral centroid mean across aligned units
                    cents = []
                    for u in units[:80]:
                        s_i = max(0, int(u["start"] * sr16))
                        e_i = min(len(y16), int(u["end"] * sr16))
                        if e_i - s_i >= 64:
                            sp = np.abs(np.fft.rfft(y16[s_i:e_i]))
                            fr = np.fft.rfftfreq(e_i - s_i, 1.0 / sr16)
                            cents.append(float(np.sum(fr * sp) / (np.sum(sp) + 1e-12)))
                    if cents:
                        feats["phon_unit_spectral_centroid_mean"] = safe_float(np.mean(cents))
            else:
                feats["phon_alignment_status"] = "unavailable_non_english_or_empty_transcript"

            status = "completed"
        except Exception as exc:
            status = f"failed: {exc}"
            logger.log("experiment_04_phonetic", "failed", rec_id, detail=str(exc), duration_sec=time.time() - t0)

        records.append({
            "participant_id": part_id,
            "recording_id": rec_id,
            "extraction_status": status,
            **feats,
        })

    if "model" in align_cache:
        del align_cache["model"]
        gc.collect()

    domain_groups = {
        "phoneme_level": {
            "phoneme_duration_and_vot": ["phon_alignment_status", "phon_unit_count", "phon_unit_dur_mean_sec", "phon_unit_dur_std_sec", "phon_unit_dur_cv", "phon_vot_plosive_proxy_sec"],
            "phoneme_spectral_characteristics": ["phon_unit_spectral_centroid_mean"],
        },
        "syllable_level": {
            "syllable_duration_and_rate": ["phon_syl_count", "phon_syl_dur_mean_sec", "phon_syl_dur_std_sec", "phon_syl_rate_per_sec"],
        },
        "formant_transitions": {
            "formant_slopes_and_vsa": ["phon_fmt_f1_slope_mean", "phon_fmt_f2_slope_mean", "phon_fmt_f3_slope_mean", "phon_fmt_vsa_hz2", "phon_fmt_vai"],
        },
        "articulation": {
            "articulation_and_cv_transitions": ["phon_art_cv_transition_flux", "phon_art_rate_syl_per_speech_sec", "phon_art_voiced_to_unvoiced_ratio_ref_exp1"],
        },
    }
    df_exp4 = save_experiment_feature_tables(exp_dir, "experiment_04_phonetic", records, domain_groups)
    cache_mgr.record_fingerprint("exp04_phonetic", rec_out, exp4_sig, audio_hashes=audio_hashes, extra={"n_columns": len(df_exp4.columns)})
    cache_mgr.save_fingerprints()
    logger.log("experiment_04_phonetic", "completed", duration_sec=time.time() - t_exp)
    print(f"[EXPERIMENT 4 COMPLETE] Shape={df_exp4.shape} in {time.time() - t_exp:.1f}s")
    return df_exp4


# ==============================================================================
# SECTION 11: EXPERIMENT 5 — DISFLUENCY FEATURE EXTRACTION
# ==============================================================================

_FILLED_PAUSE_RE = re.compile(r"\b(um+|uh+|er+|ah+|hmm+|mm+|mhm+|eh+|uh-huh)\b", re.IGNORECASE)
_UM_UH_RE = re.compile(r"\b(um+|uh+)\b", re.IGNORECASE)
_SELF_CORRECTION_RE = re.compile(
    r"\b(i mean|no wait|sorry|rather|or rather|wait no|actually no|let me rephrase)\b", re.IGNORECASE
)
_FALSE_START_RE = re.compile(r"(\b\w+-\s|\.\.\.|—\s|\b(?:i|he|she|we|they|it)\s+(?:was|is|were|are)\s+\b(?:i|he|she|we|they|it)\b)", re.IGNORECASE)


def run_experiment_05_disfluency(
    manifest_df: "pd.DataFrame",
    recording_path_map: Dict[str, Path],
    transcripts: Dict[str, Dict[str, Any]],
    output_root: Path,
    cache_mgr: PersistentCacheManager,
    logger: ExtractionLogger,
    dict_reg: FeatureDictionaryRegistry,
) -> "pd.DataFrame":
    import numpy as np
    import pandas as pd

    print("\n" + "=" * 80)
    print("EXPERIMENT 5: DISFLUENCY FEATURE EXTRACTION (AUDIO PAUSES + TRANSCRIPT)")
    print("=" * 80)
    t_exp = time.time()
    exp_dir = output_root / "07_Experiment_05_Disfluency"
    rec_out = exp_dir / "recording_level" / "experiment_05_disfluency_recording_level.parquet"

    for dom, pref, desc in [
        ("audio_derived", "disf_aud_*", "Phonation time, speech interruptions, temporal hesitation patterns (internal pauses preserved)"),
        ("pause_statistics", "disf_pause_*", "Silent pause count, total/mean/median/max/min/std/CV duration, pause-to-speech ratio, long pause count"),
        ("transcript_derived", "disf_txt_*", "Filled pauses, um/uh frequency, word/phrase repetitions, false starts, self-corrections, incomplete phrases, disfluency rate"),
    ]:
        dict_reg.register(pref, "Experiment_05_Disfluency", dom, desc, "Adaptive RMS silence segmentation + lexical disfluency pattern matching", "numpy + regex on immutable transcripts", "numpy/re", CONFIG["speech_model_sr"], "25ms", "10ms", "recording counts, rates & pause moments")

    valid_rows = manifest_df[manifest_df["is_valid_audio"]].reset_index(drop=True)
    rec_ids = valid_rows["recording_id"].astype(str).tolist()
    audio_hashes = dict(zip(valid_rows["recording_id"].astype(str), valid_rows["audio_sha256"].astype(str)))

    exp5_sig = stable_dict_hash({
        "exp": 5,
        "min_pause_sec": CONFIG["min_pause_sec"],
        "long_pause_sec": CONFIG["long_pause_sec"],
        "whisper_size": CONFIG["whisper_model_size"],
    })
    if cache_mgr.is_valid_parquet_cache("exp05_disfluency", rec_out, rec_ids, audio_hashes, exp5_sig):
        print("[CACHE HIT] Reusing validated Experiment 5 Disfluency features from Google Drive.")
        logger.log("experiment_05_disfluency", "reused")
        return pd.read_parquet(rec_out, engine="pyarrow")

    records: List[Dict[str, Any]] = []
    n_total = len(valid_rows)

    for idx, row in valid_rows.iterrows():
        rec_id = str(row["recording_id"])
        part_id = str(row["participant_id"])
        print(f"  Disfluency extraction: recording {idx + 1} of {n_total} ({rec_id})")
        t0 = time.time()

        tr = transcripts.get(rec_id, {})
        text = (tr.get("raw_transcript") or "").strip()
        low_conf = bool(tr.get("low_confidence_flag", True))

        feats: Dict[str, Any] = {}
        try:
            y, sr = load_standardized_audio(recording_path_map[rec_id], CONFIG["speech_model_sr"])
            dur_total = len(y) / float(sr)
            hop = max(64, int(0.010 * sr))
            win = max(128, int(0.025 * sr))
            n_f = max(1, 1 + max(0, len(y) - win) // hop)
            rms = np.array([
                math.sqrt(float(np.mean(y[i * hop: i * hop + win] ** 2)) + 1e-12)
                for i in range(n_f)
            ], dtype=np.float64)
            thr = max(1e-4, float(np.percentile(rms, 20) + 0.12 * (np.percentile(rms, 95) - np.percentile(rms, 20))))
            is_speech = rms > thr

            # Extract contiguous speech & silent intervals (internal pauses only, trimming leading/trailing silence)
            speech_idx = np.where(is_speech)[0]
            pauses: List[float] = []
            speech_bursts: List[float] = []
            if speech_idx.size > 0:
                first_s, last_s = int(speech_idx[0]), int(speech_idx[-1])
                cur_state = True
                run_start = first_s
                for fi in range(first_s, last_s + 1):
                    st = bool(is_speech[fi])
                    if st != cur_state:
                        seg_dur = (fi - run_start) * hop / float(sr)
                        if cur_state:
                            speech_bursts.append(seg_dur)
                        else:
                            if seg_dur >= CONFIG["min_pause_sec"]:
                                pauses.append(seg_dur)
                        cur_state = st
                        run_start = fi
                # Close final speech segment
                seg_dur = (last_s + 1 - run_start) * hop / float(sr)
                if cur_state:
                    speech_bursts.append(seg_dur)

            phonation_time = float(sum(speech_bursts))
            total_pause_dur = float(sum(pauses))
            n_pauses = len(pauses)
            n_long_pauses = sum(1 for p in pauses if p >= CONFIG["long_pause_sec"])
            n_interruptions = sum(1 for sb in speech_bursts if sb < CONFIG["short_interruption_burst_sec"])

            feats.update({
                "disf_pause_count": float(n_pauses),
                "disf_pause_total_dur_sec": safe_float(total_pause_dur),
                "disf_pause_mean_dur_sec": safe_float(np.mean(pauses)) if pauses else 0.0,
                "disf_pause_median_dur_sec": safe_float(np.median(pauses)) if pauses else 0.0,
                "disf_pause_max_dur_sec": safe_float(np.max(pauses)) if pauses else 0.0,
                "disf_pause_min_dur_sec": safe_float(np.min(pauses)) if pauses else 0.0,
                "disf_pause_std_dur_sec": safe_float(np.std(pauses)) if pauses else 0.0,
                "disf_pause_cv": safe_float(np.std(pauses) / (np.mean(pauses) + 1e-12)) if pauses else 0.0,
                "disf_pause_to_speech_ratio": safe_float(total_pause_dur / max(phonation_time, 0.1)),
                "disf_pause_long_count": float(n_long_pauses),
                "disf_aud_phonation_time_sec": safe_float(phonation_time),
                "disf_aud_speech_interruptions_count": float(n_interruptions),
                "disf_aud_pause_rate_per_min": safe_float(n_pauses / max(dur_total / 60.0, 1e-3)),
                "disf_aud_temporal_hesitation_index": safe_float((n_pauses + n_interruptions) / max(phonation_time, 0.1)),
            })

            # --- Transcript-derived disfluencies (clearly separated from audio pauses) ---
            words = [w.lower() for w in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ'-]+", text)]
            n_words = len(words)
            if n_words > 0:
                filled_cnt = len(_FILLED_PAUSE_RE.findall(text))
                um_uh_cnt = len(_UM_UH_RE.findall(text))
                word_rep_cnt = sum(1 for i in range(1, n_words) if words[i] == words[i - 1])
                phrase_rep_cnt = sum(
                    1 for i in range(n_words - 3)
                    if (words[i], words[i + 1]) == (words[i + 2], words[i + 3])
                )
                false_start_cnt = len(_FALSE_START_RE.findall(text))
                self_corr_cnt = len(_SELF_CORRECTION_RE.findall(text))
                # Incomplete phrases: trailing ellipsis or very short isolated segments (<= 2 words)
                segs = tr.get("segments", [])
                incomp_cnt = text.count("...") + sum(1 for s in segs if 0 < len((s.get("text") or "").split()) <= 2)
                hesitation_total = filled_cnt + word_rep_cnt + phrase_rep_cnt + false_start_cnt + self_corr_cnt

                feats.update({
                    "disf_txt_asr_low_confidence_flag": float(1.0 if low_conf else 0.0),
                    "disf_txt_filled_pause_count": float(filled_cnt),
                    "disf_txt_filled_pause_per_100w": safe_float(100.0 * filled_cnt / n_words),
                    "disf_txt_um_uh_count": float(um_uh_cnt),
                    "disf_txt_um_uh_per_100w": safe_float(100.0 * um_uh_cnt / n_words),
                    "disf_txt_word_repetition_count": float(word_rep_cnt),
                    "disf_txt_phrase_repetition_count": float(phrase_rep_cnt),
                    "disf_txt_false_start_count": float(false_start_cnt),
                    "disf_txt_self_correction_count": float(self_corr_cnt),
                    "disf_txt_incomplete_phrase_count": float(incomp_cnt),
                    "disf_txt_hesitation_freq_per_100w": safe_float(100.0 * hesitation_total / n_words),
                    "disf_txt_disfluency_rate_per_min": safe_float(hesitation_total / max(dur_total / 60.0, 1e-3)),
                })
            else:
                for k in (
                    "disf_txt_asr_low_confidence_flag", "disf_txt_filled_pause_count",
                    "disf_txt_filled_pause_per_100w", "disf_txt_um_uh_count", "disf_txt_um_uh_per_100w",
                    "disf_txt_word_repetition_count", "disf_txt_phrase_repetition_count",
                    "disf_txt_false_start_count", "disf_txt_self_correction_count",
                    "disf_txt_incomplete_phrase_count", "disf_txt_hesitation_freq_per_100w",
                    "disf_txt_disfluency_rate_per_min",
                ):
                    feats[k] = float("nan")
            status = "completed"
        except Exception as exc:
            status = f"failed: {exc}"
            logger.log("experiment_05_disfluency", "failed", rec_id, detail=str(exc), duration_sec=time.time() - t0)

        records.append({
            "participant_id": part_id,
            "recording_id": rec_id,
            "extraction_status": status,
            **feats,
        })

    domain_groups = {
        "pause_statistics": {
            "silent_pause_metrics": [
                "disf_pause_count", "disf_pause_total_dur_sec", "disf_pause_mean_dur_sec",
                "disf_pause_median_dur_sec", "disf_pause_max_dur_sec", "disf_pause_min_dur_sec",
                "disf_pause_std_dur_sec", "disf_pause_cv", "disf_pause_to_speech_ratio", "disf_pause_long_count",
            ],
        },
        "audio_derived": {
            "phonation_and_interruptions": [
                "disf_aud_phonation_time_sec", "disf_aud_speech_interruptions_count",
                "disf_aud_pause_rate_per_min", "disf_aud_temporal_hesitation_index",
            ],
        },
        "transcript_derived": {
            "filled_pauses_and_um_uh": [
                "disf_txt_asr_low_confidence_flag", "disf_txt_filled_pause_count",
                "disf_txt_filled_pause_per_100w", "disf_txt_um_uh_count", "disf_txt_um_uh_per_100w",
            ],
            "repetitions_repairs_and_rate": [
                "disf_txt_word_repetition_count", "disf_txt_phrase_repetition_count",
                "disf_txt_false_start_count", "disf_txt_self_correction_count",
                "disf_txt_incomplete_phrase_count", "disf_txt_hesitation_freq_per_100w",
                "disf_txt_disfluency_rate_per_min",
            ],
        },
    }
    df_exp5 = save_experiment_feature_tables(exp_dir, "experiment_05_disfluency", records, domain_groups)
    cache_mgr.record_fingerprint("exp05_disfluency", rec_out, exp5_sig, audio_hashes=audio_hashes, extra={"n_columns": len(df_exp5.columns)})
    cache_mgr.save_fingerprints()
    logger.log("experiment_05_disfluency", "completed", duration_sec=time.time() - t_exp)
    print(f"[EXPERIMENT 5 COMPLETE] Shape={df_exp5.shape} in {time.time() - t_exp:.1f}s")
    return df_exp5


# ==============================================================================
# SECTION 12: EXPERIMENT 6 — PARALINGUISTIC FEATURE EXTRACTION
# ==============================================================================

def run_experiment_06_paralinguistic(
    manifest_df: "pd.DataFrame",
    recording_path_map: Dict[str, Path],
    exp1_df: Optional["pd.DataFrame"],
    output_root: Path,
    cache_mgr: PersistentCacheManager,
    logger: ExtractionLogger,
    dict_reg: FeatureDictionaryRegistry,
    env_info: Dict[str, Any],
) -> "pd.DataFrame":
    import numpy as np
    import pandas as pd

    print("\n" + "=" * 80)
    print("EXPERIMENT 6: PARALINGUISTIC FEATURE EXTRACTION (PROSODY, eGeMAPS & SER)")
    print("=" * 80)
    t_exp = time.time()
    exp_dir = output_root / "08_Experiment_06_Paralinguistic"
    rec_out = exp_dir / "recording_level" / "experiment_06_paralinguistic_recording_level.parquet"

    dict_reg.register("para_ref_exp1_*", "Experiment_06_Paralinguistic", "voice_quality", "Shared pitch/intensity/jitter/shimmer/HNR/spectral tilt referenced from Exp 1 without recomputation", "Provenance lookup", "Reference to Experiment 1", "pandas", CONFIG["acoustic_sr"], "10-25ms", "10ms", "referenced scalar", source_feature_ref="Experiment_01_Acoustic::prosodic_voice_quality")
    dict_reg.register("para_pros_*", "Experiment_06_Paralinguistic", "prosody", "Pitch contour slope, inflection rate, quartile temporal variation & vocal expressiveness", "Contour regression & temporal quartile variance", "Praat/RMS contour dynamics", "praat-parselmouth/numpy", CONFIG["speech_model_sr"], "25ms", "10ms", "contour dynamics")
    dict_reg.register("para_egemaps_*", "Experiment_06_Paralinguistic", "emotional_prosody", "openSMILE eGeMAPSv02 88 paralinguistic/affective speech functionals + vocal arousal proxy", "Geneva Minimalistic Acoustic Parameter Set v02", "openSMILE Functionals", "opensmile", CONFIG["speech_model_sr"], "20-60ms", "10ms", "88 eGeMAPS functionals")
    dict_reg.register("para_ser_est_*", "Experiment_06_Paralinguistic", "learned_representations", "Pretrained SER emotion probability estimates & hidden embeddings (model estimates, NOT confirmed psychological states)", "Frozen wav2vec2-base-superb-er", "Transformers AudioClassification", "transformers/torch", CONFIG["speech_model_sr"], "20ms", "20ms", "mean pooled embedding + class probs")

    valid_rows = manifest_df[manifest_df["is_valid_audio"]].reset_index(drop=True)
    rec_ids = valid_rows["recording_id"].astype(str).tolist()
    audio_hashes = dict(zip(valid_rows["recording_id"].astype(str), valid_rows["audio_sha256"].astype(str)))

    exp6_sig = stable_dict_hash({
        "exp": 6,
        "opensmile": env_info["installed_packages"].get("opensmile"),
        "ser_model_id": CONFIG["ser_model_id"] if CONFIG["enable_ser_model"] else None,
    })
    if cache_mgr.is_valid_parquet_cache("exp06_paralinguistic", rec_out, rec_ids, audio_hashes, exp6_sig):
        print("[CACHE HIT] Reusing validated Experiment 6 Paralinguistic features from Google Drive.")
        logger.log("experiment_06_paralinguistic", "reused")
        return pd.read_parquet(rec_out, engine="pyarrow")

    # Lookup shared Experiment 1 voice quality / pitch features (zero redundant recomputation)
    exp1_lookup: Dict[str, Dict[str, Any]] = {}
    if exp1_df is not None and not exp1_df.empty:
        exp1_lookup = exp1_df.set_index("recording_id").to_dict(orient="index")

    # Initialize openSMILE eGeMAPSv02 if available
    smile = None
    try:
        import opensmile  # type: ignore
        smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )
    except Exception as exc:
        print(f"[WARN] openSMILE eGeMAPSv02 unavailable ({exc}); will compute acoustic prosody dynamics and mark eGeMAPS unavailable.")

    # Optional pretrained SER model (clearly documented as model estimate)
    ser_fe = ser_model = None
    if CONFIG["enable_ser_model"]:
        try:
            import torch  # type: ignore
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification  # type: ignore
            ser_fe = AutoFeatureExtractor.from_pretrained(CONFIG["ser_model_id"])
            ser_model = AutoModelForAudioClassification.from_pretrained(CONFIG["ser_model_id"])
            ser_model.eval()
        except Exception as exc:
            print(f"[WARN] Pretrained SER model unavailable ({exc}); learned emotion estimates will be marked NaN.")

    shared_exp1_cols = [
        "pvq_f0_mean", "pvq_f0_std", "pvq_f0_cv", "pvq_intensity_mean_db",
        "pvq_intensity_std_db", "pvq_jitter_local", "pvq_shimmer_local",
        "pvq_hnr_db", "pvq_spectral_tilt",
    ]

    records: List[Dict[str, Any]] = []
    ser_embs: List[np.ndarray] = []
    ser_idx_rows: List[Dict[str, Any]] = []
    egemaps_cols: List[str] = []
    ser_prob_cols: List[str] = []
    n_total = len(valid_rows)

    for idx, row in valid_rows.iterrows():
        rec_id = str(row["recording_id"])
        part_id = str(row["participant_id"])
        print(f"  Paralinguistic extraction: recording {idx + 1} of {n_total} ({rec_id})")
        t0 = time.time()

        e1 = exp1_lookup.get(rec_id, {})
        feats: Dict[str, Any] = {}

        # Reference shared Exp 1 measurements (provenance preserved)
        for col in shared_exp1_cols:
            feats[f"para_ref_exp1_{col}"] = safe_float(e1.get(col, float("nan")))

        try:
            y16, sr16 = load_standardized_audio(recording_path_map[rec_id], CONFIG["speech_model_sr"])

            # Temporal vocal variation across 4 quartiles of recording
            quartiles = np.array_split(y16, 4)
            q_rms = [math.sqrt(float(np.mean(q ** 2)) + 1e-12) for q in quartiles]
            q_db = [20.0 * math.log10(r + 1e-12) for r in q_rms]
            feats["para_pros_intensity_quartile_std_db"] = safe_float(np.std(q_db))
            feats["para_pros_intensity_dynamic_range_db"] = safe_float(max(q_db) - min(q_db))
            feats["para_pros_intensity_slope_db"] = safe_float(np.polyfit([0, 1, 2, 3], q_db, 1)[0])

            # Pitch contour dynamics (slope, inflection rate, rising ratio)
            f0_slope = f0_inflect = f0_rise = float("nan")
            try:
                import parselmouth  # type: ignore
                snd = parselmouth.Sound(y16.astype(np.float64), sampling_frequency=float(sr16))
                pitch = snd.to_pitch(time_step=0.02, pitch_floor=75.0, pitch_ceiling=500.0)
                f0_arr = pitch.selected_array["frequency"]
                v_idx = np.where(f0_arr > 0)[0]
                if v_idx.size >= 5:
                    f0_v = f0_arr[v_idx]
                    t_v = v_idx * 0.02
                    f0_slope = safe_float(np.polyfit(t_v, f0_v, 1)[0])
                    df0 = np.diff(f0_v)
                    f0_rise = safe_float(np.mean(df0 > 0))
                    # Inflection rate: sign changes in derivative per voiced second
                    sign_changes = int(np.sum(np.diff(np.sign(df0)) != 0))
                    f0_inflect = safe_float(sign_changes / max(len(f0_v) * 0.02, 0.1))
            except Exception:
                pass
            feats["para_pros_f0_contour_slope_hz_s"] = f0_slope
            feats["para_pros_f0_rising_ratio"] = f0_rise
            feats["para_pros_f0_inflection_rate"] = f0_inflect

            # Vocal arousal & expressiveness acoustic proxies (combining intensity & pitch variability)
            int_std = safe_float(e1.get("pvq_intensity_std_db", np.std(q_db)))
            f0_cv = safe_float(e1.get("pvq_f0_cv"))
            feats["para_pros_vocal_arousal_proxy"] = safe_float(np.nanmean([int_std, feats["para_pros_intensity_dynamic_range_db"]]))
            feats["para_pros_vocal_expressiveness_proxy"] = safe_float(
                (f0_cv * int_std) if (math.isfinite(f0_cv) and math.isfinite(int_std)) else float("nan")
            )

            # openSMILE eGeMAPSv02
            if smile is not None:
                try:
                    eg_df = smile.process_signal(y16, sr16)
                    for c in eg_df.columns:
                        clean_c = "para_egemaps_" + re.sub(r"[^A-Za-z0-9_]+", "_", str(c)).strip("_")
                        feats[clean_c] = safe_float(eg_df[c].iloc[0])
                        if clean_c not in egemaps_cols:
                            egemaps_cols.append(clean_c)
                except Exception as exc:
                    logger.log("experiment_06_paralinguistic", "egemaps_error", rec_id, detail=str(exc))

            # Pretrained SER model estimates (model estimates, NOT confirmed psychological states)
            if ser_model is not None and ser_fe is not None:
                try:
                    import torch  # type: ignore
                    # Use up to 20s central active speech window for CPU speed
                    max_s = 16000 * 20
                    seg_ser = y16[:max_s]
                    inputs = ser_fe(seg_ser, sampling_rate=16000, return_tensors="pt", padding=True)
                    with torch.no_grad():
                        out = ser_model(**inputs, output_hidden_states=True)
                        probs = torch.softmax(out.logits[0], dim=-1).cpu().numpy()
                        id2lbl = ser_model.config.id2label
                        for ci, pr in enumerate(probs):
                            cname = f"para_ser_est_prob_{str(id2lbl.get(ci, ci)).lower()}"
                            feats[cname] = safe_float(pr)
                            if cname not in ser_prob_cols:
                                ser_prob_cols.append(cname)
                        hid = out.hidden_states[-1][0].mean(dim=0).cpu().numpy().astype(np.float32)
                        ser_embs.append(hid)
                        ser_idx_rows.append({"row_index": len(ser_embs) - 1, "participant_id": part_id, "recording_id": rec_id})
                except Exception as exc:
                    logger.log("experiment_06_paralinguistic", "ser_error", rec_id, detail=str(exc))

            status = "completed"
        except Exception as exc:
            status = f"failed: {exc}"
            logger.log("experiment_06_paralinguistic", "failed", rec_id, detail=str(exc), duration_sec=time.time() - t0)

        records.append({
            "participant_id": part_id,
            "recording_id": rec_id,
            "extraction_status": status,
            **feats,
        })

    if ser_embs:
        lr_dir = exp_dir / "learned_representations"
        atomic_write_npy(lr_dir / "ser_wav2vec2_mean_embeddings.npy", np.vstack(ser_embs))
        atomic_write_parquet(lr_dir / "ser_recording_index.parquet", pd.DataFrame(ser_idx_rows))

    if ser_model is not None:
        del ser_model, ser_fe
    if smile is not None:
        del smile
    gc.collect()

    domain_groups: Dict[str, Dict[str, List[str]]] = {
        "voice_quality": {
            "shared_exp1_voice_quality_provenance": [f"para_ref_exp1_{c}" for c in shared_exp1_cols],
        },
        "prosody": {
            "pitch_contour_and_temporal_variation": [
                "para_pros_intensity_quartile_std_db", "para_pros_intensity_dynamic_range_db",
                "para_pros_intensity_slope_db", "para_pros_f0_contour_slope_hz_s",
                "para_pros_f0_rising_ratio", "para_pros_f0_inflection_rate",
                "para_pros_vocal_arousal_proxy", "para_pros_vocal_expressiveness_proxy",
            ],
        },
    }
    if egemaps_cols:
        domain_groups["emotional_prosody"] = {"opensmile_egemaps_v02": egemaps_cols}
    if ser_prob_cols:
        domain_groups["learned_representations"] = {"ser_emotion_estimates": ser_prob_cols}

    df_exp6 = save_experiment_feature_tables(exp_dir, "experiment_06_paralinguistic", records, domain_groups)
    cache_mgr.record_fingerprint("exp06_paralinguistic", rec_out, exp6_sig, audio_hashes=audio_hashes, extra={"n_columns": len(df_exp6.columns)})
    cache_mgr.save_fingerprints()
    logger.log("experiment_06_paralinguistic", "completed", duration_sec=time.time() - t_exp)
    print(f"[EXPERIMENT 6 COMPLETE] Shape={df_exp6.shape} in {time.time() - t_exp:.1f}s")
    return df_exp6


# ==============================================================================
# SECTION 13: EXPERIMENT 7 — CONVERSATIONAL FEATURE EXTRACTION
# ==============================================================================

def run_experiment_07_conversational(
    manifest_df: "pd.DataFrame",
    diarizations: Dict[str, Dict[str, Any]],
    output_root: Path,
    cache_mgr: PersistentCacheManager,
    logger: ExtractionLogger,
    dict_reg: FeatureDictionaryRegistry,
) -> "pd.DataFrame":
    import numpy as np
    import pandas as pd

    print("\n" + "=" * 80)
    print("EXPERIMENT 7: CONVERSATIONAL FEATURE EXTRACTION (TURN-TAKING & INTERACTION)")
    print("=" * 80)
    t_exp = time.time()
    exp_dir = output_root / "09_Experiment_07_Conversational"
    rec_out = exp_dir / "recording_level" / "experiment_07_conversational_recording_level.parquet"

    for dom, pref, desc in [
        ("speaker_segments", "conv_seg_*", "Speaker count, total speech segments & diarization reliability indicator"),
        ("turn_taking", "conv_turn_*", "Number of turns, speaker changes, turn duration mean/median/std/CV & alternation rate"),
        ("response_latency", "conv_lat_*", "Inter-speaker response latency mean/median/std & overlap/interruption frequency"),
        ("interaction_features", "conv_int_*", "Target-speaker speaking time, interviewer-to-target ratio, participation balance & monologue index (NaN when speaker attribution unreliable)"),
    ]:
        dict_reg.register(pref, "Experiment_07_Conversational", dom, desc, "Speaker diarization turn-sequence analysis", "pyannote.audio / flagged fallback", "pyannote.audio/numpy", None, None, None, "turn-level aggregated statistics")

    valid_rows = manifest_df[manifest_df["is_valid_audio"]].reset_index(drop=True)
    rec_ids = valid_rows["recording_id"].astype(str).tolist()
    audio_hashes = dict(zip(valid_rows["recording_id"].astype(str), valid_rows["audio_sha256"].astype(str)))

    exp7_sig = stable_dict_hash({
        "exp": 7,
        "diar_methods": sorted({str(diarizations.get(r, {}).get("diarization_method")) for r in rec_ids}),
    })
    if cache_mgr.is_valid_parquet_cache("exp07_conversational", rec_out, rec_ids, audio_hashes, exp7_sig):
        print("[CACHE HIT] Reusing validated Experiment 7 Conversational features from Google Drive.")
        logger.log("experiment_07_conversational", "reused")
        return pd.read_parquet(rec_out, engine="pyarrow")

    records: List[Dict[str, Any]] = []
    n_total = len(valid_rows)

    for idx, row in valid_rows.iterrows():
        rec_id = str(row["recording_id"])
        part_id = str(row["participant_id"])
        dur_rec = safe_float(row["duration_sec"])
        print(f"  Conversational extraction: recording {idx + 1} of {n_total} ({rec_id})")

        diar = diarizations.get(rec_id, {})
        segs = sorted(diar.get("segments", []), key=lambda s: (s["start"], s["end"]))
        reliable = bool(diar.get("target_speaker_attribution_reliable", False))
        n_spk = int(diar.get("n_speakers", 0))

        # Initialize all speaker-dependent metrics as NaN (unavailable unless reliable)
        feats: Dict[str, Any] = {
            "conv_seg_diarization_reliable_flag": float(1.0 if reliable else 0.0),
            "conv_seg_n_speakers": float(n_spk) if segs else float("nan"),
            "conv_seg_total_segments": float(len(segs)),
            "conv_turn_count": float("nan"),
            "conv_turn_dur_mean_sec": float("nan"),
            "conv_turn_dur_median_sec": float("nan"),
            "conv_turn_dur_std_sec": float("nan"),
            "conv_turn_dur_cv": float("nan"),
            "conv_turn_speaker_changes": float("nan"),
            "conv_turn_changes_per_min": float("nan"),
            "conv_lat_response_latency_mean_sec": float("nan"),
            "conv_lat_response_latency_median_sec": float("nan"),
            "conv_lat_response_latency_std_sec": float("nan"),
            "conv_lat_overlap_count": float("nan"),
            "conv_lat_overlap_total_sec": float("nan"),
            "conv_lat_interruption_freq_per_min": float("nan"),
            "conv_int_target_speaking_time_sec": float("nan"),
            "conv_int_interviewer_to_target_ratio": float("nan"),
            "conv_int_conversational_participation": float("nan"),
            "conv_int_response_duration_mean_sec": float("nan"),
            "conv_int_turn_balance_entropy": float("nan"),
        }

        if segs and reliable:
            # Merge consecutive segments by the same speaker into turns
            turns: List[Dict[str, Any]] = []
            for s in segs:
                if turns and turns[-1]["speaker"] == s["speaker"] and (s["start"] - turns[-1]["end"]) < 0.5:
                    turns[-1]["end"] = max(turns[-1]["end"], s["end"])
                else:
                    turns.append(dict(s))

            turn_durs = [max(0.0, t["end"] - t["start"]) for t in turns]
            feats["conv_turn_count"] = float(len(turns))
            if turn_durs:
                feats["conv_turn_dur_mean_sec"] = safe_float(np.mean(turn_durs))
                feats["conv_turn_dur_median_sec"] = safe_float(np.median(turn_durs))
                feats["conv_turn_dur_std_sec"] = safe_float(np.std(turn_durs))
                feats["conv_turn_dur_cv"] = safe_float(np.std(turn_durs) / (np.mean(turn_durs) + 1e-12))

            # Speaker changes, response latencies, overlaps/interruptions
            spk_changes = 0
            latencies: List[float] = []
            overlaps: List[float] = []
            for i in range(1, len(turns)):
                if turns[i]["speaker"] != turns[i - 1]["speaker"]:
                    spk_changes += 1
                    gap = turns[i]["start"] - turns[i - 1]["end"]
                    if gap >= 0:
                        latencies.append(gap)
                    else:
                        overlaps.append(abs(gap))
            feats["conv_turn_speaker_changes"] = float(spk_changes)
            feats["conv_turn_changes_per_min"] = safe_float(spk_changes / max(dur_rec / 60.0, 1e-3))
            if latencies:
                feats["conv_lat_response_latency_mean_sec"] = safe_float(np.mean(latencies))
                feats["conv_lat_response_latency_median_sec"] = safe_float(np.median(latencies))
                feats["conv_lat_response_latency_std_sec"] = safe_float(np.std(latencies))
            feats["conv_lat_overlap_count"] = float(len(overlaps))
            feats["conv_lat_overlap_total_sec"] = safe_float(sum(overlaps))
            feats["conv_lat_interruption_freq_per_min"] = safe_float(len(overlaps) / max(dur_rec / 60.0, 1e-3))

            # Target speaker vs interviewer metrics
            spk_time: Dict[str, float] = defaultdict(float)
            for t in turns:
                spk_time[t["speaker"]] += max(0.0, t["end"] - t["start"])
            tot_spk_time = sum(spk_time.values())
            dom_spk = diar.get("dominant_speaker_id") or (max(spk_time, key=spk_time.get) if spk_time else None)
            if dom_spk and tot_spk_time > 0:
                t_time = spk_time[dom_spk]
                other_time = tot_spk_time - t_time
                feats["conv_int_target_speaking_time_sec"] = safe_float(t_time)
                feats["conv_int_interviewer_to_target_ratio"] = safe_float(other_time / max(t_time, 1e-3))
                feats["conv_int_conversational_participation"] = safe_float(t_time / tot_spk_time)
                target_turn_durs = [max(0.0, t["end"] - t["start"]) for t in turns if t["speaker"] == dom_spk]
                if target_turn_durs:
                    feats["conv_int_response_duration_mean_sec"] = safe_float(np.mean(target_turn_durs))
                probs = [v / tot_spk_time for v in spk_time.values() if v > 0]
                feats["conv_int_turn_balance_entropy"] = safe_float(-sum(p * math.log2(p) for p in probs))
            status = "completed"
        else:
            status = "unavailable_unreliable_speaker_attribution"

        records.append({
            "participant_id": part_id,
            "recording_id": rec_id,
            "extraction_status": status,
            **feats,
        })

    domain_groups = {
        "speaker_segments": {
            "speaker_segment_summary": ["conv_seg_diarization_reliable_flag", "conv_seg_n_speakers", "conv_seg_total_segments"],
        },
        "turn_taking": {
            "turn_statistics": [
                "conv_turn_count", "conv_turn_dur_mean_sec", "conv_turn_dur_median_sec",
                "conv_turn_dur_std_sec", "conv_turn_dur_cv", "conv_turn_speaker_changes", "conv_turn_changes_per_min",
            ],
        },
        "response_latency": {
            "latency_and_overlap": [
                "conv_lat_response_latency_mean_sec", "conv_lat_response_latency_median_sec",
                "conv_lat_response_latency_std_sec", "conv_lat_overlap_count",
                "conv_lat_overlap_total_sec", "conv_lat_interruption_freq_per_min",
            ],
        },
        "interaction_features": {
            "participation_and_interaction": [
                "conv_int_target_speaking_time_sec", "conv_int_interviewer_to_target_ratio",
                "conv_int_conversational_participation", "conv_int_response_duration_mean_sec",
                "conv_int_turn_balance_entropy",
            ],
        },
    }
    df_exp7 = save_experiment_feature_tables(exp_dir, "experiment_07_conversational", records, domain_groups)
    cache_mgr.record_fingerprint("exp07_conversational", rec_out, exp7_sig, audio_hashes=audio_hashes, extra={"n_columns": len(df_exp7.columns)})
    cache_mgr.save_fingerprints()
    logger.log("experiment_07_conversational", "completed", duration_sec=time.time() - t_exp)
    print(f"[EXPERIMENT 7 COMPLETE] Shape={df_exp7.shape} in {time.time() - t_exp:.1f}s")
    return df_exp7


# ==============================================================================
# SECTION 14: INDEPENDENT WAVLM-BASE-PLUS FROZEN EMBEDDING BRANCH
# ==============================================================================

def run_wavlm_embedding_extraction(
    manifest_df: "pd.DataFrame",
    recording_path_map: Dict[str, Path],
    output_root: Path,
    cache_mgr: PersistentCacheManager,
    logger: ExtractionLogger,
    dict_reg: FeatureDictionaryRegistry,
    env_info: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Independent frozen WavLM-base-plus branch (NO training or fine-tuning).
    Extracts final hidden-layer mean (768), std (768), and mean+std (1536)
    embeddings using CPU-friendly sliding-window chunking.
    """
    import numpy as np
    import pandas as pd

    print("\n" + "=" * 80)
    print("STAGE 4: INDEPENDENT WAVLM-BASE-PLUS FROZEN EMBEDDING EXTRACTION")
    print("=" * 80)
    t_exp = time.time()

    wavlm_dir = output_root / "10_WavLM_Embeddings"
    per_rec_dir = wavlm_dir / "per_recording"
    per_rec_dir.mkdir(parents=True, exist_ok=True)

    mean_path = wavlm_dir / "wavlm_mean_embeddings_768d.npy"
    std_path = wavlm_dir / "wavlm_std_embeddings_768d.npy"
    concat_path = wavlm_dir / "wavlm_mean_std_embeddings_1536d.npy"
    idx_path = wavlm_dir / "wavlm_recording_index.parquet"

    dict_reg.register(
        "wavlm_base_plus_hidden_final", "WavLM_Base_Plus_Branch", "deep_speech_representation",
        "Frozen microsoft/wavlm-base-plus final transformer hidden-layer mean (768), std (768) & mean+std (1536) embeddings",
        "Self-supervised transformer last hidden state temporal pooling",
        "WavLMModel (frozen weights, torch.no_grad, 30s sliding window)",
        "transformers/torch", 16000, "20ms receptive field", "20ms",
        "temporal mean (768), std (768), concat (1536)", data_type="float32", output_dimensions="768 / 768 / 1536"
    )

    valid_rows = manifest_df[manifest_df["is_valid_audio"]].reset_index(drop=True)
    rec_ids = valid_rows["recording_id"].astype(str).tolist()
    audio_hashes = dict(zip(valid_rows["recording_id"].astype(str), valid_rows["audio_sha256"].astype(str)))

    wavlm_sig = stable_dict_hash({
        "model_id": CONFIG["wavlm_model_id"],
        "sr": 16000,
        "chunk_sec": CONFIG["wavlm_chunk_sec"],
        "stride_sec": CONFIG["wavlm_stride_sec"],
        "transformers_ver": env_info["installed_packages"].get("transformers"),
    })

    # Check if consolidated matrix already valid in cache
    if (
        not CONFIG["force_recompute"]
        and mean_path.exists() and std_path.exists() and concat_path.exists() and idx_path.exists()
        and cache_mgr.is_valid_parquet_cache("wavlm_branch", idx_path, rec_ids, audio_hashes, wavlm_sig)
    ):
        arr_m = np.load(mean_path)
        arr_s = np.load(std_path)
        arr_c = np.load(concat_path)
        if arr_m.shape == (len(rec_ids), 768) and arr_s.shape == (len(rec_ids), 768) and arr_c.shape == (len(rec_ids), 1536):
            print("[CACHE HIT] Reusing validated WavLM-base-plus embeddings (768 / 768 / 1536) from Google Drive.")
            logger.log("wavlm_branch", "reused")
            return {"status": "reused", "n_recordings": len(rec_ids), "dims": (768, 768, 1536)}

    # Lazy-load WavLM only if at least one recording needs extraction
    fe = model = None
    wavlm_unavail_reason: Optional[str] = None

    def get_wavlm():
        nonlocal fe, model, wavlm_unavail_reason
        if model is not None or wavlm_unavail_reason is not None:
            return fe, model
        try:
            import torch  # type: ignore
            from transformers import AutoFeatureExtractor, WavLMModel  # type: ignore
            print(f"[WAVLM] Loading frozen {CONFIG['wavlm_model_id']} on CPU...")
            fe = AutoFeatureExtractor.from_pretrained(CONFIG["wavlm_model_id"])
            model = WavLMModel.from_pretrained(CONFIG["wavlm_model_id"])
            model.eval()
            for p in model.parameters():
                p.requires_grad = False
            return fe, model
        except Exception as exc:
            wavlm_unavail_reason = f"wavlm_unavailable: {exc}"
            print(f"[WARN] {wavlm_unavail_reason}")
            return None, None

    mean_list: List[np.ndarray] = []
    std_list: List[np.ndarray] = []
    concat_list: List[np.ndarray] = []
    index_rows: List[Dict[str, Any]] = []

    n_total = len(valid_rows)
    reused_n = 0
    extracted_n = 0
    failed_n = 0

    for idx, row in valid_rows.iterrows():
        rec_id = str(row["recording_id"])
        part_id = str(row["participant_id"])
        audio_sha = str(row["audio_sha256"])
        rec_npz = per_rec_dir / f"{rec_id}_wavlm.npz"
        rec_cache_key = f"wavlm::{rec_id}"

        loaded_ok = False
        if not CONFIG["force_recompute"] and rec_npz.exists():
            fp = cache_mgr.fingerprints.get(rec_cache_key, {})
            if fp.get("audio_sha256") == audio_sha and fp.get("config_hash") == wavlm_sig:
                try:
                    with np.load(rec_npz) as z:
                        m_v = z["mean_768"]
                        s_v = z["std_768"]
                        c_v = z["mean_std_1536"]
                    if m_v.shape == (768,) and s_v.shape == (768,) and c_v.shape == (1536,) and np.all(np.isfinite(c_v)):
                        mean_list.append(m_v.astype(np.float32))
                        std_list.append(s_v.astype(np.float32))
                        concat_list.append(c_v.astype(np.float32))
                        index_rows.append({"row_index": idx, "participant_id": part_id, "recording_id": rec_id, "extraction_status": "reused"})
                        reused_n += 1
                        loaded_ok = True
                except Exception:
                    loaded_ok = False

        if loaded_ok:
            continue

        print(f"  WavLM extraction: recording {idx + 1} of {n_total} ({rec_id})")
        t0 = time.time()
        fe_inst, mod_inst = get_wavlm()
        if mod_inst is None or fe_inst is None:
            mean_list.append(np.full((768,), np.nan, dtype=np.float32))
            std_list.append(np.full((768,), np.nan, dtype=np.float32))
            concat_list.append(np.full((1536,), np.nan, dtype=np.float32))
            index_rows.append({"row_index": idx, "participant_id": part_id, "recording_id": rec_id, "extraction_status": f"unavailable: {wavlm_unavail_reason}"})
            failed_n += 1
            continue

        try:
            import torch  # type: ignore
            y16, _ = load_standardized_audio(recording_path_map[rec_id], 16000)
            chunk_len = int(CONFIG["wavlm_chunk_sec"] * 16000)
            stride_len = int(CONFIG["wavlm_stride_sec"] * 16000)
            hidden_chunks: List[np.ndarray] = []

            if len(y16) <= chunk_len:
                chunks = [y16]
            else:
                chunks = [y16[s: s + chunk_len] for s in range(0, len(y16), stride_len) if len(y16[s: s + chunk_len]) >= 1600]

            for ch in chunks:
                inputs = fe_inst(ch, sampling_rate=16000, return_tensors="pt", padding=False)
                with torch.no_grad():
                    outputs = mod_inst(**inputs)
                    h = outputs.last_hidden_state[0].cpu().numpy().astype(np.float32)  # (T, 768)
                    hidden_chunks.append(h)

            all_h = np.vstack(hidden_chunks)
            m_v = np.mean(all_h, axis=0).astype(np.float32)
            s_v = np.std(all_h, axis=0).astype(np.float32)
            c_v = np.concatenate([m_v, s_v]).astype(np.float32)

            if m_v.shape != (768,) or s_v.shape != (768,) or c_v.shape != (1536,) or not np.all(np.isfinite(c_v)):
                raise ValueError(f"Invalid WavLM embedding shape or non-finite values: {c_v.shape}")

            atomic_write_npz(rec_npz, mean_768=m_v, std_768=s_v, mean_std_1536=c_v)
            cache_mgr.record_fingerprint(rec_cache_key, rec_npz, wavlm_sig, audio_sha256=audio_sha)
            mean_list.append(m_v)
            std_list.append(s_v)
            concat_list.append(c_v)
            index_rows.append({"row_index": idx, "participant_id": part_id, "recording_id": rec_id, "extraction_status": "completed"})
            extracted_n += 1
            if (idx + 1) % CONFIG["checkpoint_every_n"] == 0:
                cache_mgr.save_fingerprints()
            logger.log("wavlm_branch", "extracted", rec_id, duration_sec=time.time() - t0)
        except Exception as exc:
            mean_list.append(np.full((768,), np.nan, dtype=np.float32))
            std_list.append(np.full((768,), np.nan, dtype=np.float32))
            concat_list.append(np.full((1536,), np.nan, dtype=np.float32))
            index_rows.append({"row_index": idx, "participant_id": part_id, "recording_id": rec_id, "extraction_status": f"failed: {exc}"})
            failed_n += 1
            logger.log("wavlm_branch", "failed", rec_id, detail=str(exc), duration_sec=time.time() - t0)

    if mean_list:
        atomic_write_npy(mean_path, np.vstack(mean_list))
        atomic_write_npy(std_path, np.vstack(std_list))
        atomic_write_npy(concat_path, np.vstack(concat_list))
        atomic_write_parquet(idx_path, pd.DataFrame(index_rows))
        atomic_write_csv(wavlm_dir / "wavlm_recording_index.csv", pd.DataFrame(index_rows))
        if failed_n == 0:
            cache_mgr.record_fingerprint("wavlm_branch", idx_path, wavlm_sig, audio_hashes=audio_hashes)
        cache_mgr.save_fingerprints()

    if model is not None:
        del model, fe
        gc.collect()

    print(f"[WAVLM BRANCH COMPLETE] reused={reused_n}, extracted={extracted_n}, failed/unavailable={failed_n} in {time.time() - t_exp:.1f}s")
    return {
        "status": "completed" if failed_n == 0 else "partial_or_unavailable",
        "reused": reused_n,
        "extracted": extracted_n,
        "failed": failed_n,
        "dims": (768, 768, 1536),
    }


# ==============================================================================
# SECTION 15: FEATURE FUSION REGISTRY, QUALITY CONTROL & DRIVE VERIFICATION
# ==============================================================================

def build_feature_fusion_registry(
    output_root: Path,
    manifest_df: "pd.DataFrame",
    splits_df: "pd.DataFrame",
    exp_dfs: Dict[str, "pd.DataFrame"],
) -> None:
    """
    Save clean fusion-ready metadata index so future ML/DL models can load any
    combination of the 7 experiments + WavLM embeddings without touching audio.
    Diagnosis labels remain strictly in 12_Manifests_and_Metadata/labels_metadata.parquet.
    """
    fusion_dir = output_root / "11_Feature_Fusion_Ready"
    master_idx = manifest_df[["recording_id", "participant_id", "is_valid_audio", "duration_sec"]].merge(
        splits_df[["recording_id", "cv_fold", "holdout_split"]], on="recording_id", how="left"
    )
    atomic_write_parquet(fusion_dir / "master_recording_index.parquet", master_idx)

    registry = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "labels_file_separate": "12_Manifests_and_Metadata/labels_metadata.parquet",
        "splits_file": "12_Manifests_and_Metadata/participant_splits.parquet",
        "experiments": {
            name: {
                "recording_level_table": f"{folder}/recording_level/{name}_recording_level.parquet",
                "n_recordings": int(len(df)),
                "n_feature_columns": int(len([c for c in df.columns if c not in ("participant_id", "recording_id", "extraction_status")])),
            }
            for name, (folder, df) in exp_dfs.items()
            if df is not None and not df.empty
        },
        "wavlm_embeddings": {
            "mean_768": "10_WavLM_Embeddings/wavlm_mean_embeddings_768d.npy",
            "std_768": "10_WavLM_Embeddings/wavlm_std_embeddings_768d.npy",
            "mean_std_1536": "10_WavLM_Embeddings/wavlm_mean_std_embeddings_1536d.npy",
            "recording_index": "10_WavLM_Embeddings/wavlm_recording_index.parquet",
        },
        "usage_note": (
            "Load features by merging on recording_id, join labels ONLY during supervised training, "
            "and always fit scalers/imputers/feature-selectors strictly inside cv_fold or holdout_split=='train'."
        ),
    }
    atomic_write_json(fusion_dir / "fusion_registry.json", registry)


def run_quality_control_and_reporting(
    output_root: Path,
    exp_dfs: Dict[str, Tuple[str, "pd.DataFrame"]],
    labels_df: "pd.DataFrame",
    timings: Dict[str, float],
) -> Dict[str, Any]:
    """
    Generate comprehensive QC reports, correlation/redundancy analyses,
    class-wise descriptive statistics (for QC reporting only — raw features
    remain untouched and unpruned), and distribution plots.
    """
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("\n" + "=" * 80)
    print("STAGE 5: QUALITY CONTROL, CORRELATION ANALYSIS & RESEARCH REPORTING")
    print("=" * 80)

    qc_dir = output_root / "14_Quality_Control"
    plots_dir = qc_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    qc_summary: Dict[str, Any] = {}
    failed_unavailable_rows: List[Dict[str, Any]] = []

    for exp_name, (_, df) in exp_dfs.items():
        if df is None or df.empty:
            continue
        meta_cols = {"participant_id", "recording_id", "extraction_status"}
        feat_cols = [c for c in df.columns if c not in meta_cols]
        num_df = df[feat_cols].select_dtypes(include=[np.number])

        n_rec = int(len(df))
        n_part = int(df["participant_id"].nunique()) if "participant_id" in df.columns else 0
        n_failed_rec = int((~df["extraction_status"].astype(str).str.startswith("completed")).sum()) if "extraction_status" in df.columns else 0

        # Missing, Inf, Constant, Unavailable counts
        total_cells = int(num_df.size)
        missing_cells = int(num_df.isna().sum().sum())
        inf_cells = int(np.isinf(num_df.to_numpy(dtype=np.float64, na_value=0.0)).sum()) if num_df.size > 0 else 0
        all_nan_cols = [c for c in num_df.columns if num_df[c].isna().all()]
        const_cols = [c for c in num_df.columns if num_df[c].nunique(dropna=True) <= 1 and c not in all_nan_cols]
        valid_feat_cols = [c for c in num_df.columns if c not in all_nan_cols]

        for c in all_nan_cols:
            failed_unavailable_rows.append({"experiment": exp_name, "feature": c, "issue": "all_missing_or_unavailable"})

        # High-correlation & mathematically redundant feature analysis (|r| >= 0.95)
        high_corr_pairs: List[Dict[str, Any]] = []
        if len(valid_feat_cols) >= 2 and n_rec >= 3:
            sub_valid = num_df[valid_feat_cols].loc[:, num_df[valid_feat_cols].nunique(dropna=True) > 1]
            # Limit correlation matrix to first 180 columns if huge for fast CPU QC
            corr_cols = list(sub_valid.columns[:180])
            corr_mat = sub_valid[corr_cols].corr().abs()
            for i in range(len(corr_cols)):
                for j in range(i + 1, len(corr_cols)):
                    val = corr_mat.iat[i, j]
                    if pd.notna(val) and val >= CONFIG["high_corr_threshold"]:
                        high_corr_pairs.append({
                            "feature_1": corr_cols[i],
                            "feature_2": corr_cols[j],
                            "abs_pearson_r": round(float(val), 4),
                            "mathematically_redundant": bool(val >= 0.9999),
                        })

        if high_corr_pairs:
            atomic_write_csv(qc_dir / f"correlation_report_{exp_name}.csv", pd.DataFrame(high_corr_pairs))

        # Class-wise descriptive statistics (strictly for QC inspection; raw feature files never contain labels)
        if not num_df.empty and not labels_df.empty:
            merged_qc = df[["recording_id"]].merge(labels_df[["recording_id", "class_name"]], on="recording_id", how="left")
            merged_qc = pd.concat([merged_qc, num_df], axis=1)
            desc_rows = []
            for c in valid_feat_cols[:100]:
                row_d: Dict[str, Any] = {"feature": c}
                for cname in ("nodementia", "dementia"):
                    vals = merged_qc.loc[merged_qc["class_name"] == cname, c].dropna()
                    row_d[f"{cname}_mean"] = safe_float(vals.mean()) if len(vals) else float("nan")
                    row_d[f"{cname}_std"] = safe_float(vals.std()) if len(vals) else float("nan")
                    row_d[f"{cname}_median"] = safe_float(vals.median()) if len(vals) else float("nan")
                desc_rows.append(row_d)
            if desc_rows:
                atomic_write_csv(qc_dir / f"classwise_stats_{exp_name}.csv", pd.DataFrame(desc_rows))

            # Distribution plot for top 4 non-constant features
            plot_cols = [c for c in valid_feat_cols if c not in const_cols][:4]
            if plot_cols:
                try:
                    fig, axes = plt.subplots(1, len(plot_cols), figsize=(4.5 * len(plot_cols), 3.5))
                    if len(plot_cols) == 1:
                        axes = [axes]
                    for ax, col in zip(axes, plot_cols):
                        for cname, color in [("nodementia", "#2b8cbe"), ("dementia", "#e34a33")]:
                            v = merged_qc.loc[merged_qc["class_name"] == cname, col].dropna()
                            if len(v) > 0:
                                ax.hist(v, bins=min(20, max(5, len(v) // 2)), alpha=0.55, label=cname, color=color)
                        ax.set_title(col[:28], fontsize=9)
                        ax.legend(fontsize=7)
                    fig.suptitle(f"{exp_name} — Sample Feature Distributions", fontsize=11)
                    plt.tight_layout()
                    fig.savefig(plots_dir / f"dist_{exp_name}.png", dpi=120)
                    plt.close(fig)
                except Exception:
                    pass

        qc_summary[exp_name] = {
            "recordings_processed": n_rec,
            "participants_represented": n_part,
            "total_feature_columns": len(feat_cols),
            "numeric_feature_columns": len(num_df.columns),
            "successfully_extracted_features": len(valid_feat_cols),
            "unavailable_all_nan_features": len(all_nan_cols),
            "constant_features": len(const_cols),
            "failed_or_partial_recordings": n_failed_rec,
            "missing_value_cells": missing_cells,
            "missing_value_pct": round(100.0 * missing_cells / max(total_cells, 1), 2),
            "infinite_value_cells": inf_cells,
            "high_correlation_pairs_ge_0p95": len(high_corr_pairs),
            "extraction_time_sec": round(timings.get(exp_name, 0.0), 2),
            "ram_mb_at_qc": round(get_memory_mb(), 2) if math.isfinite(get_memory_mb()) else None,
        }

    atomic_write_json(qc_dir / "master_quality_control_report.json", qc_summary)
    atomic_write_csv(qc_dir / "master_quality_control_summary.csv", pd.DataFrame.from_dict(qc_summary, orient="index").reset_index().rename(columns={"index": "experiment"}))
    if failed_unavailable_rows:
        atomic_write_csv(qc_dir / "unavailable_and_failed_features_report.csv", pd.DataFrame(failed_unavailable_rows))

    print(f"[STAGE 5 COMPLETE] Quality control reports & distribution plots saved to {qc_dir}")
    return qc_summary


def verify_all_saved_outputs(output_root: Path) -> Dict[str, Any]:
    """
    Re-open and validate every saved Parquet, NPY, NPZ, JSON, and HDF5 file
    under output_root, and compute total storage size.
    """
    import numpy as np
    import pandas as pd

    print("\n" + "=" * 80)
    print("STAGE 6: FINAL GOOGLE DRIVE OUTPUT VERIFICATION")
    print("=" * 80)

    total_files = 0
    total_bytes = 0
    validated_files = 0
    corrupted_files: List[str] = []

    for root_str, _, files in os.walk(output_root):
        if "Model_Cache" in Path(root_str).parts:
            continue
        for fname in files:
            fpath = Path(root_str) / fname
            total_files += 1
            total_bytes += fpath.stat().st_size
            ext = fpath.suffix.lower()
            try:
                if ext == ".parquet":
                    _ = pd.read_parquet(fpath, engine="pyarrow")
                elif ext == ".npy":
                    _ = np.load(fpath)
                elif ext == ".npz":
                    with np.load(fpath) as z:
                        _ = z.files
                elif ext == ".json":
                    with open(fpath, "r", encoding="utf-8") as f:
                        json.load(f)
                elif ext == ".h5":
                    try:
                        import h5py  # type: ignore
                        with h5py.File(fpath, "r") as hf:
                            _ = list(hf.keys())
                    except ImportError:
                        pass
                validated_files += 1
            except Exception as exc:
                corrupted_files.append(f"{fpath.relative_to(output_root)}: {exc}")

    ver_report = {
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "output_root": str(output_root),
        "total_output_files_excluding_model_cache": total_files,
        "validated_files": validated_files,
        "corrupted_files_count": len(corrupted_files),
        "corrupted_files": corrupted_files,
        "total_storage_mb": round(total_bytes / (1024 ** 2), 3),
        "all_files_valid": len(corrupted_files) == 0,
    }
    atomic_write_json(output_root / "14_Quality_Control" / "final_drive_verification.json", ver_report)
    print(f"[STAGE 6 COMPLETE] Validated {validated_files}/{total_files} files ({ver_report['total_storage_mb']:.2f} MB) | All valid={ver_report['all_files_valid']}")
    return ver_report


# ==============================================================================
# SECTION 16: MAIN ORCHESTRATOR (RUN ALL STAGES END-TO-END)
# ==============================================================================

def main() -> Dict[str, Any]:
    t_start = time.time()
    print("=" * 80)
    print("DEMENTIANET SEVEN-EXPERIMENT MULTI-DOMAIN SPEECH FEATURE EXTRACTION")
    print("=" * 80)

    # 1. Mount Drive (if Colab), create required directory tree, set caches, install missing deps
    ensure_drive_mounted()
    output_root = setup_directories_and_caches()
    env_info = inspect_and_install_dependencies()

    # Save configuration & environment snapshot
    cfg_dir = output_root / "16_Configuration_and_Versions"
    atomic_write_json(cfg_dir / "pipeline_config.json", CONFIG)
    atomic_write_json(cfg_dir / "environment_and_versions.json", env_info)
    atomic_write_json(cfg_dir / "global_config_fingerprint.json", {
        "config_sha256": stable_dict_hash(CONFIG),
        "saved_utc": datetime.now(timezone.utc).isoformat(),
    })

    logger = ExtractionLogger(output_root / "15_Extraction_Logs")
    cache_mgr = PersistentCacheManager(cfg_dir, logger, force_recompute=CONFIG["force_recompute"])
    dict_reg = FeatureDictionaryRegistry(output_root / "13_Feature_Dictionaries")

    # 2. Dataset inspection, validation, pseudonymization & participant-level splits
    manifest_df, labels_df, splits_df, recording_path_map = run_dataset_inspection(output_root, logger)

    # 3. One-time transcription
    transcripts: Dict[str, Dict[str, Any]] = {}
    if CONFIG["run_transcription"]:
        transcripts = run_transcription_pipeline(manifest_df, recording_path_map, output_root, cache_mgr, logger, env_info)

    # 4. Speaker diarization
    diarizations: Dict[str, Dict[str, Any]] = {}
    if CONFIG["run_diarization"]:
        diarizations = run_speaker_diarization_pipeline(manifest_df, recording_path_map, transcripts, output_root, cache_mgr, logger, env_info)

    # 5. Seven Independent Feature-Family Experiments (fault-isolated)
    exp_dfs: Dict[str, Tuple[str, Any]] = {}
    timings: Dict[str, float] = {}
    exp1_df = None

    if 1 in CONFIG["run_experiments"]:
        t0 = time.time()
        try:
            exp1_df = run_experiment_01_acoustic(manifest_df, recording_path_map, output_root, cache_mgr, logger, dict_reg, env_info)
            exp_dfs["experiment_01_acoustic"] = ("03_Experiment_01_Acoustic", exp1_df)
        except Exception as exc:
            print(f"[ERROR] Experiment 1 failed: {exc}")
            traceback.print_exc()
        timings["experiment_01_acoustic"] = time.time() - t0

    if 2 in CONFIG["run_experiments"]:
        t0 = time.time()
        try:
            df2 = run_experiment_02_linguistic(manifest_df, transcripts, output_root, cache_mgr, logger, dict_reg, env_info)
            exp_dfs["experiment_02_linguistic"] = ("04_Experiment_02_Linguistic", df2)
        except Exception as exc:
            print(f"[ERROR] Experiment 2 failed: {exc}")
            traceback.print_exc()
        timings["experiment_02_linguistic"] = time.time() - t0

    if 3 in CONFIG["run_experiments"]:
        t0 = time.time()
        try:
            df3 = run_experiment_03_semantic(manifest_df, transcripts, output_root, cache_mgr, logger, dict_reg, env_info)
            exp_dfs["experiment_03_semantic"] = ("05_Experiment_03_Semantic", df3)
        except Exception as exc:
            print(f"[ERROR] Experiment 3 failed: {exc}")
            traceback.print_exc()
        timings["experiment_03_semantic"] = time.time() - t0

    if 4 in CONFIG["run_experiments"]:
        t0 = time.time()
        try:
            df4 = run_experiment_04_phonetic(manifest_df, recording_path_map, transcripts, exp1_df, output_root, cache_mgr, logger, dict_reg, env_info)
            exp_dfs["experiment_04_phonetic"] = ("06_Experiment_04_Phonetic", df4)
        except Exception as exc:
            print(f"[ERROR] Experiment 4 failed: {exc}")
            traceback.print_exc()
        timings["experiment_04_phonetic"] = time.time() - t0

    if 5 in CONFIG["run_experiments"]:
        t0 = time.time()
        try:
            df5 = run_experiment_05_disfluency(manifest_df, recording_path_map, transcripts, output_root, cache_mgr, logger, dict_reg)
            exp_dfs["experiment_05_disfluency"] = ("07_Experiment_05_Disfluency", df5)
        except Exception as exc:
            print(f"[ERROR] Experiment 5 failed: {exc}")
            traceback.print_exc()
        timings["experiment_05_disfluency"] = time.time() - t0

    if 6 in CONFIG["run_experiments"]:
        t0 = time.time()
        try:
            df6 = run_experiment_06_paralinguistic(manifest_df, recording_path_map, exp1_df, output_root, cache_mgr, logger, dict_reg, env_info)
            exp_dfs["experiment_06_paralinguistic"] = ("08_Experiment_06_Paralinguistic", df6)
        except Exception as exc:
            print(f"[ERROR] Experiment 6 failed: {exc}")
            traceback.print_exc()
        timings["experiment_06_paralinguistic"] = time.time() - t0

    if 7 in CONFIG["run_experiments"]:
        t0 = time.time()
        try:
            df7 = run_experiment_07_conversational(manifest_df, diarizations, output_root, cache_mgr, logger, dict_reg)
            exp_dfs["experiment_07_conversational"] = ("09_Experiment_07_Conversational", df7)
        except Exception as exc:
            print(f"[ERROR] Experiment 7 failed: {exc}")
            traceback.print_exc()
        timings["experiment_07_conversational"] = time.time() - t0

    # 6. Independent WavLM-base-plus branch
    wavlm_summary: Dict[str, Any] = {}
    if CONFIG["run_wavlm"]:
        t0 = time.time()
        try:
            wavlm_summary = run_wavlm_embedding_extraction(manifest_df, recording_path_map, output_root, cache_mgr, logger, dict_reg, env_info)
        except Exception as exc:
            print(f"[ERROR] WavLM branch failed: {exc}")
            wavlm_summary = {"status": f"failed: {exc}"}
        timings["wavlm_branch"] = time.time() - t0

    # 7. Save Feature Dictionaries & Feature Fusion Registry
    dict_reg.save_all()
    build_feature_fusion_registry(output_root, manifest_df, splits_df, exp_dfs)

    # 8. Quality Control & Final Verification
    qc_summary = {}
    if CONFIG["run_quality_control"]:
        qc_summary = run_quality_control_and_reporting(output_root, exp_dfs, labels_df, timings)

    ver_report = verify_all_saved_outputs(output_root)

    # 9. Final Executive Summary
    n_transcribed = sum(
        1 for t in transcripts.values()
        if str(t.get("status", "")).startswith("completed")
    )
    total_elapsed = time.time() - t_start

    print("\n" + "=" * 80)
    print("FINAL EXECUTION SUMMARY — DEMENTIANET FEATURE EXTRACTION FRAMEWORK")
    print("=" * 80)
    print(f"  Output Directory                : {output_root}")
    print(f"  Total Recordings Discovered     : {len(manifest_df)} ({int(manifest_df['is_valid_audio'].sum())} valid)")
    print(f"  Total Participants Identified   : {manifest_df['participant_id'].nunique()}")
    print(f"  Class Distribution              : Dementia={int((labels_df['label'] == 1).sum())}, NoDementia={int((labels_df['label'] == 0).sum())}")
    print(f"  Successfully Transcribed        : {n_transcribed} / {int(manifest_df['is_valid_audio'].sum())}")
    print(f"  WavLM-base-plus Branch          : {wavlm_summary.get('status', 'skipped')} (dims={wavlm_summary.get('dims', 'N/A')})")
    print("  Per-Experiment Feature Dimensions & Status:")
    for ename, q in qc_summary.items():
        print(
            f"    - {ename:30s}: {q['successfully_extracted_features']:4d} valid / "
            f"{q['total_feature_columns']:4d} total cols | unavailable={q['unavailable_all_nan_features']:3d} | "
            f"time={q['extraction_time_sec']:.1f}s"
        )
    print(f"  Total Storage Size (excl cache) : {ver_report['total_storage_mb']:.2f} MB")
    print(f"  All Saved Files Validated       : {ver_report['all_files_valid']} ({ver_report['validated_files']}/{ver_report['total_output_files_excluding_model_cache']})")
    print(f"  Total Elapsed Runtime           : {total_elapsed:.1f}s")
    print("=" * 80)

    return {
        "output_root": str(output_root),
        "qc_summary": qc_summary,
        "wavlm_summary": wavlm_summary,
        "verification": ver_report,
    }


if __name__ == "__main__":
    main()