# DementiaNet single-recording audio inference adapter
# This module reproduces the feature branches used by the two saved research candidates.
from __future__ import annotations
import hashlib, importlib.util, json, math, os, re, sys, tempfile, warnings, shutil
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd
import joblib

SUPPORTED_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac", ".wma", ".opus"}
MODEL_IDS = [
    "SGD_WavLM_MEAN_ACOUSTIC",
    "LINEARSVC_WAVLM_STD_ACOUSTIC_PARALINGUISTIC",
]
DEFAULT_THRESHOLD = 0.50


def _load_runtime(runtime_path: Path):
    runtime_path = Path(runtime_path)
    if not runtime_path.exists():
        raise FileNotFoundError(f"Feature runtime source not found: {runtime_path}")
    name = "dementianet_feature_runtime"
    spec = importlib.util.spec_from_file_location(name, runtime_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load feature runtime: {runtime_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    # Match the source framework's feature-extraction settings.
    module.CONFIG.update({
        "acoustic_sr": 22050,
        "speech_model_sr": 16000,
        "frame_length_ms": 25.0,
        "hop_length_ms": 10.0,
        "wavlm_model_id": "microsoft/wavlm-base-plus",
        "wavlm_chunk_sec": 30.0,
        "wavlm_stride_sec": 25.0,
        "save_frame_level_h5": False,
        "max_nonlinear_duration_sec": 30.0,
    })
    return module


class DementiaNetAudioInference:
    """CPU-first audio -> research features -> two uncalibrated model candidates."""
    def __init__(self, artifact_root, runtime_path=None, threshold=DEFAULT_THRESHOLD, hf_cache_dir=None):
        self.artifact_root = Path(artifact_root)
        default_runtime = Path(__file__).with_name("dementianet_feature_runtime.py")
        self.runtime_path = Path(runtime_path) if runtime_path else default_runtime
        self.rt = _load_runtime(self.runtime_path)
        self.threshold = float(threshold)
        if not 0.0 < self.threshold < 1.0:
            raise ValueError("threshold must be strictly between 0 and 1")
        self.hf_cache_dir = Path(hf_cache_dir) if hf_cache_dir else self.artifact_root / "model_cache"
        self.hf_cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(self.hf_cache_dir))
        os.environ.setdefault("TRANSFORMERS_CACHE", str(self.hf_cache_dir / "transformers"))
        self.models = self._load_candidates()
        self._torch = None
        self._wavlm_fe = None
        self._wavlm_model = None
        self._smile = None
        self._ser_fe = None
        self._ser_model = None

    def _load_candidates(self):
        loaded = {}
        for model_id in MODEL_IDS:
            model_path = self.artifact_root / model_id / "model_pipeline.joblib"
            if not model_path.exists():
                raise FileNotFoundError(
                    f"Missing model bundle: {model_path}."
                )
            bundle = joblib.load(model_path)
            for required_key in ("pipeline", "feature_columns", "display_name"):
                if required_key not in bundle:
                    raise ValueError(f"{model_id} bundle is missing key: {required_key}")
            loaded[model_id] = bundle
        return loaded

    @staticmethod
    def _sha256(path: Path):
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    def _load_torch(self):
        if self._torch is None:
            import torch
            self._torch = torch
        return self._torch

    def _load_wavlm(self):
        if self._wavlm_model is None:
            self._load_torch()
            from transformers import AutoFeatureExtractor, WavLMModel
            from huggingface_hub import snapshot_download
            from safetensors import safe_open

            model_id = self.rt.CONFIG["wavlm_model_id"]
            wavlm_revision = "98fd61b9c652129c839c0a25a05987d8f59256a4"

            # IMPORTANT: use Colab's local disk for the WavLM checkpoint.
            # The previous Hugging Face cache was stored on Google Drive and a
            # later run received a malformed safetensors header. Google Drive
            # remains the destination for trained models and inference outputs;
            # this large, re-downloadable backbone is staged locally at runtime.
            local_snapshot = self.hf_cache_dir / "wavlm_snapshot_98fd61b"
            required_files = (
                local_snapshot / "config.json",
                local_snapshot / "preprocessor_config.json",
                local_snapshot / "model.safetensors",
            )

            def checkpoint_is_valid():
                if not all(p.is_file() for p in required_files):
                    return False
                weights_path = required_files[2]
                # WavLM-base-plus weights are hundreds of MB; a tiny response
                # page/pointer or truncated download must never reach from_pretrained.
                if weights_path.stat().st_size < 100_000_000:
                    return False
                try:
                    with safe_open(str(weights_path), framework="pt", device="cpu") as sf:
                        keys = list(sf.keys())
                    return len(keys) >= 100
                except Exception:
                    return False

            if not checkpoint_is_valid():
                if local_snapshot.exists():
                    shutil.rmtree(local_snapshot, ignore_errors=True)
                local_snapshot.parent.mkdir(parents=True, exist_ok=True)
                print("[WAVLM CACHE] Downloading pinned WavLM snapshot to the configured model cache...")
                snapshot_download(
                    repo_id=model_id,
                    revision=wavlm_revision,
                    local_dir=str(local_snapshot),
                    allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"],
                    force_download=True,
                )

            if not checkpoint_is_valid():
                raise RuntimeError(
                    "WavLM checkpoint failed integrity validation after a fresh download. "
                    "The model.safetensors file is missing, too small, or has an invalid safetensors header. "
                    "Check network/download completion and rerun this cell."
                )

            weights_size_mb = required_files[2].stat().st_size / (1024 * 1024)
            print(f"[WAVLM CACHE OK] Validated model.safetensors ({weights_size_mb:.1f} MB)")

            # Load only from the validated local snapshot; do not consult the
            # potentially corrupted older Drive Hugging Face cache.
            self._wavlm_fe = AutoFeatureExtractor.from_pretrained(
                str(local_snapshot),
                local_files_only=True,
            )
            self._wavlm_model = WavLMModel.from_pretrained(
                str(local_snapshot),
                use_safetensors=True,
                local_files_only=True,
            )

            self._wavlm_model.to("cpu")
            self._wavlm_model.eval()
            for param in self._wavlm_model.parameters():
                param.requires_grad = False
        return self._wavlm_fe, self._wavlm_model

    def _extract_wavlm(self, audio_path: Path):
        torch = self._load_torch()
        fe, model = self._load_wavlm()
        y16, _ = self.rt.load_standardized_audio(audio_path, 16000)
        chunk_len = int(self.rt.CONFIG["wavlm_chunk_sec"] * 16000)
        stride_len = int(self.rt.CONFIG["wavlm_stride_sec"] * 16000)
        if len(y16) <= chunk_len:
            chunks = [y16]
        else:
            chunks = [y16[s:s + chunk_len] for s in range(0, len(y16), stride_len)
                      if len(y16[s:s + chunk_len]) >= 1600]
        if not chunks:
            raise ValueError("No valid WavLM chunks could be created from this recording.")
        hidden_chunks = []
        for chunk in chunks:
            inputs = fe(chunk, sampling_rate=16000, return_tensors="pt", padding=False)
            with torch.inference_mode():
                outputs = model(**inputs)
            hidden_chunks.append(outputs.last_hidden_state[0].cpu().numpy().astype(np.float32))
        all_hidden = np.vstack(hidden_chunks)
        mean = np.mean(all_hidden, axis=0).astype(np.float32)
        std = np.std(all_hidden, axis=0).astype(np.float32)
        if mean.shape != (768,) or std.shape != (768,) or not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ValueError(f"Unexpected/non-finite WavLM embedding shapes: {mean.shape}, {std.shape}")
        return mean, std

    def _extract_acoustic(self, audio_path: Path):
        y, sr = self.rt.load_standardized_audio(audio_path, int(self.rt.CONFIG["acoustic_sr"]))
        if len(y) / float(sr) < float(self.rt.CONFIG["min_duration_sec"]):
            raise ValueError(f"Audio shorter than {self.rt.CONFIG['min_duration_sec']} seconds.")
        scratch = Path(tempfile.mkdtemp(prefix="dementianet_feature_tmp_"))
        td, _ = self.rt._extract_time_domain(y, sr)
        fd, _, tf, _ = self.rt._extract_frequency_and_tf_domain(y, sr, "single_recording", scratch)
        cep, _ = self.rt._extract_cepstral_domain(y, sr)
        wav, _ = self.rt._extract_wavelet_domain(y, sr)
        mod, _ = self.rt._extract_modulation_domain(y, sr)
        nl, _ = self.rt._extract_nonlinear_domain(y, sr)
        pvq, _ = self.rt._extract_prosodic_voice_quality(y, sr)
        acoustic = {}
        for group in (td, fd, tf, cep, wav, mod, nl, pvq):
            acoustic.update(group)
        if len(acoustic) == 0:
            raise RuntimeError("Acoustic extraction returned no features.")
        return y, sr, acoustic

    def _load_opensmile(self):
        if self._smile is None:
            import opensmile
            self._smile = opensmile.Smile(
                feature_set=opensmile.FeatureSet.eGeMAPSv02,
                feature_level=opensmile.FeatureLevel.Functionals,
            )
        return self._smile

    def _load_ser(self):
        if self._ser_model is None:
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
            model_id = self.rt.CONFIG["ser_model_id"]
            self._ser_fe = AutoFeatureExtractor.from_pretrained(model_id, cache_dir=str(self.hf_cache_dir))
            self._ser_model = AutoModelForAudioClassification.from_pretrained(model_id, cache_dir=str(self.hf_cache_dir))
            self._ser_model.to("cpu")
            self._ser_model.eval()
            for param in self._ser_model.parameters():
                param.requires_grad = False
        return self._ser_fe, self._ser_model

    def _extract_paralinguistic(self, audio_path: Path, acoustic_features: Dict[str, float]):
        torch = self._load_torch()
        y16, sr16 = self.rt.load_standardized_audio(audio_path, 16000)
        feats: Dict[str, float] = {}
        shared_cols = [
            "pvq_f0_mean", "pvq_f0_std", "pvq_f0_cv", "pvq_intensity_mean_db",
            "pvq_intensity_std_db", "pvq_jitter_local", "pvq_shimmer_local",
            "pvq_hnr_db", "pvq_spectral_tilt",
        ]
        for col in shared_cols:
            feats[f"para_ref_exp1_{col}"] = self.rt.safe_float(acoustic_features.get(col, float("nan")))

        quartiles = np.array_split(y16, 4)
        q_rms = [math.sqrt(float(np.mean(q ** 2)) + 1e-12) if q.size else float("nan") for q in quartiles]
        q_db = [20.0 * math.log10(r + 1e-12) if math.isfinite(r) else float("nan") for r in q_rms]
        feats["para_pros_intensity_quartile_std_db"] = self.rt.safe_float(np.nanstd(q_db))
        feats["para_pros_intensity_dynamic_range_db"] = self.rt.safe_float(np.nanmax(q_db) - np.nanmin(q_db))
        feats["para_pros_intensity_slope_db"] = self.rt.safe_float(np.polyfit([0, 1, 2, 3], q_db, 1)[0])

        f0_slope = f0_inflect = f0_rise = float("nan")
        try:
            import parselmouth
            snd = parselmouth.Sound(y16.astype(np.float64), sampling_frequency=float(sr16))
            pitch = snd.to_pitch(time_step=0.02, pitch_floor=75.0, pitch_ceiling=500.0)
            f0_arr = pitch.selected_array["frequency"]
            valid_idx = np.where(f0_arr > 0)[0]
            if valid_idx.size >= 5:
                f0_v = f0_arr[valid_idx]
                t_v = valid_idx * 0.02
                f0_slope = self.rt.safe_float(np.polyfit(t_v, f0_v, 1)[0])
                df0 = np.diff(f0_v)
                f0_rise = self.rt.safe_float(np.mean(df0 > 0))
                sign_changes = int(np.sum(np.diff(np.sign(df0)) != 0))
                f0_inflect = self.rt.safe_float(sign_changes / max(len(f0_v) * 0.02, 0.1))
        except Exception:
            pass
        feats["para_pros_f0_contour_slope_hz_s"] = f0_slope
        feats["para_pros_f0_rising_ratio"] = f0_rise
        feats["para_pros_f0_inflection_rate"] = f0_inflect

        int_std = self.rt.safe_float(acoustic_features.get("pvq_intensity_std_db", np.std(q_db)))
        f0_cv = self.rt.safe_float(acoustic_features.get("pvq_f0_cv"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            feats["para_pros_vocal_arousal_proxy"] = self.rt.safe_float(np.nanmean([int_std, feats["para_pros_intensity_dynamic_range_db"]]))
        feats["para_pros_vocal_expressiveness_proxy"] = self.rt.safe_float(
            (f0_cv * int_std) if (math.isfinite(f0_cv) and math.isfinite(int_std)) else float("nan")
        )

        smile = self._load_opensmile()
        eg_df = smile.process_signal(y16, sr16)
        for col in eg_df.columns:
            clean_col = "para_egemaps_" + re.sub(r"[^A-Za-z0-9_]+", "_", str(col)).strip("_")
            feats[clean_col] = self.rt.safe_float(eg_df[col].iloc[0])

        ser_fe, ser_model = self._load_ser()
        max_samples = 16000 * 20
        ser_segment = y16[:max_samples]
        inputs = ser_fe(ser_segment, sampling_rate=16000, return_tensors="pt", padding=True)
        with torch.inference_mode():
            out = ser_model(**inputs, output_hidden_states=True)
            probs = torch.softmax(out.logits[0], dim=-1).cpu().numpy()
        id2label = ser_model.config.id2label
        for class_index, probability in enumerate(probs):
            class_name = str(id2label.get(class_index, class_index)).lower()
            feats[f"para_ser_est_prob_{class_name}"] = self.rt.safe_float(probability)
        return feats

    def extract_features(self, audio_path):
        audio_path = Path(audio_path)
        if not audio_path.exists() or not audio_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        if audio_path.suffix.lower() not in SUPPORTED_AUDIO_EXTS:
            raise ValueError(f"Unsupported audio extension: {audio_path.suffix}")
        acoustic_y, acoustic_sr, acoustic_raw = self._extract_acoustic(audio_path)
        mean, std = self._extract_wavlm(audio_path)
        para_raw = self._extract_paralinguistic(audio_path, acoustic_raw)

        values: Dict[str, float] = {}
        values.update({f"acoustic__{k}": self.rt.safe_float(v) for k, v in acoustic_raw.items()})
        values.update({f"paralinguistic__{k}": self.rt.safe_float(v) for k, v in para_raw.items()})
        values.update({f"wavlm_mean__{i:04d}": float(v) for i, v in enumerate(mean)})
        values.update({f"wavlm_std__{i:04d}": float(v) for i, v in enumerate(std)})
        metadata = {
            "file_name": audio_path.name,
            "recording_id": audio_path.stem,
            "sha256": self._sha256(audio_path),
            "file_size_bytes": int(audio_path.stat().st_size),
            "duration_seconds": float(len(acoustic_y) / acoustic_sr),
            "acoustic_sampling_rate_hz": int(acoustic_sr),
            "speech_model_sampling_rate_hz": 16000,
            "acoustic_feature_count": int(len(acoustic_raw)),
            "paralinguistic_feature_count_including_reference_copies": int(len(para_raw)),
            "wavlm_mean_dimensions": 768,
            "wavlm_std_dimensions": 768,
        }
        if not values:
            raise RuntimeError("No model features were generated.")
        return values, metadata

    def predict_features(self, feature_values: Dict[str, float], metadata: Optional[Dict[str, Any]] = None):
        outputs = {}
        for model_id, bundle in self.models.items():
            columns = list(bundle["feature_columns"])
            missing = [col for col in columns if col not in feature_values]
            if missing:
                raise ValueError(
                    f"{model_id}: feature extractor/schema mismatch. Missing {len(missing)} trained features. "
                    f"Examples: {missing[:15]}"
                )
            X = pd.DataFrame([[feature_values[c] for c in columns]], columns=columns)
            X = X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            if X.isna().all(axis=1).iloc[0]:
                raise ValueError(f"{model_id}: every required feature is missing/invalid.")
            score = float(np.asarray(bundle["pipeline"].decision_function(X)).reshape(-1)[0])
            predicted = int(np.asarray(bundle["pipeline"].predict(X)).reshape(-1)[0])
            class_mapping = bundle.get("class_mapping", {"0": "No Dementia", "1": "Dementia"})
            predicted_name = class_mapping.get(str(predicted), str(predicted))
            outputs[model_id] = {
                "model": bundle.get("display_name", model_id),
                "model_id": model_id,
                "required_feature_count": len(columns),
                "missing_feature_names": [],
                "feature_values_missing_for_this_recording": int(X.isna().sum(axis=1).iloc[0]),
                "decision_score": score,
                "uncalibrated": True,
                "predicted_class": predicted,
                "predicted_class_name": predicted_name,
                "output_type": "experimental_model_classification",
                "clinical_diagnosis": False,
            }
        classes = [v["predicted_class"] for v in outputs.values()]
        return {
            "status": "completed",
            "models": outputs,
            "candidate_models_disagree": bool(len(set(classes)) > 1),
            "absolute_estimate_difference": None,
            "threshold_policy": "Uses each saved estimator's native predict() decision; no probability calibration supplied.",
            "interpretation": "Experimental model classifications only. Decision scores are not probabilities. Not a clinical diagnosis.",
            "clinical_diagnosis": False,
            "metadata": metadata or {},
        }

    def predict_audio(self, audio_path, include_features=False):
        feature_values, metadata = self.extract_features(audio_path)
        result = self.predict_features(feature_values, metadata=metadata)
        if include_features:
            result["feature_values"] = feature_values
        return result
