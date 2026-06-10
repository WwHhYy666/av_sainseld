import os
from collections import OrderedDict

import numpy as np
import soundfile as sf
import torch
import torchaudio
import torchaudio.functional as AF

from acoustic_features import FS, SAMPLES_PER_FRAME


def get_speech_prior_embedding_dim(bundle_name: str = "WAVLM_BASE_PLUS") -> int:
    bundle = getattr(torchaudio.pipelines, bundle_name)
    params = getattr(bundle, "_params", {})
    return int(params.get("encoder_embed_dim", 768))


class SpeechPriorExtractor:
    """
    Frozen WavLM feature extractor for frame-centered audio priors.

    Each video frame gets one clip-level embedding pooled from a short waveform
    window around that frame. The trainable mapping into challenge classes lives
    inside EnergyInstanceModel, so this module stays frozen and cacheable.
    """

    def __init__(
        self,
        bundle_name: str = "WAVLM_BASE_PLUS",
        device: torch.device = torch.device("cpu"),
        context_sec: float = 1.0,
        cache_size: int = 512,
        use_amp: bool = True,
    ):
        self.bundle_name = str(bundle_name)
        self.bundle = getattr(torchaudio.pipelines, self.bundle_name)
        self.sample_rate = int(self.bundle.sample_rate)
        self.embedding_dim = get_speech_prior_embedding_dim(self.bundle_name)
        self.device = device
        self.context_sec = float(max(context_sec, 0.1))
        self.context_samples_src = int(round(self.context_sec * FS))
        self.context_samples_dst = int(round(self.context_sec * self.sample_rate))
        self.cache_size = int(max(cache_size, 0))
        self.use_amp = bool(use_amp and device.type == "cuda")
        self._cache: "OrderedDict[tuple, torch.Tensor]" = OrderedDict()

        self.model = self.bundle.get_model().to(device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

        print(
            f"[SpeechPrior] {self.bundle_name} loaded | sr={self.sample_rate} | "
            f"dim={self.embedding_dim} | context={self.context_sec:.2f}s | "
            f"device={self.device}"
        )

    def clear_cache(self):
        self._cache.clear()

    def _cache_get(self, key):
        if self.cache_size <= 0:
            return None
        value = self._cache.get(key)
        if value is None:
            return None
        self._cache.pop(key)
        self._cache[key] = value
        return value

    def _cache_put(self, key, value: torch.Tensor):
        if self.cache_size <= 0:
            return
        self._cache[key] = value.detach().cpu().contiguous()
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    def _read_clip(self, wav_path: str, frame_idx: int) -> torch.Tensor:
        center = int(frame_idx) * SAMPLES_PER_FRAME + SAMPLES_PER_FRAME // 2
        start = center - self.context_samples_src // 2
        pad_left = max(0, -start)
        start = max(0, start)
        frames = max(1, self.context_samples_src - pad_left)

        if not os.path.isfile(wav_path):
            return torch.zeros(self.context_samples_dst, dtype=torch.float32)

        audio, sr = sf.read(
            wav_path,
            start=start,
            frames=frames,
            always_2d=True,
            dtype="float32",
            fill_value=0.0,
        )
        if audio.size == 0:
            audio = np.zeros((0, 1), dtype=np.float32)
        mono = torch.from_numpy(audio.mean(axis=1).astype(np.float32, copy=False))

        if pad_left > 0:
            mono = torch.cat([torch.zeros(pad_left, dtype=torch.float32), mono], dim=0)
        if mono.numel() < self.context_samples_src:
            mono = torch.cat(
                [
                    mono,
                    torch.zeros(self.context_samples_src - mono.numel(), dtype=torch.float32),
                ],
                dim=0,
            )
        elif mono.numel() > self.context_samples_src:
            mono = mono[: self.context_samples_src]

        if int(sr) != self.sample_rate:
            mono = AF.resample(mono, int(sr), self.sample_rate)
        if mono.numel() < self.context_samples_dst:
            mono = torch.cat(
                [
                    mono,
                    torch.zeros(self.context_samples_dst - mono.numel(), dtype=torch.float32),
                ],
                dim=0,
            )
        elif mono.numel() > self.context_samples_dst:
            mono = mono[: self.context_samples_dst]
        return mono.float()

    @torch.no_grad()
    def get_frame_embeddings_batch(
        self,
        wav_paths: list[str],
        frame_indices: list[int],
        output_device: torch.device | None = None,
    ) -> torch.Tensor:
        if len(wav_paths) != len(frame_indices):
            raise ValueError("wav_paths and frame_indices must have the same length.")

        output_device = output_device or torch.device("cpu")
        outputs: list[torch.Tensor | None] = [None] * len(wav_paths)
        batch_waveforms = []
        batch_slots = []
        batch_keys = []

        for idx, (wav_path, frame_idx) in enumerate(zip(wav_paths, frame_indices)):
            key = (os.path.abspath(wav_path), int(frame_idx), self.context_samples_dst)
            cached = self._cache_get(key)
            if cached is not None:
                outputs[idx] = cached.to(output_device, non_blocking=True)
                continue
            batch_waveforms.append(self._read_clip(wav_path, int(frame_idx)))
            batch_slots.append(idx)
            batch_keys.append(key)

        if batch_waveforms:
            waveforms = torch.stack(batch_waveforms, dim=0).to(self.device)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                features, valid_lengths = self.model.extract_features(
                    waveforms,
                    lengths=None,
                    num_layers=None,
                )
                last = features[-1].float()
                pooled = []
                valid_iter = valid_lengths if valid_lengths is not None else [None] * last.shape[0]
                for row, valid in zip(last, valid_iter):
                    n_valid = int(valid.item()) if valid is not None else row.shape[0]
                    pooled.append(row[: max(n_valid, 1)].mean(dim=0))
                embeddings = torch.stack(pooled, dim=0)
                embeddings = torch.nn.functional.layer_norm(
                    embeddings,
                    (embeddings.shape[-1],),
                )

            embeddings_cpu = embeddings.detach().cpu()
            for local_idx, slot in enumerate(batch_slots):
                emb_cpu = embeddings_cpu[local_idx].contiguous()
                self._cache_put(batch_keys[local_idx], emb_cpu)
                outputs[slot] = (
                    embeddings[local_idx].to(output_device, non_blocking=True)
                    if output_device.type == self.device.type
                    else emb_cpu.to(output_device, non_blocking=True)
                )

        zero = torch.zeros(self.embedding_dim, dtype=torch.float32, device=output_device)
        ready = [item if item is not None else zero for item in outputs]
        return torch.stack(ready, dim=0)
