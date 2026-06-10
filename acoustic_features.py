"""
acoustic_features.py
====================
Converts 4-channel eigenmike recordings into 9-band equirectangular acoustic
images using UpLAM, loading ONLY the audio slice required for a single video frame.

Alignment maths
---------------
get_visibility_matrix uses T_sti = 10 ms, T_stationarity = 10 * T_sti = 100 ms.
    N_stft           = FS * T_sti          = 24000 * 0.01  = 240 samples/STI frame
    N_blk            = T_stationarity/T_sti = 100ms / 10ms  = 10 STI frames / vis frame
    SAMPLES_PER_FRAME= N_blk * N_stft      = 10    * 240   = 2400 samples / vis frame
    vis frame rate   = FS / SAMPLES_PER_FRAME               = 10 vis frames / second

The video is also at 10 fps (INFERENCE_HZ = 10), so video frame index fi maps
exactly to audio byte-offset  fi * 2400 * sizeof(float32).  One soundfile.read()
call fetches that slice; everything else is unchanged.

Usage (from the main training script)
--------------------------------------
    from acoustic_features import AcousticFeatureExtractor, wav_path_from_seq_dir
    ACOUSTIC = AcousticFeatureExtractor("checkpoints/UpLAM.pth", device=DEVICE)
"""

import os
from collections import OrderedDict

import numpy as np
import torch
import soundfile as sf
from scipy.signal import windows
from scipy.spatial import cKDTree

# ── Import from companion LAM script (save Document-2 as lam_model.py) ────────
from lam_model import (
    UpLAM,
    get_field,
    cart2eq,
    wrapped_rad2deg,
    get_visibility_matrix,
    _UPLAM_MIC_INDICES_,
    load_checkpoint,
)

# ── Constants (must stay in sync with main training script) ───────────────────
IMG_W              = 360
IMG_H              = 180
NUM_ACOUSTIC_BANDS = 9       # UpLAM num_bands=9 → 9 output spatial maps
FS                 = 24000   # expected sample rate of all WAV files

# ── Derived timing constants ──────────────────────────────────────────────────
# These mirror the defaults inside get_visibility_matrix / form_visibility.
# If you ever change T_sti there, change it here too.
T_STI_S            = 10e-3                              # 10 ms per STI frame
N_STFT             = int(FS * T_STI_S)              # 240 samples per STI frame
N_BLK              = 10                             # STI frames per visibility frame
SAMPLES_PER_FRAME  = N_BLK * N_STFT                # 2400 samples per video/vis frame

# ── Pre-compute sphere → equirectangular nearest-neighbour mapping ─────────────
# Done once at import time; applying it later is a single fancy-index op.
_R_field               = get_field()                      # (3, N_px)
_, _R_el_rad, _R_az_rad = cart2eq(*_R_field)
_R_el_deg, _R_az_deg   = wrapped_rad2deg(_R_el_rad, _R_az_rad)

_sphere_pts = np.column_stack([_R_az_deg, _R_el_deg])    # (N_px, 2)

# Equirectangular grid:  az -180→+180 left→right,  el +90→-90 top→bottom
_az_lin = np.linspace(-180,  180, IMG_W)
_el_lin = np.linspace(  90,  -90, IMG_H)
_AZ, _EL = np.meshgrid(_az_lin, _el_lin)
_grid_pts  = np.column_stack([_AZ.ravel(), _EL.ravel()])  # (IMG_H*IMG_W, 2)

_kd_tree   = cKDTree(_sphere_pts)
_, _NN_IDX = _kd_tree.query(_grid_pts)   # (IMG_H*IMG_W,) — computed once
# ──────────────────────────────────────────────────────────────────────────────


def _latent_to_equirect_single(latent_np: np.ndarray) -> np.ndarray:
    """
    Project a single UpLAM frame's spatial activations to an equirectangular image.

    Parameters
    ----------
    latent_np : np.ndarray, shape (n_bands, N_px)

    Returns
    -------
    np.ndarray, shape (n_bands, IMG_H, IMG_W), float32, values in [0, 1]

    The horizontal flip corrects the mirror between the acoustic field
    and the camera's azimuth convention.
    """
    n_bands, N_px = latent_np.shape
    out = np.zeros((n_bands, IMG_H, IMG_W), dtype=np.float32)
    
    # 1. Scatter to 2D grid
    for b in range(n_bands):
        band = latent_np[b]                               # (N_px,)
        img  = band[_NN_IDX].reshape(IMG_H, IMG_W)       # scatter to 2-D
        out[b] = img[:, ::-1]                            # horizontal flip
        
    # 2. Global Normalization (Preserves relative inter-band energy)
    global_max = out.max()
    if global_max > 1e-10:
        out /= global_max
        
    return out


# ── WAV path helper ────────────────────────────────────────────────────────────

def wav_path_from_seq_dir(seq_dir: str, frames_base: str, mic_base: str) -> str:
    """
    Derives the WAV path from the frame directory.

    Example
    -------
    seq_dir     = /STARSS23/frames_dev/dev-test-sony/fold4_room23_mix001
    frames_base = /STARSS23/frames_dev
    mic_base    = /STARSS23/mic_dev
    returns       /STARSS23/mic_dev/dev-test-sony/fold4_room23_mix001.wav
    """
    rel   = os.path.relpath(seq_dir, frames_base)
    parts = rel.split(os.sep)

    # Support both:
    # 1. Standard DCASE 2026 layout:
    #    frames_dev/dev-test-sony/fold4_room23_mix001
    # 2. Existing AV-SELD extracted layout:
    #    frames_dev/dev-test-sony/3/fold4_room23_mix001.mp4
    if len(parts) >= 3 and parts[1].isdigit():
        split_name = parts[0]
        seq_name = os.path.splitext(parts[2])[0]
    else:
        split_name = os.path.dirname(rel)
        seq_name = os.path.splitext(os.path.basename(rel))[0]

    return os.path.join(mic_base, split_name, seq_name + ".wav")


def _cast_module_precision(
    module: torch.nn.Module,
    float_dtype: torch.dtype,
    complex_dtype: torch.dtype,
):
    """
    Cast module parameters/buffers without destroying complex-valued tensors.
    """
    for param in module.parameters():
        if param.data.is_complex():
            param.data = param.data.to(dtype=complex_dtype)
        elif param.data.is_floating_point():
            param.data = param.data.to(dtype=float_dtype)

    for submodule in module.modules():
        for name, buf in submodule.named_buffers(recurse=False):
            if buf is None:
                continue
            if buf.is_complex():
                setattr(submodule, name, buf.to(dtype=complex_dtype))
            elif buf.is_floating_point():
                setattr(submodule, name, buf.to(dtype=float_dtype))


# ── Main extractor class ───────────────────────────────────────────────────────

class AcousticFeatureExtractor:
    """
    Lazily extracts 9-band equirectangular acoustic images one video frame at
    a time.  For each call to get_frame_bands():

      1. soundfile.read() seeks to the exact byte offset for that frame and
         reads SAMPLES_PER_FRAME (2400) samples — no full-file load.
      2. get_visibility_matrix() computes 1 visibility matrix from that slice.
      3. UpLAM runs on the single-frame batch.
      4. The result is projected to equirectangular and returned as a tensor.

    A small LRU result-cache keyed by (wav_path, frame_idx) avoids repeating
    the UpLAM call when a specific worker requests the same frame twice
    (e.g. repeated access via dataset repeats or intra-batch augmentations).
    
    NOTE: Because DataLoader workers operate in isolated memory spaces, 
    this cache is local to each worker, not shared across num_workers.

    Parameters
    ----------
    uplam_checkpoint : str
        Path to the UpLAM .pth file.
    device : torch.device
    num_bands : int
        Must match the UpLAM model's num_bands (default 9).
    result_cache_size : int
        How many (wav, frame) results to keep in RAM.  Each entry is
        ~9 * 180 * 360 * 4 bytes ≈ 2.3 MB, so 128 entries ≈ 300 MB per worker.
    """

    def __init__(
        self,
        uplam_checkpoint: str = "checkpoints/UpLAM.pth",
        device: torch.device  = torch.device("cpu"),
        num_bands: int        = NUM_ACOUSTIC_BANDS,
        result_cache_size: int = 128,
        fast_precision: bool | None = None,
    ):
        self.device            = device
        self.num_bands         = num_bands
        self.result_cache_size = result_cache_size
        self.fast_precision    = device.type == "cuda" if fast_precision is None else bool(fast_precision)
        self.real_dtype        = torch.float32 if self.fast_precision else torch.float64
        self.complex_dtype     = torch.complex64 if self.fast_precision else torch.complex128
        self.numpy_dtype       = np.float32 if self.fast_precision else np.float64

        # LRU result cache:  (wav_path, frame_idx) -> torch.Tensor (9, H, W)
        self._result_cache: "OrderedDict" = OrderedDict()

        # Per-file metadata cache: wav_path -> total_frames (int)
        # Avoids re-opening the file just to check its length.
        self._file_meta: dict = {}
        self._nn_idx_cache: dict[str, torch.Tensor] = {}
        self._window_cache: dict[str, torch.Tensor] = {}

        freq_centers = np.linspace(1500, 4500, self.num_bands + 1)
        self._band_freqs = ((freq_centers[:-1] + freq_centers[1:]) * 0.5).tolist()
        self._band_bin_ranges = [
            (
                int((fc - 25.0) * N_STFT / FS),
                int((fc + 25.0) * N_STFT / FS),
            )
            for fc in self._band_freqs
        ]
        self._window_np = windows.tukey(M=N_STFT, alpha=1.0, sym=True).astype(self.numpy_dtype)

        # Build UpLAM
        self.model = UpLAM(num_bands=num_bands).to(device)
        if os.path.exists(uplam_checkpoint):
            state = load_checkpoint(uplam_checkpoint, device)
            self.model.load_state_dict(state)
            print(f"[Acoustic] UpLAM loaded from {uplam_checkpoint}")
        else:
            print(
                f"[Acoustic] WARNING: checkpoint not found at '{uplam_checkpoint}'. "
                "Acoustic channels will be noise."
            )
        _cast_module_precision(self.model, self.real_dtype, self.complex_dtype)
        self.model.eval()
        print(
            f"[Acoustic] UpLAM precision mode: "
            f"{'fast float32/complex64' if self.fast_precision else 'full float64/complex128'}"
        )

    # ------------------------------------------------------------------
    def _device_key(self, device: torch.device) -> str:
        if device.type == "cuda":
            idx = torch.cuda.current_device() if device.index is None else device.index
            return f"cuda:{idx}"
        return device.type

    # ------------------------------------------------------------------
    def _window_tensor(self, device: torch.device) -> torch.Tensor:
        key = self._device_key(device)
        if key not in self._window_cache:
            self._window_cache[key] = torch.from_numpy(self._window_np).to(device=device)
        return self._window_cache[key]

    # ------------------------------------------------------------------
    def _nn_idx_tensor(self, device: torch.device) -> torch.Tensor:
        key = self._device_key(device)
        if key not in self._nn_idx_cache:
            self._nn_idx_cache[key] = torch.from_numpy(_NN_IDX.astype(np.int64)).to(device=device)
        return self._nn_idx_cache[key]

    # ------------------------------------------------------------------
    def _total_frames(self, wav_path: str) -> int:
        """Return the number of video-aligned frames available in this WAV."""
        if wav_path not in self._file_meta:
            info = sf.info(wav_path)
            # soundfile reports sample rate; verify alignment
            if info.samplerate != FS:
                print(
                    f"[Acoustic] WARNING: {os.path.basename(wav_path)} is "
                    f"{info.samplerate} Hz, expected {FS} Hz. "
                    "Frame alignment may be off."
                )
            self._file_meta[wav_path] = info.frames // SAMPLES_PER_FRAME
        return self._file_meta[wav_path]

    # ------------------------------------------------------------------
    def _read_audio_slice(self, wav_path: str, frame_idx: int) -> np.ndarray:
        start = int(frame_idx) * SAMPLES_PER_FRAME
        audio_slice, _ = sf.read(
            wav_path,
            start      = start,
            frames     = SAMPLES_PER_FRAME,
            always_2d  = True,
            dtype      = "float32",
            fill_value = 0.0,
        )

        if audio_slice.shape[1] > len(_UPLAM_MIC_INDICES_):
            audio_slice = audio_slice[:, _UPLAM_MIC_INDICES_]

        if audio_slice.shape[1] < len(_UPLAM_MIC_INDICES_):
            padded = np.zeros((SAMPLES_PER_FRAME, len(_UPLAM_MIC_INDICES_)), dtype=np.float32)
            padded[:, :audio_slice.shape[1]] = audio_slice
            audio_slice = padded

        return audio_slice.astype(self.numpy_dtype, copy=False)

    # ------------------------------------------------------------------
    def _compute_batch_device(self, audio_batch_np: np.ndarray) -> torch.Tensor:
        """
        Batched GPU/CPU pipeline:
          audio slices -> visibility matrices -> UpLAM -> equirect tensors.

        Parameters
        ----------
        audio_batch_np : np.ndarray
            Shape (B, SAMPLES_PER_FRAME, 4), float32/float64 depending on precision mode.

        Returns
        -------
        torch.Tensor
            Shape (B, num_bands, IMG_H, IMG_W), float32 on self.device.
        """
        if audio_batch_np.size == 0:
            return torch.empty(0, self.num_bands, IMG_H, IMG_W, device=self.device, dtype=torch.float32)

        audio = torch.from_numpy(audio_batch_np).to(device=self.device, dtype=self.real_dtype)
        batch_size, _, n_channels = audio.shape

        if n_channels != len(_UPLAM_MIC_INDICES_):
            raise ValueError(
                f"Expected {len(_UPLAM_MIC_INDICES_)} acoustic channels after selection, got {n_channels}."
            )

        stf_data = audio.view(batch_size, N_BLK, N_STFT, n_channels)
        window = self._window_tensor(self.device).view(1, 1, N_STFT, 1)
        stft = torch.fft.fft(stf_data * window, dim=2)

        band_specs = []
        for idx_start, idx_end in self._band_bin_ranges:
            band_specs.append(stft[:, :, idx_start:idx_end + 1, :].sum(dim=2))
        spec = torch.stack(band_specs, dim=1)  # (B, F, N_BLK, 4)

        vis = torch.einsum("bftc,bftd->bfcd", spec.conj(), spec)
        eigvals, eigvecs = torch.linalg.eigh(vis)
        maxv = eigvals.amax(dim=-1, keepdim=True)
        eigvals_norm = torch.where(
            maxv > 0,
            torch.clamp(eigvals / maxv, min=0.0),
            torch.zeros_like(eigvals),
        )
        vis_norm = eigvecs @ torch.diag_embed(eigvals_norm).to(eigvecs.dtype) @ eigvecs.conj().transpose(-2, -1)

        with torch.no_grad():
            _, latent = self.model(vis_norm)

        nn_idx = self._nn_idx_tensor(self.device)
        equirect = latent.index_select(dim=2, index=nn_idx).reshape(batch_size, self.num_bands, IMG_H, IMG_W)
        equirect = torch.flip(equirect, dims=[-1])

        global_max = equirect.amax(dim=(1, 2, 3), keepdim=True)
        equirect = torch.where(global_max > 1e-10, equirect / global_max, torch.zeros_like(equirect))
        return equirect.float()

    # ------------------------------------------------------------------
    def get_frame_bands_batch(
        self,
        wav_paths: list[str],
        frame_indices: list[int],
        output_device: torch.device | None = None,
    ) -> list[torch.Tensor]:
        """
        Return a list of (num_bands, IMG_H, IMG_W) tensors for the given frames.
        Computation is batched on `self.device`; cached outputs are stored on CPU.
        """
        if len(wav_paths) != len(frame_indices):
            raise ValueError("wav_paths and frame_indices must have the same length.")

        output_device = output_device or torch.device("cpu")
        outputs: list[torch.Tensor | None] = [None] * len(wav_paths)
        batch_audio = []
        batch_slots = []
        batch_keys = []

        zero_template = torch.zeros(self.num_bands, IMG_H, IMG_W, dtype=torch.float32)

        for i, (wav_path, frame_idx) in enumerate(zip(wav_paths, frame_indices)):
            cache_key = (wav_path, int(frame_idx))

            if cache_key in self._result_cache:
                tensor = self._result_cache.pop(cache_key)
                self._result_cache[cache_key] = tensor
                outputs[i] = tensor.to(output_device, non_blocking=True)
                continue

            if not os.path.isfile(wav_path):
                if wav_path not in self._file_meta:
                    print(f"[Acoustic] WARNING: WAV not found -> zeros ({wav_path})")
                    self._file_meta[wav_path] = 0
                outputs[i] = zero_template.to(output_device)
                continue

            total = self._total_frames(wav_path)
            if total == 0 or int(frame_idx) >= total:
                outputs[i] = zero_template.to(output_device)
                continue

            batch_audio.append(self._read_audio_slice(wav_path, frame_idx))
            batch_slots.append(i)
            batch_keys.append(cache_key)

        if batch_audio:
            computed_device = self._compute_batch_device(np.stack(batch_audio, axis=0))
            computed_cpu = computed_device.cpu()

            for local_idx, slot in enumerate(batch_slots):
                cpu_tensor = computed_cpu[local_idx].contiguous()
                self._result_cache[batch_keys[local_idx]] = cpu_tensor
                if len(self._result_cache) > self.result_cache_size:
                    self._result_cache.popitem(last=False)

                outputs[slot] = (
                    computed_device[local_idx]
                    if output_device.type == self.device.type and output_device.index == self.device.index
                    else cpu_tensor.to(output_device, non_blocking=True)
                )

        return [tensor if tensor is not None else zero_template.to(output_device) for tensor in outputs]

    # ------------------------------------------------------------------
    def get_frame_bands(
        self,
        wav_path: str,
        frame_idx: int,
        output_device: torch.device | None = None,
    ) -> torch.Tensor:
        return self.get_frame_bands_batch([wav_path], [frame_idx], output_device=output_device)[0]

    # ------------------------------------------------------------------
    def clear_cache(self):
        """Free result cache (call between train/val if RAM is tight)."""
        self._result_cache.clear()
