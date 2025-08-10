#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Optimized Audio Processor with Latent Impact Weighting
Uses pre-analyzed latent dimension weights to focus on visually impactful dimensions
"""

import jack
import librosa
import numpy as np
import socket
import os

# Load optimized weights if available - prioritize anti-spatial weights
ANTI_SPATIAL_WEIGHTS_PATH = "./latent_analysis/anti_spatial_weights.npy"
WEIGHTS_PATH = "./latent_analysis/audio_mapping_weights.npy"

if os.path.exists(ANTI_SPATIAL_WEIGHTS_PATH):
    latent_weights = np.load(ANTI_SPATIAL_WEIGHTS_PATH)
    print(f"🎨 Loaded ANTI-SPATIAL weights from {ANTI_SPATIAL_WEIGHTS_PATH}")
    print(f"   These prioritize stylistic changes over spatial movement!")
    print(f"   Top weighted dimensions: {np.argsort(latent_weights)[-10:][::-1]}")
elif os.path.exists(WEIGHTS_PATH):
    latent_weights = np.load(WEIGHTS_PATH)
    print(f"✅ Loaded standard latent weights from {WEIGHTS_PATH}")
    print(f"   Top weighted dimensions: {np.argsort(latent_weights)[-10:][::-1]}")
else:
    latent_weights = np.ones(512)  # Default: equal weights
    print("⚠️ No optimized weights found, using equal weighting")
    print("   Run latent_analysis.py to generate anti-spatial weights!")

buf = np.zeros(0, np.float32)

HOST, PORT = "localhost", 65431
GAIN = 5e-2
SILENCE = 1e-4

# ---------- JACK ----------
client = jack.Client("Audio2Latent_Optimized")
in_l = client.inports.register("in_l")
in_r = client.inports.register("in_r")

# ---------- TCP ----------
tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
tcp.connect((HOST, PORT))
print("✅ Conectado a", (HOST, PORT))

BOOST = 50
SMOOTH = 0.8
prev_z = np.zeros(512, np.float32)

BLOCK = 2048
BANDS = 8
n_fft = BLOCK
ATTACK  = 1 - np.exp(-1/40)
RELEASE = 1 - np.exp(-1/2000)
GAIN_BAND = 0.07
GAIN_WALK = 0.001
ROLL_STEPS = 300

# Frequency-specific effect configuration
FREQUENCY_MAPPING_MODE = "artistic"  # Options: "artistic", "natural", "experimental"

# Effect intensity per frequency range (0.0 to 2.0)
BASS_INTENSITY = 0.6      # How much bass affects the image
MID_INTENSITY = 1.2       # How much mids affect the image  
TREBLE_INTENSITY = 1.5    # How much treble affects the image

# Cross-frequency bleeding (0.0 to 1.0) - how much frequencies affect other ranges
FREQUENCY_ISOLATION = 0.8  # Higher = more isolated frequency effects

mel_fb = librosa.filters.mel(
    sr=client.samplerate,
    n_fft=n_fft,
    n_mels=BANDS,
    fmin=40,
    fmax=16000).astype(np.float32)

env = np.zeros(BANDS, np.float32)

# Create frequency-specific weighted matrix
# Different frequency bands will affect different types of latent dimensions
R = np.random.randn(BANDS, 512).astype(np.float32)
R /= np.linalg.norm(R, axis=1, keepdims=True)

# Apply impact-based weighting to the random matrix
R *= latent_weights[np.newaxis, :]  # Broadcast weights across bands

# Frequency-specific customization
# Define dimension ranges for different effects
LOW_FREQ_DIMS = slice(0, 128)      # Dimensions 0-127: Global structure, composition
MID_FREQ_DIMS = slice(128, 384)    # Dimensions 128-383: Colors, textures, style
HIGH_FREQ_DIMS = slice(384, 512)   # Dimensions 384-511: Fine details, edges, noise

# Frequency band indices (from low to high frequency)
# mel_fb creates 8 bands from 40Hz to 16kHz
LOW_BANDS = [0, 1, 2]      # Lowest 3 frequency bands (bass)
MID_BANDS = [3, 4, 5]      # Middle 3 frequency bands (mids) 
HIGH_BANDS = [6, 7]        # Highest 2 frequency bands (treble)
print("🎛️ Configuring frequency-specific latent mapping:")
print(f"   Mode: {FREQUENCY_MAPPING_MODE}")
print(f"   Low frequencies (bass): affect global structure (dims {LOW_FREQ_DIMS.start}-{LOW_FREQ_DIMS.stop-1}) - intensity {BASS_INTENSITY}")
print(f"   Mid frequencies: affect colors/style (dims {MID_FREQ_DIMS.start}-{MID_FREQ_DIMS.stop-1}) - intensity {MID_INTENSITY}")
print(f"   High frequencies (treble): affect fine details (dims {HIGH_FREQ_DIMS.start}-{HIGH_FREQ_DIMS.stop-1}) - intensity {TREBLE_INTENSITY}")

# Define frequency mapping strategies
def apply_frequency_mapping(R, mode="artistic"):
    """Apply different frequency-to-dimension mapping strategies"""
    
    if mode == "artistic":
        # Artistic mode: Clear separation, visually pleasing
        bass_weights =   [0.8, 0.2, 0.1]  # [global, color, detail]
        mid_weights =    [0.1, 1.5, 0.6]  # Focus on colors/style
        treble_weights = [0.05, 0.7, 2.0] # Focus on fine details
        
    elif mode == "natural":
        # Natural mode: More balanced, realistic audio response
        bass_weights =   [1.0, 0.4, 0.2]
        mid_weights =    [0.3, 1.2, 0.8]
        treble_weights = [0.1, 0.9, 1.5]
        
    elif mode == "experimental":
        # Experimental mode: More extreme effects
        bass_weights =   [0.5, 0.1, 0.05]  # Very focused on global
        mid_weights =    [0.05, 2.0, 0.3]  # Very focused on color
        treble_weights = [0.02, 0.4, 3.0]  # Very focused on details
    
    # Apply frequency-specific mappings
    for band in range(BANDS):
        if band in LOW_BANDS:
            # Bass frequencies
            R[band, LOW_FREQ_DIMS] *= bass_weights[0] * BASS_INTENSITY
            R[band, MID_FREQ_DIMS] *= bass_weights[1] * BASS_INTENSITY * (1 - FREQUENCY_ISOLATION + 0.5)
            R[band, HIGH_FREQ_DIMS] *= bass_weights[2] * BASS_INTENSITY * (1 - FREQUENCY_ISOLATION + 0.3)
            
        elif band in MID_BANDS:
            # Mid frequencies  
            R[band, LOW_FREQ_DIMS] *= mid_weights[0] * MID_INTENSITY * (1 - FREQUENCY_ISOLATION + 0.3)
            R[band, MID_FREQ_DIMS] *= mid_weights[1] * MID_INTENSITY
            R[band, HIGH_FREQ_DIMS] *= mid_weights[2] * MID_INTENSITY * (1 - FREQUENCY_ISOLATION + 0.5)
            
        elif band in HIGH_BANDS:
            # Treble frequencies
            R[band, LOW_FREQ_DIMS] *= treble_weights[0] * TREBLE_INTENSITY * (1 - FREQUENCY_ISOLATION + 0.2)
            R[band, MID_FREQ_DIMS] *= treble_weights[1] * TREBLE_INTENSITY * (1 - FREQUENCY_ISOLATION + 0.4)
            R[band, HIGH_FREQ_DIMS] *= treble_weights[2] * TREBLE_INTENSITY
    
    return R

# Customize frequency-to-dimension mapping
R = apply_frequency_mapping(R, FREQUENCY_MAPPING_MODE)

walk = np.zeros(512, np.float32)
frame_count = 0

def rms(x):
    return np.sqrt(np.mean(np.abs(x) ** 2) + 1e-12)

@client.set_process_callback
def process(frames):
    global env, walk, frame_count, R, buf

    l = np.frombuffer(in_l.get_buffer(), dtype=np.float32, count=frames)
    r = np.frombuffer(in_r.get_buffer(), dtype=np.float32, count=frames)
    mono = 0.5 * (l + r)

    buf = np.concatenate((buf, mono[:frames]))

    while len(buf) >= BLOCK:
        chunk, buf = buf[:BLOCK], buf[BLOCK:]

        amp = np.sqrt(np.mean(chunk**2) + 1e-12)

        if amp < SILENCE:
            walk *= 0.98
            env *= 0.995
            z = np.zeros(512, np.float32)
        else:
            spectrum = np.abs(np.fft.rfft(chunk * np.hanning(BLOCK), n=n_fft))
            band_energy = mel_fb @ spectrum

            up = band_energy > env
            env[up]  += (band_energy[up]  - env[up])  * ATTACK
            env[~up] += (band_energy[~up] - env[~up]) * RELEASE

            # Apply weighted band-to-latent mapping
            delta_z = (GAIN_BAND * env / (amp + 1e-6)) @ R

            # Frequency-aware weighted random walk
            walk_increment = GAIN_WALK * np.random.randn(512).astype(np.float32) * latent_weights
            
            # Apply frequency-specific random walk modulation
            # Different frequency ranges get different random walk characteristics
            if np.sum(env) > 0:  # Only if there's audio energy
                # Calculate frequency energy distribution
                total_energy = np.sum(env)
                bass_energy = np.sum(env[LOW_BANDS]) / total_energy
                mid_energy = np.sum(env[MID_BANDS]) / total_energy  
                treble_energy = np.sum(env[HIGH_BANDS]) / total_energy
                
                # Modulate random walk based on frequency content
                # Bass: slower, more global changes
                walk_increment[LOW_FREQ_DIMS] *= (1 + bass_energy * 0.5)
                
                # Mids: balanced random walk for color variations
                walk_increment[MID_FREQ_DIMS] *= (1 + mid_energy * 1.0)
                
                # Treble: faster, more chaotic for detail variations
                walk_increment[HIGH_FREQ_DIMS] *= (1 + treble_energy * 1.5)
            
            walk += walk_increment
            walk *= 0.999
            
            frame_count += 1
            if frame_count % ROLL_STEPS == 0:
                walk = np.roll(walk, 1)

            z = np.clip(walk + delta_z, -1, 1).astype(np.float32)
            z *= BOOST

            # Apply final weighting to emphasize impactful dimensions
            z *= latent_weights

            prev_z = z

        try:
            tcp.sendall(z.tobytes())
        except BrokenPipeError:
            print("⚠️ Conexión perdida. Latentes no enviados.")

with client:
    try:
        client.connect("system:capture_1", "Audio2Latent_Optimized:in_l")
        client.connect("system:capture_2", "Audio2Latent_Optimized:in_r")
    except jack.JackError:
        pass
    input("⏯  Grabando con pesos optimizados…  Pulsa <Enter> para salir.\n")

tcp.close()