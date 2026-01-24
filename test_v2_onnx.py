"""Test TTS using v2.0.0 direct ONNX approach."""
import os
import soundfile as sf
from helper import load_text_to_speech, load_voice_style

# Configuration
ONNX_DIR = "assets_new/onnx"
VOICE_STYLE_DIR = "assets_new/voice_styles"
OUTPUT_DIR = "output_v2_test"

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=== Testing v2.0.0 Direct ONNX Approach ===\n")

# Load TTS
print("Loading TTS model...")
tts = load_text_to_speech(ONNX_DIR)

# Load voice style
voice_style_path = os.path.join(VOICE_STYLE_DIR, "F1.json")
print(f"Loading voice style from {voice_style_path}...")
style = load_voice_style([voice_style_path], verbose=True)

# Test Korean text
test_text = "안녕하세요 반갑습니다"
print(f"\nSynthesizing: '{test_text}'")

# Synthesize with different step values
for steps in [5, 10, 15]:
    print(f"\n[Steps={steps}]")
    wav, duration = tts(test_text, "ko", style, total_step=steps, speed=1.0)

    # Trim to actual duration
    wav_trimmed = wav[0, : int(tts.sample_rate * duration[0].item())]

    # Save output
    output_path = os.path.join(OUTPUT_DIR, f"v2_ko_steps{steps}.wav")
    sf.write(output_path, wav_trimmed, tts.sample_rate)
    print(f"  Saved: {output_path} (duration: {duration[0]:.2f}s)")

print("\n=== Done ===")
