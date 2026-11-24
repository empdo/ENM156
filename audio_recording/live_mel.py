
import sys
import queue
from pathlib import Path

import numpy as np
import sounddevice as sd

# Hitta gruppens befintliga spektrogramkod
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "audio_augmentation"))

from mel_spectrogram import (
    SAMPLE_RATE,
    CLIP_SECONDS,
    mel_spectrogram,
    normalize,
)

# Antal ljudvärden per segment
CLIP_SIZE = int(SAMPLE_RATE * CLIP_SECONDS)

# Kö för inkommande ljud
audio_queue = queue.Queue(maxsize=128)
dropped_blocks = 0


def audio_callback(indata, frames, time_info, status):
    """Tar emot ljud utan att stoppa inspelningen."""
    global dropped_blocks

    try:
        audio_queue.put_nowait(indata[:, 0].copy())
    except queue.Full:
        dropped_blocks += 1


def process_audio(audio):
    """Omvandlar ljud till ett normaliserat mel-spektrogram."""
    S_db = mel_spectrogram(audio)
    return normalize(S_db)


def main():
    global dropped_blocks

    buffer = np.array([], dtype=np.float32)
    segment_number = 0

    print("Kontinuerlig ljudupptagning startad!")
    print("Tryck Ctrl+C för att avsluta.\n")

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=1024,
            callback=audio_callback,
        ):
            while True:
                # Hämta inspelat ljud från kön
                chunk = audio_queue.get()
                buffer = np.concatenate((buffer, chunk))

                # Bearbeta varje komplett 2-sekunderssegment
                while len(buffer) >= CLIP_SIZE:
                    audio = buffer[:CLIP_SIZE]
                    buffer = buffer[CLIP_SIZE:]

                    spectrogram = process_audio(audio)
                    segment_number += 1

                    print(
                        f"Segment {segment_number}: "
                        f"Mel-spektrogram {spectrogram.shape}"
                    )

                if dropped_blocks:
                    print(
                        f"Varning: {dropped_blocks} ljudblock "
                        "kunde inte tas emot."
                    )
                    dropped_blocks = 0

    except KeyboardInterrupt:
        print("\nLjudupptagningen avslutades.")


if __name__ == "__main__":
    main()
