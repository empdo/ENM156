"""Finds "events" (the screwdriver running) in a stream of audio, by loudness.

The same code cuts the training events (events.py / train_events.py) and must be used to
find events live on the Pi, so the model is trained on exactly what it will see. Numpy only.
(Same detector as back_enm/pi_listener/detector.py.)

How it works, every 20 ms frame:
  - Measure the level in the 2-7.5 kHz band only. The motor's whine is there, while room
    rumble, handling noise and most of speech are lower; on the recordings this raised the
    motor-vs-background contrast from a few dB to ~25 dB. (The band also exists at 16 kHz,
    so the detector behaves the same at any sample rate.)
  - Background = the 20th percentile of the level over the last 3 s without an event, so a
    single quiet dip can't drag it down and a short noise can't push it up.
  - Start an event when a frame is `on_db` louder than the background.
  - End it after `hang` seconds of "quiet": the level (smoothed over 0.1 s) is either below
    `off_db` above the background, or `drop_db` below the event's own (smoothed) peak.
    The second rule detects the motor stopping even when the room got louder meanwhile or
    the background estimate is off. A lower end threshold than start threshold (hysteresis)
    stops one event from being split by a short dip.
  - An event cut at `max_len` usually means the room itself got louder, so the background
    is re-learned from the last second.
  - Events whose loud part is shorter than `min_on` are dropped (clicks, bumps). Events
    longer than `max_len` are cut there.
  - Each event includes `pre` seconds before the start and `hang` seconds after the end,
    so the attack and the final click/stall are inside the event.

Loudness alone can't tell a screwdriver from someone talking: loud speech or other noise
in the band also becomes an event. Only if a `bakgrund` / `other` class has been recorded
and trained can the model reject it; otherwise it is classified as one of the screw classes
(or "uncertain" if the model isn't sure).
"""
from collections import deque

import numpy as np

SILENT_DB = -100.0  # quieter than this is digital silence (muted mic, padding): ignored


class MotorDetector:
    def __init__(self, rate, frame=0.02, on_db=12.0, off_db=8.0, drop_db=15.0, min_on=0.3, hang=0.25,
                 pre=0.15, max_len=10.0, band=(2000.0, 7500.0), background_seconds=3.0):
        self.rate = rate
        self.frame_len = max(1, int(round(frame * rate)))
        self.frame = self.frame_len / rate
        self._window = np.hanning(self.frame_len).astype(np.float32)
        freqs = np.fft.rfftfreq(self.frame_len, 1 / rate)
        self._band = (freqs >= band[0]) & (freqs < min(band[1], rate / 2))
        self.on_db, self.off_db, self.drop_db = on_db, off_db, drop_db
        self.min_on_frames = int(round(min_on / self.frame))
        self.hang_frames = int(round(hang / self.frame))
        self.max_frames = int(round(max_len / self.frame))
        self._preroll = deque(maxlen=max(1, int(round(pre / self.frame))))
        self._pending = np.zeros(0, dtype=np.float32)
        self._idle = deque(maxlen=max(5, int(round(background_seconds / self.frame))))  # idle levels
        self._recent = deque(maxlen=max(1, int(round(0.1 / self.frame))))  # for the 0.1 s smoothing
        self.background = None   # dB
        self.level = SILENT_DB    # last frame's level, for display
        self._event = None        # list of frames while an event is open
        self._event_levels = []
        self._peak = SILENT_DB
        self._loud_frames = 0
        self._quiet_run = 0

    @property
    def active(self):
        return self._event is not None

    def _update_background(self, level):
        self._idle.append(level)
        if len(self._idle) >= 5:
            self.background = float(np.percentile(self._idle, 20))

    def _finish(self, truncated=False):
        frames, loud = self._event, self._loud_frames
        if truncated:  # probably the room got louder: re-learn the background from the last second
            self._idle.clear()
            for level in self._event_levels[-int(round(1 / self.frame)):]:
                self._update_background(level)
        self._event, self._event_levels, self._loud_frames, self._quiet_run = None, [], 0, 0
        if loud < self.min_on_frames:
            return None
        audio = np.concatenate(frames)
        return {"audio": audio, "seconds": len(audio) / self.rate,
                "active_seconds": loud * self.frame, "truncated": truncated}

    def process(self, samples):
        """Feed audio (1-D float, -1..1, at `rate`); returns the list of events that ended."""
        done = []
        self._pending = np.concatenate([self._pending, np.asarray(samples, dtype=np.float32)])
        n = len(self._pending) // self.frame_len
        frames = self._pending[: n * self.frame_len].reshape(n, self.frame_len)
        self._pending = self._pending[n * self.frame_len:]

        if n:
            spectrum = np.abs(np.fft.rfft(frames * self._window, axis=1)) ** 2
            levels = 10 * np.log10(spectrum[:, self._band].sum(axis=1) / self.frame_len + 1e-20)
        for frame, level in zip(frames, levels if n else []):
            self.level = level
            silent = level < SILENT_DB
            self._recent.append(max(level, SILENT_DB))
            smooth = float(np.mean(self._recent))

            if self._event is None:
                if not silent:
                    if self.background is not None and level > self.background + self.on_db:
                        self._event = list(self._preroll) + [frame]
                        self._event_levels = [level]
                        self._peak = smooth
                        self._loud_frames, self._quiet_run = 1, 0
                        self._preroll.clear()
                        continue
                    self._update_background(level)
                self._preroll.append(frame)
                continue

            self._event.append(frame)
            self._event_levels.append(level)
            self._peak = max(self._peak, smooth)
            end_level = max(self.background + self.off_db, self._peak - self.drop_db)
            if not silent and smooth > end_level:
                self._loud_frames += 1 + self._quiet_run  # a short dip inside the event still counts
                self._quiet_run = 0
            else:
                self._quiet_run += 1
            if self._quiet_run >= self.hang_frames:
                event = self._finish()
                if event:
                    done.append(event)
            elif len(self._event) >= self.max_frames:
                event = self._finish(truncated=True)
                if event:
                    done.append(event)
        return done

    def flush(self):
        """End of stream: return an open event, if any."""
        if self._event is None:
            return []
        event = self._finish()
        return [event] if event else []


def find_events(audio, rate, **kwargs):
    """All events in a finished recording (used to cut the training data)."""
    detector = MotorDetector(rate, **kwargs)
    return detector.process(audio) + detector.flush()
