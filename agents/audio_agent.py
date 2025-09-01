# agents/audio_agent.py
import os
from typing import Dict, Any
import whisper

class AudioAgent:
    def __init__(self, model_name: str = "small"):
        self.model = whisper.load_model(model_name)

    def transcribe(self, audio_path: str, task: str = "transcribe") -> Dict[str, Any]:
        if (not os.path.exists(audio_path)) or os.path.getsize(audio_path) == 0:
            return {"text": "", "segments": [], "whisper_lang": None, "raw": {}}
        try:
            result = self.model.transcribe(audio_path, task=task)
        except Exception as e:
            print(f"[AudioAgent] Transcription failed: {e}")
            return {"text": "", "segments": [], "whisper_lang": None, "raw": {}}

        text = (result.get("text") or "").strip()
        segments = result.get("segments", [])
        norm_segments = []
        for s in segments:
            try:
                norm_segments.append({
                    "start": float(s.get("start", 0.0)),
                    "end": float(s.get("end", 0.0)),
                    "text": (s.get("text") or "").strip()
                })
            except Exception:
                continue

        return {
            "text": text,
            "segments": norm_segments,
            "whisper_lang": result.get("language", None),
            "raw": result
        }
