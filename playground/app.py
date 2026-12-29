# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy", "piper-tts>=1.8,<2"]
# ///
"""Local web playground for the 10 KB voices. Run: uv run playground/app.py"""
import argparse, io, json, sys, threading, wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LEGACY = ROOT / 'legacy-687'  # the shared sanoTTS runtime lives here
sys.path.insert(0, str(LEGACY))
from base import nano_tiny as nt
from base.frontend import FrontendError
from base.piper_front import PiperFront
from codec10 import IDS, decode10

RATE, MAX_CHARS = 24000, 2000
VOICES = {k: decode10(p.read_bytes()) for k, p in {
    'retrained': HERE / 'retrained-10k.bin',
    'published': ROOT / 'downloads/pico10k.bin',
}.items()}
KNOWN = set(IDS) - {0}
front = PiperFront(LEGACY / 'config.json')
lock = threading.Lock()  # espeak-ng keeps global state


def speak(text, voice='retrained', speed=1.0):
    """English text -> (WAV bytes, seconds of audio)."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Type something to say first.')
    if len(text) > MAX_CHARS:
        raise ValueError(f'Text is too long: {len(text)} characters, the limit is {MAX_CHARS}.')
    if not isinstance(voice, str) or voice not in VOICES:
        raise ValueError('Unknown voice.')
    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not .75 <= speed <= 1.5:  # faster than this gets garbled
        raise ValueError('Speed must be between 0.75 and 1.5.')
    m = VOICES[voice]
    with lock:
        try:
            sentences = front.sentences(text)
        except FrontendError:
            sentences = []
    # Drop phonemes the voices were never trained on; ids 1 and 2 only mark start and end.
    sentences = [[i for i in s if i in KNOWN] for s in sentences]
    sentences = [s for s in sentences if len(s) > 2]
    if not sentences:
        raise ValueError('There is nothing to pronounce in that text.')
    parts = []
    for s in sentences:
        x, d = nt.durations(m, s, length_scale=1 / speed)
        parts.append(nt.render_controls(m.synth, nt.controls(m, x, d)))
    a = np.concatenate(parts)
    peak = abs(a).max()
    if not np.isfinite(peak) or peak == 0:
        raise ValueError('The voice produced no sound for that text.')
    f = io.BytesIO()
    with wave.open(f, 'wb') as w:
        w.setparams((1, 2, RATE, 0, 'NONE', 'NONE'))
        w.writeframes((a * (29000 / peak)).astype('<i2').tobytes())
    return f.getvalue(), len(a) / RATE


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, kind, body):
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def error(self, code, message):
        self.reply(code, 'application/json', json.dumps({'error': message}).encode())

    def do_GET(self):
        if self.path != '/':
            return self.error(404, 'Not found.')
        self.reply(200, 'text/html; charset=utf-8', (HERE / 'index.html').read_bytes())

    def do_POST(self):
        if self.path != '/speak':
            return self.error(404, 'Not found.')
        try:
            n = int(self.headers.get('Content-Length', 0))
            if not 0 < n <= 50_000:
                raise ValueError('Request is empty or too large.')
            try:
                r = json.loads(self.rfile.read(n))
            except ValueError:
                raise ValueError('Request is not valid JSON.') from None
            if not isinstance(r, dict):
                raise ValueError('Request must be a JSON object.')
            body, _ = speak(r.get('text'), r.get('voice', 'retrained'), r.get('speed', 1.0))
        except ValueError as e:
            return self.error(400, str(e))
        self.reply(200, 'audio/wav', body)

    def log_message(self, *_):
        pass


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', type=int, default=8687)
    port = p.parse_args().port
    try:
        server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    except OSError as e:
        sys.exit(f'Cannot use port {port} ({e.strerror}). Try --port {port + 1}.')
    print(f'Playground: http://localhost:{port}  (Ctrl+C to stop)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
