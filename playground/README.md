# Playground

Type English text and hear it in a 10 KB voice. Everything runs on your computer.

```sh
uv run playground/app.py
```

Open http://localhost:8687. Press Ctrl+C in the terminal to stop. Use `--port 9000` if the port is taken. The first start downloads NumPy and piper-tts, so it needs internet once.

| Voice | File | Notes |
| --- | --- | --- |
| Retrained | `retrained-10k.bin`, 9,903 bytes | Trained from scratch with the scripts in `downloads/PicoTTS-10K.zip` for 100,000 steps |
| Published | `../downloads/pico10k.bin`, 9,944 bytes | The original PicoTTS 10K voice, for comparison |

`codec10.py` is copied unchanged from `downloads/PicoTTS-10K.zip`. The speech code is shared with `../legacy-687/base`.

The retrained voice came from this command, after pointing the scripts' hard-coded paths at local copies of their inputs and running `data.py`:

```sh
python tr.py --out long.pt --steps 100000 --ntok 2 --nfrm 3 --bytes 9780 --freeze .5 --v2 .3 --threads 4
```
