"""
ELIJAH AI - single-file, CPU-first, own-data training starter.

Capabilities:
  1. Text: train a character-level GRU language model on your .txt files.
  2. Audio: train a small next-audio-chunk model on your own WAV recordings.
     It learns audio continuation; it is NOT yet a reliable text-to-speech or
     music-composition system.
  3. Images/video: train a small next-frame predictor on your own video files
     (or image sequences), then generate a short predicted video from a seed
     frame. This is a research starter, not a text-to-video foundation model.

Install:
  py -3.12 -m pip install tensorflow numpy pillow opencv-python

Suggested data layout:
  data/
    text/       *.txt
    audio/      *.wav
    video/      *.mp4, *.avi, *.mov
    images/     optional seed images

Examples:
  python elijah_ai.py info
  python elijah_ai.py train-text --data data/text --epochs 10
  python elijah_ai.py generate-text --prompt "Hello" --length 300
  python elijah_ai.py train-audio --data data/audio --epochs 5
  python elijah_ai.py generate-audio --input data/audio/example.wav --seconds 3
  python elijah_ai.py train-video --data data/video --epochs 5
  python elijah_ai.py generate-video --input data/video/example.mp4 --seconds 2

All models are randomly initialized and trained from your data. No pretrained
model weights are downloaded. Keep datasets small at first; CPU training can
be slow. Use legally obtained recordings and videos, and obtain consent before
training on people's voices or images.
"""

import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
import json
import math
import random
import wave
from pathlib import Path

import numpy as np

try:
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    try:
        tf.config.threading.set_intra_op_parallelism_threads(4)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError:
        pass
except ImportError:
    tf = None

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "elijah_models"
MODELS.mkdir(exist_ok=True)
TEXT_MODEL = MODELS / "text_gru.keras"
AUDIO_MODEL = MODELS / "audio_next.keras"
VIDEO_MODEL = MODELS / "video_next.keras"
TEXT_META = MODELS / "text_meta.json"
AUDIO_META = MODELS / "audio_meta.json"
VIDEO_META = MODELS / "video_meta.json"


def require_tf():
    if tf is None:
        raise SystemExit("TensorFlow is missing. Install with: pip install tensorflow")


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def info():
    print("ELIJAH AI - CPU-first")
    print("TensorFlow:", tf.__version__ if tf else "not installed")
    if tf:
        print("Visible GPUs:", tf.config.get_visible_devices("GPU"))
        print("Visible CPUs:", tf.config.get_visible_devices("CPU"))
    print("Models folder:", MODELS)
    for p in (TEXT_MODEL, AUDIO_MODEL, VIDEO_MODEL):
        print(f"{p.name}: {'trained' if p.exists() else 'not trained'}")


# ------------------------------ TEXT AI ---------------------------------

def read_text_corpus(folder):
    files = list(Path(folder).rglob("*.txt"))
    if not files:
        raise SystemExit(f"No .txt files found in {folder}")
    texts = [p.read_text(encoding="utf-8", errors="ignore") for p in files]
    corpus = "\n".join(t for t in texts if t.strip())
    if len(corpus) < 200:
        raise SystemExit("Text corpus is too small. Add more text (at least ~200 characters).")
    return corpus, files


def make_text_model(vocab_size, seq_len, embedding=64, units=128):
    inp = tf.keras.Input(shape=(seq_len,), dtype="int32")
    x = tf.keras.layers.Embedding(vocab_size, embedding)(inp)
    x = tf.keras.layers.GRU(units, return_sequences=True)(x)
    x = tf.keras.layers.Dropout(0.15)(x)
    out = tf.keras.layers.Dense(vocab_size, activation="softmax")(x)
    model = tf.keras.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy")
    return model


def train_text(args):
    require_tf()
    corpus, files = read_text_corpus(args.data)
    chars = sorted(set(corpus))
    if len(chars) > 5000:
        print("Warning: large character vocabulary:", len(chars))
    c2i = {c: i for i, c in enumerate(chars)}
    encoded = np.array([c2i[c] for c in corpus], dtype=np.int32)
    seq_len = args.sequence
    if len(encoded) <= seq_len + 1:
        raise SystemExit("Corpus must be longer than the sequence length.")
    starts = np.arange(0, len(encoded) - seq_len - 1, max(1, args.stride))
    X = np.stack([encoded[s:s+seq_len] for s in starts])
    Y = np.stack([encoded[s+1:s+seq_len+1] for s in starts])
    model = make_text_model(len(chars), seq_len, args.embedding, args.units)
    model.fit(X, Y, epochs=args.epochs, batch_size=args.batch, validation_split=0.05)
    model.save(TEXT_MODEL)
    save_json(TEXT_META, {"chars": chars, "sequence": seq_len})
    print(f"Saved text model. Files: {len(files)}, characters: {len(corpus):,}, vocabulary: {len(chars)}")


def generate_text(args):
    require_tf()
    if not TEXT_MODEL.exists() or not TEXT_META.exists():
        raise SystemExit("Train first: python elijah_ai.py train-text --data data/text")
    meta = load_json(TEXT_META)
    chars = meta["chars"]
    c2i = {c: i for i, c in enumerate(chars)}
    seq_len = int(meta["sequence"])
    model = tf.keras.models.load_model(TEXT_MODEL)
    seed = args.prompt or " "
    seed_ids = [c2i.get(c, 0) for c in seed]
    result = list(seed)
    rng = np.random.default_rng(args.seed)
    for _ in range(args.length):
        context = (seed_ids + [0] * seq_len)[-seq_len:]
        probs = model.predict(np.array([context]), verbose=0)[0, -1].astype(np.float64)
        probs = np.maximum(probs, 1e-12) ** (1.0 / max(0.05, args.temperature))
        probs /= probs.sum()
        nxt = int(rng.choice(len(chars), p=probs))
        result.append(chars[nxt])
        seed_ids.append(nxt)
    print("".join(result))


# ------------------------------ AUDIO AI --------------------------------
# A small waveform chunk predictor. It is intentionally a simple learning
# experiment, not production TTS or high-fidelity music generation.

def read_wav(path, target_rate=8000):
    with wave.open(str(path), "rb") as wf:
        channels, width, rate, n = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
        raw = wf.readframes(n)
    if width != 2:
        raise ValueError(f"{path}: WAV must be 16-bit PCM")
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != target_rate:
        # Lightweight linear resampling to keep dependencies small.
        old_x = np.linspace(0, 1, len(audio), endpoint=False)
        new_len = max(1, int(len(audio) * target_rate / rate))
        new_x = np.linspace(0, 1, new_len, endpoint=False)
        audio = np.interp(new_x, old_x, audio).astype(np.float32)
    return audio


def write_wav(path, audio, rate=8000):
    audio = np.clip(audio, -1, 1)
    pcm = (audio * 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())


def make_audio_model(chunk):
    inp = tf.keras.Input(shape=(chunk, 1))
    x = tf.keras.layers.Conv1D(32, 9, padding="same", activation="relu")(inp)
    x = tf.keras.layers.MaxPooling1D(2)(x)
    x = tf.keras.layers.Conv1D(64, 7, padding="same", activation="relu")(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    out = tf.keras.layers.Dense(chunk, activation="tanh")(x)
    model = tf.keras.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    return model


def train_audio(args):
    require_tf()
    files = list(Path(args.data).rglob("*.wav"))
    if not files:
        raise SystemExit(f"No WAV files found in {args.data}")
    chunk = args.chunk
    xs, ys = [], []
    for path in files:
        try:
            a = read_wav(path, args.sample_rate)
        except Exception as e:
            print("Skipping", path, "-", e)
            continue
        # Non-overlapping chunks; train each chunk to predict the next.
        usable = (len(a) // chunk) * chunk
        a = a[:usable]
        blocks = a.reshape(-1, chunk) if usable else np.empty((0, chunk))
        for i in range(len(blocks) - 1):
            xs.append(blocks[i])
            ys.append(blocks[i + 1])
    if len(xs) < 4:
        raise SystemExit("Not enough audio. Add longer WAV recordings or reduce --chunk.")
    X = np.array(xs, dtype=np.float32)[..., None]
    Y = np.array(ys, dtype=np.float32)
    model = make_audio_model(chunk)
    model.fit(X, Y, epochs=args.epochs, batch_size=args.batch, validation_split=0.1)
    model.save(AUDIO_MODEL)
    save_json(AUDIO_META, {"chunk": chunk, "sample_rate": args.sample_rate})
    print(f"Saved audio model using {len(files)} WAV files and {len(xs)} chunk pairs.")


def generate_audio(args):
    require_tf()
    if not AUDIO_MODEL.exists() or not AUDIO_META.exists():
        raise SystemExit("Train first: python elijah_ai.py train-audio --data data/audio")
    meta = load_json(AUDIO_META)
    chunk, rate = int(meta["chunk"]), int(meta["sample_rate"])
    model = tf.keras.models.load_model(AUDIO_MODEL)
    seed = read_wav(args.input, rate)
    if len(seed) < chunk:
        seed = np.pad(seed, (0, chunk-len(seed)))
    current = seed[-chunk:].astype(np.float32)
    pieces = [seed]
    count = max(1, int(args.seconds * rate / chunk))
    for _ in range(count):
        nxt = model.predict(current[None, :, None], verbose=0)[0]
        # Gentle blending reduces abrupt transitions; it does not guarantee quality.
        nxt = 0.85 * nxt + 0.15 * current
        pieces.append(nxt.astype(np.float32))
        current = nxt.astype(np.float32)
    out = np.concatenate(pieces)
    write_wav(args.output, out, rate)
    print("Generated experimental audio:", args.output)


# ------------------------------ VIDEO AI --------------------------------
# Learns to predict the next small video frame from the current frame.
# It does not generate semantically controlled text-to-video content.

def load_video_frames(path, size=64, limit=500):
    try:
        import cv2
    except ImportError:
        raise SystemExit("Install OpenCV: pip install opencv-python")
    cap = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < limit:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame.astype(np.float32) / 255.0)
    cap.release()
    return frames


def make_video_model(size):
    inp = tf.keras.Input(shape=(size, size, 3))
    x = tf.keras.layers.Conv2D(32, 5, padding="same", activation="relu")(inp)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.UpSampling2D()(x)
    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    out = tf.keras.layers.Conv2D(3, 3, padding="same", activation="sigmoid")(x)
    model = tf.keras.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mae")
    return model


def train_video(args):
    require_tf()
    videos = []
    for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv"):
        videos.extend(Path(args.data).rglob(ext))
    if not videos:
        raise SystemExit(f"No video files found in {args.data}")
    xs, ys = [], []
    for path in videos:
        frames = load_video_frames(path, args.size, args.max_frames)
        for a, b in zip(frames[:-1], frames[1:]):
            xs.append(a)
            ys.append(b)
    if len(xs) < 4:
        raise SystemExit("Not enough consecutive video frames. Add longer videos.")
    X, Y = np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)
    model = make_video_model(args.size)
    model.fit(X, Y, epochs=args.epochs, batch_size=args.batch, validation_split=0.1)
    model.save(VIDEO_MODEL)
    save_json(VIDEO_META, {"size": args.size, "fps": args.fps})
    print(f"Saved video model using {len(videos)} videos and {len(xs)} frame pairs.")


def generate_video(args):
    require_tf()
    try:
        import cv2
    except ImportError:
        raise SystemExit("Install OpenCV: pip install opencv-python")
    if not VIDEO_MODEL.exists() or not VIDEO_META.exists():
        raise SystemExit("Train first: python elijah_ai.py train-video --data data/video")
    meta = load_json(VIDEO_META)
    size, fps = int(meta["size"]), int(meta["fps"])
    model = tf.keras.models.load_model(VIDEO_MODEL)
    seed_frames = load_video_frames(args.input, size, 2)
    if not seed_frames:
        raise SystemExit("Could not read a seed frame from the input video.")
    current = seed_frames[0]
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (size, size))
    total = max(1, int(args.seconds * fps))
    for i in range(total):
        pred = model.predict(current[None, ...], verbose=0)[0]
        # Blend with previous frame to reduce severe flicker.
        current = np.clip(0.75 * pred + 0.25 * current, 0, 1)
        bgr = cv2.cvtColor((current * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        writer.write(bgr)
    writer.release()
    print("Generated experimental predicted-frame video:", args.output)


def build_parser():
    p = argparse.ArgumentParser(description="Train your own CPU-first text, audio and video AI.")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("info")

    t = sub.add_parser("train-text")
    t.add_argument("--data", default="data/text")
    t.add_argument("--epochs", type=int, default=10)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--sequence", type=int, default=80)
    t.add_argument("--stride", type=int, default=3)
    t.add_argument("--embedding", type=int, default=64)
    t.add_argument("--units", type=int, default=128)
    t.set_defaults(func=train_text)

    g = sub.add_parser("generate-text")
    g.add_argument("--prompt", default="Hello")
    g.add_argument("--length", type=int, default=300)
    g.add_argument("--temperature", type=float, default=0.8)
    g.add_argument("--seed", type=int, default=42)
    g.set_defaults(func=generate_text)

    a = sub.add_parser("train-audio")
    a.add_argument("--data", default="data/audio")
    a.add_argument("--epochs", type=int, default=5)
    a.add_argument("--batch", type=int, default=8)
    a.add_argument("--chunk", type=int, default=1024)
    a.add_argument("--sample-rate", type=int, default=8000)
    a.set_defaults(func=train_audio)

    ag = sub.add_parser("generate-audio")
    ag.add_argument("--input", required=True, help="A seed WAV recording")
    ag.add_argument("--output", default="generated_audio.wav")
    ag.add_argument("--seconds", type=float, default=3)
    ag.set_defaults(func=generate_audio)

    v = sub.add_parser("train-video")
    v.add_argument("--data", default="data/video")
    v.add_argument("--epochs", type=int, default=5)
    v.add_argument("--batch", type=int, default=8)
    v.add_argument("--size", type=int, default=64)
    v.add_argument("--fps", type=int, default=8)
    v.add_argument("--max-frames", type=int, default=500)
    v.set_defaults(func=train_video)

    vg = sub.add_parser("generate-video")
    vg.add_argument("--input", required=True, help="A seed video")
    vg.add_argument("--output", default="generated_video.mp4")
    vg.add_argument("--seconds", type=float, default=2)
    vg.set_defaults(func=generate_video)
    return p


if __name__ == "__main__":
    parser = build_parser()
    arguments = parser.parse_args()
    if arguments.command == "info":
        info()
    else:
        arguments.func(arguments)
