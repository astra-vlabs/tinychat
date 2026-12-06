"""Torch-based helper process (run with the sidecar venv, NOT the app venv).

Protocol: one JSON object per stdin line, one JSON reply per stdout line.
  {"op":"tts_nd","text":"...","out":"x.wav"}  -> {"ok":true}
  {"op":"asr_nd","wav":"in.wav"}              -> {"ok":true,"text":"..."}
Models load lazily on first use, so an idle worker costs almost nothing.
"""
import json, os, sys
import numpy as np
import soundfile as sf

_tts = _asr = _sn = _mt = None

def tts_nd(text, out):
    global _tts
    from huggingface_hub import hf_hub_download
    if _tts is None:
        from TTS.utils.synthesizer import Synthesizer
        repo = "multilingual-tts/VITS-OpenBible-Ndebele"
        ck, cf = [hf_hub_download(repo, f) for f in ("model_last.pth", "config.json")]
        _tts = Synthesizer(tts_checkpoint=ck, tts_config_path=cf, use_cuda=False)
    import re
    sr = _tts.output_sample_rate
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()] or [text]
    pause = np.zeros(int(sr * 0.25), dtype="float32")
    chunks = []
    for part in parts:      # one sentence per call: VITS tends to drop later sentences otherwise
        chunks += [np.array(_tts.tts(text=part, split_sentences=False), dtype="float32"), pause]
    sf.write(out, np.concatenate(chunks), sr)

def tts_sn(text, out):
    """Shona voice: Meta MMS-TTS (VITS), no reference audio needed."""
    global _sn
    import torch
    if _sn is None:
        from transformers import VitsModel, AutoTokenizer
        _sn = (AutoTokenizer.from_pretrained("facebook/mms-tts-sna"), VitsModel.from_pretrained("facebook/mms-tts-sna").eval())
    tok, m = _sn
    with torch.no_grad():
        w = m(**tok(text.lower(), return_tensors="pt")).waveform[0].numpy()
    sf.write(out, w, m.config.sampling_rate)

NLLB = {"en": "eng_Latn", "sn": "sna_Latn", "nd": "zul_Latn"}   # Ndebele -> Zulu, the closest supported language

def translate(texts, src, tgt):
    """facebook/nllb-200-distilled-600M, lazy-loaded (bf16, ~1.3 GB)."""
    global _mt
    import torch
    if _mt is None:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        n = "facebook/nllb-200-distilled-600M"
        _mt = (AutoTokenizer.from_pretrained(n), AutoModelForSeq2SeqLM.from_pretrained(n, dtype=torch.bfloat16).eval())
    tok, m = _mt
    tok.src_lang = NLLB[src]
    out = []
    for t in texts:
        if not t.strip():
            out.append(t); continue
        e = tok(t, return_tensors="pt", truncation=True, max_length=256)
        with torch.no_grad():
            o = m.generate(**e, forced_bos_token_id=tok.convert_tokens_to_ids(NLLB[tgt]), max_new_tokens=160, num_beams=1)
        out.append(tok.batch_decode(o, skip_special_tokens=True)[0])
    return out

def asr_nd(path):
    global _asr
    import torch, torchaudio
    if _asr is None:
        # fastinom/Ndebele_ASR as a shared MMS-1b base (its own head is broken) + the official Zulu
        # adapter from facebook/mms-1b-all. Zulu is the closest supported language to Ndebele.
        from transformers import AutoProcessor, Wav2Vec2ForCTC
        proc = AutoProcessor.from_pretrained("facebook/mms-1b-all", target_lang="zul")
        m = Wav2Vec2ForCTC.from_pretrained("fastinom/Ndebele_ASR", dtype=torch.bfloat16,
                                           ignore_mismatched_sizes=True, low_cpu_mem_usage=True).eval()
        m.config._name_or_path = "facebook/mms-1b-all"
        m.load_adapter("zul")
        _asr = (proc, m)
    proc, m = _asr
    w, sr = sf.read(path, dtype="float32")
    if w.ndim > 1: w = w.mean(1)
    w = torchaudio.functional.resample(torch.from_numpy(w), sr, 16000).numpy()
    x = proc(w, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        lg = m(input_values=x["input_values"].to(torch.bfloat16)).logits.float()
    return proc.decode(lg.argmax(-1)[0]).strip()

def warm() -> int:
    """`python sidecar_worker.py --warm`: load every model once (downloading it on the first run) and run it on a
    tiny input, so setup.py can confirm the speech helper works. Prints one line per model; exit code 1 on failure."""
    import gc, tempfile
    tmp = tempfile.mkdtemp(prefix="shamwari-warm-")
    wav = os.path.join(tmp, "nd.wav")
    steps = [
        ("translation (NLLB-200 600M)", lambda: translate(["Hello, how are you?"], "en", "sn")),
        ("Shona voice (MMS-TTS)", lambda: tts_sn("Mhoro shamwari", os.path.join(tmp, "sn.wav"))),
        ("Ndebele voice (VITS OpenBible)", lambda: tts_nd("Sawubona", wav)),
        ("Ndebele speech-to-text (MMS-1B + Zulu adapter)", lambda: asr_nd(wav)),
    ]
    failed = 0
    for name, fn in steps:
        try:
            fn(); print(f"  ok      {name}", flush=True)
        except Exception as e:
            failed += 1; print(f"  FAILED  {name}: {type(e).__name__}: {e}", flush=True)
        gc.collect()
    return 1 if failed else 0


def main():
    if "--warm" in sys.argv:
        sys.exit(warm())
    real = sys.stdout
    sys.stdout = sys.stderr          # keep library chatter off the protocol channel
    for line in sys.stdin:
        try:
            req = json.loads(line)
            if req["op"] == "tts_nd": tts_nd(req["text"], req["out"]); res = {"ok": True}
            elif req["op"] == "tts_sn": tts_sn(req["text"], req["out"]); res = {"ok": True}
            elif req["op"] == "mt": res = {"ok": True, "texts": translate(req["texts"], req["src"], req["tgt"])}
            elif req["op"] == "asr_nd": res = {"ok": True, "text": asr_nd(req["wav"])}
            else: res = {"ok": False, "error": "unknown op"}
        except Exception as e:
            res = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        real.write(json.dumps(res) + "\n"); real.flush()

if __name__ == "__main__":
    main()
