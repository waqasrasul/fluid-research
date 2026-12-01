import sys, json
try:
    from faster_whisper import WhisperModel
    import os
    def _rd(n, d):
        try:
            v = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), n)).read().strip()
            return v or d
        except Exception:
            return d
    try:
        model = WhisperModel(_rd("whisper_model.txt", "small"), device="cpu", compute_type="int8")
    except Exception:
        model = WhisperModel("base.en", device="cpu", compute_type="int8")
    lang = _rd("whisper_lang.txt", "")
    prompt = ("Qibla Kaaba Journey to Kaaba Earth mode zoom pinch labels borders terrain hybrid satellite simple map "
              "continent country city names flicker overlap blur colour theme attempt")
    segments, info = model.transcribe(sys.argv[1], beam_size=5, best_of=5, patience=1.0, temperature=[0.0, 0.2, 0.4], language=(lang or None), vad_filter=True,
                                      vad_parameters=dict(min_silence_duration_ms=400),
                                      initial_prompt=prompt, condition_on_previous_text=False)
    sp, last = 1, None
    for seg in segments:
        t = seg.text.strip()
        if not t:
            continue
        print(json.dumps({"s": round(seg.start, 2), "e": round(seg.end, 2), "t": t, "sp": 1}), flush=True)
        last = seg.end
except Exception as e:
    print("OCI_PYTHON_ERROR: %s" % e, file=sys.stderr)
