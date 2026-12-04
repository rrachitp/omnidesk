# OmniDesk: one private assistant for all your files

OmniDesk is a Windows desktop app that lets you ask questions across your **documents, photos and recordings** at once, all on your own computer. It reads the text inside pictures, turns meeting recordings into searchable transcripts, puts everything into one index and answers with citations that point to the exact page, photo or timestamp.

![CI](https://github.com/rrachitp/omnidesk/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

| Ask (light) | Photos (dark) |
|---|---|
| ![ask](docs/screenshots/ask.png) | ![photos](docs/screenshots/photos.png) |
| **Recordings** | **Evaluation and ablations (dark)** |
| ![recordings](docs/screenshots/recordings.png) | ![evaluate](docs/screenshots/evaluate.png) |

> *"What was the total on the flour receipt?"* is answered from a **photo**. *"What did Raj say about prices?"* is answered from a **call recording**, with a timestamp. *"When does the price lock end?"* is answered from a **contract**. All three come from the same search box, with no cloud required.

## Features

| | |
|---|---|
| **Documents** | PDF, Word, Markdown, HTML and text are split into chunks that keep page numbers |
| **Photos** | **OCR** with RapidOCR (its ONNX models ship inside the pip package, so nothing to download), sidecar captions, EXIF date and camera, and **named dominant colours**, so *"the purple poster"* works with no AI model at all. Optional **CLIP** (via `fastembed`) adds search by what a picture shows |
| **Recordings** | Local speech-to-text with **faster-whisper**, or import `.vtt` / `.srt` transcripts from Teams, Zoom or YouTube. Speaker names and timestamps are kept, and results jump to the moment something was said |
| **One index** | BM25 keyword search and text vectors (plus CLIP for images), merged with weighted **Reciprocal Rank Fusion**. You can filter by modality or search everything |
| **Offline assistant** | A keyword **router** guesses the modality, routed and unfiltered searches are merged, and an extractive answer quotes the best sentences or OCR lines with `[n]` citations |
| **Agent mode** | With **Ollama** (local), OpenAI, Anthropic or any OpenAI-compatible server, the model runs a **tool-calling loop** (`search`, `open_source`, `list_library`), decides which modality to search and cites what it used. If the model fails, you get the offline answer instead of an error |
| **Transparency** | Each answer shows its **agent trace** (route, searches, model calls, timings) and why each source matched (`keywords` / `semantic` / `clip`) |
| **Evaluation** | 26 labelled questions across all three modalities measure Hit@k, MRR, router behaviour, answer keyword recall and context recall. A **retriever ablation** and an **OCR ablation** run with one click |
| **Desktop UI** | PySide6 with Material You dynamic colour: light, dark or system mode, 12 accents, a custom accent or **your Windows accent colour**, and a themed title bar |

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
      D[PDF · DOCX · MD · HTML] --> DC[Chunker<br/>page-aware]
      I[PNG · JPG · WEBP] --> IO[OCR · caption · EXIF<br/>dominant colours]
      I -.optional.-> CL[CLIP image vector]
      A[MP3 · WAV · M4A] -.optional.-> W[faster-whisper]
      V[VTT · SRT] --> T[Transcript parser<br/>speakers + timestamps]
      W --> T
      T --> WN[~45 s windows]
    end
    DC & IO & WN --> E[Text embedder<br/>hashing · fastembed · Ollama]
    DC & IO & WN --> B[(BM25)]
    E --> X[(Vectors)]
    CL --> X2[(CLIP vectors)]
    Q[Question] --> R{Router}
    R --> S[Hybrid search<br/>RRF fusion]
    B & X & X2 --> S
    S --> O[Offline extractive answer]
    S <--> AG[Tool-calling agent<br/>Ollama · OpenAI · Anthropic]
    O & AG --> ANS[Answer + citations + trace]
```

## Quick start (Windows)

```bat
git clone https://github.com/rrachitp/omnidesk.git
cd omnidesk
setup.bat      :: creates .venv and installs dependencies (OCR included)
run.bat        :: launches the app
```

Then open **Library → Load sample library** and ask on the **Ask** page: *"What is the guest WiFi password?"* The answer comes from text OCR read inside a photo of a sticky note.

### Optional upgrades

| Goal | Do this |
|---|---|
| Agent mode, fully local | Install [Ollama](https://ollama.com), run `ollama pull qwen2.5:7b` (needs a model with tool calling), then pick **Ollama** in Settings |
| Search photos by content, semantic text search | `.venv\Scripts\pip install fastembed`, then choose the fastembed embedder in Settings and re-add your folders |
| Transcribe audio files | `.venv\Scripts\pip install faster-whisper` (the model downloads once, then runs offline) |
| Everything above + Word files | `.venv\Scripts\pip install -r requirements-full.txt` |
| Standalone app | `build_exe.bat` → `dist\OmniDesk\OmniDesk.exe` |

## CLI

```bash
python -m omnidesk ingest sample_library
python -m omnidesk ask "What did Raj say about next year's flour prices on the call?"
python -m omnidesk search "purple poster" --modality image
python -m omnidesk eval eval/sample_eval.jsonl --out report.md
python -m omnidesk ablate eval/sample_eval.jsonl sample_library
python -m omnidesk stats
```

```
$ python -m omnidesk ask "What is the guest WiFi password?"
  · Route → any  keyword router over the question
  · search("What is the guest WiFi password?", any)  1 results

Here's what I found in your library:
• Photo “IMG 2102”: text: Guest WiFi / LakesideGuest / pw: crumb2026 [1]

Sources:
  [1] image    IMG 2102  (keywords, semantic)
```

## Results

These are measured on the bundled sample library: 4 documents, 7 photos and 3 meeting transcripts for a fictional bakery. All files were generated by `scripts/make_sample_library.py`. The run used the default offline setup (RapidOCR, hashing vectors, BM25, k = 6, no LLM) and was produced with `python -m omnidesk eval` / `ablate`.

| Slice | n | Hit@6 | MRR | Router committed to a modality | Misrouted | Answer keyword recall | Context recall |
|---|---|---|---|---|---|---|---|
| **all** | 26 | **0.962** | **0.936** | 0.538 | **0** | 0.846 | 0.962 |
| documents | 11 | 1.000 | 1.000 | 0.273 | 0 | 0.909 | 1.000 |
| photos | 8 | 1.000 | 0.917 | 0.750 | 0 | 1.000 | 1.000 |
| recordings | 7 | 0.857 | 0.857 | 0.714 | 0 | 0.571 | 0.857 |

**Ablations** (same 26 questions):

| Retrieval | Hit@6 | MRR | | Photo questions | Hit@6 | Answer keyword recall |
|---|---|---|---|---|---|---|
| BM25 only | 0.962 | 0.962 | | without OCR | 0.750 | 0.250 |
| Hashing vectors only | 0.923 | 0.904 | | **with OCR** | **1.000** | **1.000** |
| Hybrid (RRF) | 0.962 | 0.936 | | | | |

What the numbers show:

- **OCR does the heavy lifting for photos.** Without it, the right photo is still found 75% of the time (from captions, colours and file names), but the facts asked for (a total, a password, a date) appear in only 25% of answers. With OCR, both reach 100%.
- **The router never sends a question to the wrong modality (0 of 26).** It commits to a modality only when the wording is clear ("on the call", "the photo"). Otherwise it searches everything, which is why the commit rate is 54% while recall stays high.
- **Hybrid didn't beat BM25 here.** The default hashing vectors are weak, and on a small, keyword-rich library BM25 is already strong. Hybrid helps with typos and word forms. For real semantic matching, switch to the fastembed or Ollama embedder in Settings.
- **The one miss** is *"What is the technician's phone number?"*. The voice memo says *"call Carlos on 555-0142"* and never uses the words "technician" or "phone". That is a vocabulary gap that keyword-style retrieval can't bridge. A semantic embedder or the LLM agent (which can rephrase and search again) is the fix.
- **Extractive answers are weakest for recordings (0.57 keyword recall)** even when the right window is retrieved (0.86 context recall), because two "best" sentences from a conversation often skip the decisive line. Agent mode summarises the whole window instead.

CLIP and Whisper are optional and were **not** part of this measured run (the build machine has no access to their model downloads). The pipeline is covered by tests with mocked providers.

## Project structure

```
omnidesk/
├── src/omnidesk/
│   ├── config.py              # settings + %APPDATA%\OmniDesk
│   ├── core/                  # UI-independent engine
│   │   ├── documents.py       # pdf/docx/md/html/text → pages
│   │   ├── images.py          # OCR, captions, EXIF, dominant colours, thumbnails
│   │   ├── audio.py           # VTT/SRT parser, faster-whisper, time windows
│   │   ├── text.py            # tokenizer, BM25, hashing embedder, chunker
│   │   ├── embedders.py       # optional fastembed / Ollama / CLIP
│   │   ├── index.py           # one store for every modality, RRF fusion
│   │   ├── llm.py             # tool-calling clients: Ollama, OpenAI, Anthropic
│   │   ├── agent.py           # router, offline answerer, agent loop, citations
│   │   ├── engine.py          # OmniEngine: ingest / search / ask
│   │   └── evaluation.py      # metrics, retriever + OCR ablations
│   └── ui/                    # kit/ (theme, shell, charts) + pages/
├── sample_library/            # fictional documents, photos, transcripts
├── scripts/make_sample_library.py
├── eval/sample_eval.jsonl     # 26 labelled questions
├── tests/                     # pytest incl. off-screen UI smoke test
└── setup.bat · run.bat · build_exe.bat
```

## Design notes

- **Everything becomes text first, plus vectors where they help.** Photos become OCR text, captions, colours and metadata, and recordings become timestamped windows. One BM25 + vector index then serves every modality, and citations stay meaningful (page, photo, `01:02-01:47`). CLIP is added as an extra ranking that RRF merges in. This is the most reliable way to get the "find the photo of a dog" kind of search without making the whole system depend on it.
- **RRF instead of score blending.** BM25 scores, cosine similarities and CLIP similarities live on different scales. Rank fusion needs no calibration, and per-retriever weights keep the "keywords vs vectors" slider meaningful.
- **Named colours are a cheap, honest feature.** They need no model, cost about 1 ms per image and handle a common way people describe pictures.
- **An offline-first assistant.** The app is fully useful with nothing but pip packages. The LLM agent is an upgrade, not a requirement, and if it fails the app falls back to the offline answer instead of breaking.
- **Recordings are split into ~45-second windows.** Single sentences lack context, and whole recordings are too coarse to cite. Windows keep the speaker labels and give a timestamp to jump to.
- **Sidecar files are first-class.** `call.mp3` + `call.vtt`, or `photo.jpg` + `photo.jpg.txt`, let you bring your own transcripts and captions with no model at all.

## Development

```bash
pip install -r requirements-dev.txt
pytest -q
ruff check src tests scripts
python scripts/make_sample_library.py   # regenerate the sample files
```

## License

MIT © rrachitp
