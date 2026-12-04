"""OmniDesk command line.

    python -m omnidesk                                   # launch the desktop app
    python -m omnidesk ingest sample_library             # index documents, photos, recordings
    python -m omnidesk ask "what is the wifi password?"
    python -m omnidesk search "purple poster" --modality image
    python -m omnidesk eval eval/sample_eval.jsonl --out report.md
    python -m omnidesk ablate eval/sample_eval.jsonl sample_library
    python -m omnidesk stats
"""
from __future__ import annotations

import argparse
import sys


def _cli(argv: list[str]) -> int:
    from .core.engine import OmniEngine
    from .core.evaluation import load_cases, ocr_ablation, retriever_ablation, run_eval

    p = argparse.ArgumentParser(prog="omnidesk", description="Private multimodal assistant for your files.")
    p.add_argument("--home", help="Data folder (default: %%APPDATA%%\\OmniDesk or ~/.omnidesk)")
    sub = p.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("ingest", help="Index files or folders")
    pi.add_argument("paths", nargs="+")
    pi.add_argument("--force", action="store_true")
    pa = sub.add_parser("ask", help="Ask a question")
    pa.add_argument("question")
    ps = sub.add_parser("search", help="Search without answering")
    ps.add_argument("query")
    ps.add_argument("--modality", choices=["document", "image", "audio"])
    ps.add_argument("-k", type=int, default=6)
    pe = sub.add_parser("eval", help="Run the evaluation set")
    pe.add_argument("file")
    pe.add_argument("-k", type=int, default=None)
    pe.add_argument("--out")
    pb = sub.add_parser("ablate", help="Retriever and OCR ablations")
    pb.add_argument("file")
    pb.add_argument("library", nargs="+")
    sub.add_parser("stats", help="Index statistics")
    sub.add_parser("clear", help="Delete the index")
    args = p.parse_args(argv)
    eng = OmniEngine(home=args.home)

    if args.cmd == "ingest":
        rep = eng.ingest(args.paths, progress=lambda i, n, m: print(f"\r[{i}/{n}] {m[:60]:<60}", end="", flush=True),
                         force=args.force)
        print(f"\nAdded {len(rep.added)} · skipped {len(rep.skipped)} · failed {len(rep.failed)} · "
              f"{rep.chunks} chunks in {rep.seconds}s")
        for f, err in rep.failed.items():
            print(f"  ! {f}: {err}")
    elif args.cmd == "ask":
        ans = eng.ask(args.question, on_step=lambda s: print(f"  · {s.title}  {s.detail[:80]}"))
        print("\n" + ans.text + "\n\nSources:")
        for i, h in enumerate(ans.sources, 1):
            print(f"  [{i}] {h.item.modality:<8} {h.label}  ({', '.join(h.why)})")
        print(f"\n{ans.mode} · {ans.latency_ms} ms" + (f" · LLM error: {ans.error}" if ans.error else ""))
    elif args.cmd == "search":
        for h in eng.search(args.query, args.k, args.modality):
            print(f"{h.score:.4f}  {h.item.modality:<8} {h.label}  [{', '.join(h.why)}]")
    elif args.cmd == "eval":
        rep = run_eval(eng, load_cases(args.file), args.k)
        md = rep.to_markdown()
        print(md)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(rep.to_json() if args.out.endswith(".json") else md)
    elif args.cmd == "ablate":
        cases = load_cases(args.file)
        print("Retriever ablation (Hit@k / MRR):")
        for name, v in retriever_ablation(eng, cases).items():
            print(f"  {name:<14} hit {v['hit']:.3f}  mrr {v['mrr']:.3f}  " +
                  "  ".join(f"{k[4:]} {x:.3f}" for k, x in v.items() if k.startswith("hit_")))
        print("OCR ablation (image questions):")
        for name, v in ocr_ablation(eng, cases, args.library).items():
            print(f"  {name:<12} image hit {v['image_hit']:.3f}  image answer keywords {v['image_keyword_recall']:.3f}")
    elif args.cmd == "stats":
        for k, v in {**eng.stats(), **{f"can_{k}": v for k, v in eng.capabilities().items()}}.items():
            print(f"{k:>12}: {v}")
    elif args.cmd == "clear":
        eng.clear()
        print("Index cleared.")
    return 0


def main() -> int:
    if len(sys.argv) > 1:
        return _cli(sys.argv[1:])
    from .ui.app import main as gui_main

    return gui_main()


if __name__ == "__main__":
    sys.exit(main())
