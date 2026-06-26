"""Command line for StreamDiarize-RT.

    streamdiarize stream --config configs/clinic.yaml      # live speaker-attributed transcript
    streamdiarize eval   --config configs/clinic.yaml      # DER + latency report
    streamdiarize bench                                     # all scenarios
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import ExperimentConfig
from .evaluate import run_eval


def _c(code, s):
    return f"\033[{code}m{s}\033[0m" if sys.stdout.isatty() else s


BOLD = lambda s: _c("1", s)
DIM = lambda s: _c("2", s)
GREEN = lambda s: _c("32", s)
CYAN = lambda s: _c("36", s)
RED = lambda s: _c("31", s)
SPK_COLORS = ["36", "32", "35", "33", "34"]  # cycle per speaker


def _cmd_stream(args):
    cfg = ExperimentConfig.load(args.config)
    res = run_eval(cfg)
    conv_names = []
    # map hyp speaker -> a display name via the DER optimal mapping where possible
    mapping = res.der.mapping
    ref_names = _ref_names(cfg)
    print(BOLD(f"\n  live session · {cfg.scenario}  ") + DIM(f"({cfg.name})"))
    print(DIM("  " + "-" * 60))
    for e in res.stream.events:
        ref_lbl = mapping.get(e.speaker, e.speaker)
        name = ref_names[ref_lbl] if 0 <= ref_lbl < len(ref_names) else f"Speaker {e.speaker}"
        color = SPK_COLORS[e.speaker % len(SPK_COLORS)]
        ts = f"{e.t_emit_ms/1000:5.1f}s"
        head = _c(color, f"{name:<9}")
        print(f"  {DIM(ts)}  {head} {e.text}  {DIM(f'(+{e.emit_latency_ms:.0f}ms)')}")
    print(DIM("  " + "-" * 60))
    print(f"  speakers found {CYAN(str(res.n_speakers_hyp))}/{res.n_speakers_ref} · "
          f"DER {_der_color(res.der.der)} · RTF {CYAN(f'{res.latency.rtf:.3f}')}\n")
    return 0


def _ref_names(cfg: ExperimentConfig):
    from .audio.synthetic import SCENARIOS
    return SCENARIOS[cfg.scenario]["speakers"]


def _der_color(d):
    s = f"{d*100:.2f}%"
    return GREEN(s) if d < 0.10 else (CYAN(s) if d < 0.20 else RED(s))


def _print_report(res):
    d, l = res.der, res.latency
    print(BOLD(f"\n  {res.name}  ") + DIM(f"· {res.scenario} · {res.n_speakers_hyp}/{res.n_speakers_ref} speakers"))
    print(DIM("  " + "-" * 52))
    print(f"  {'DER (total)':<24}{_der_color(d.der)}")
    print(f"  {'  missed speech':<24}{DIM(f'{d.missed*100:6.2f}%')}")
    print(f"  {'  false alarm':<24}{DIM(f'{d.false_alarm*100:6.2f}%')}")
    print(f"  {'  speaker confusion':<24}{DIM(f'{d.confusion*100:6.2f}%')}")
    print(DIM("  " + "-" * 52))
    budget = GREEN("✓ within budget") if l.within_budget else RED("✗ over budget")
    print(f"  {'RTF':<24}{CYAN(f'{l.rtf:.4f}')}")
    print(f"  {'emit latency p50/p95':<24}{CYAN(f'{l.emit_ms_p50:.0f} / {l.emit_ms_p95:.0f} ms')}  {budget}")
    print(f"  {'chunk proc p50/p95':<24}{DIM(f'{l.chunk_ms_p50:.2f} / {l.chunk_ms_p95:.2f} ms')}")
    print(DIM(f"  git {res.env['git_sha']} · python {res.env['python']}\n"))


def _cmd_eval(args):
    _print_report(run_eval(ExperimentConfig.load(args.config)))
    return 0


def _cmd_bench(args):
    cfgs = sorted(Path(args.config_dir).glob("*.yaml"))
    if not cfgs:
        print(RED(f"no configs in {args.config_dir}"))
        return 1
    print(BOLD(f"\n  {'scenario':<14}{'spk':>6}{'DER':>9}{'conf':>8}{'RTF':>9}{'p95 ms':>9}"))
    print(DIM("  " + "-" * 56))
    for c in cfgs:
        res = run_eval(ExperimentConfig.load(c))
        print(f"  {res.scenario:<14}{f'{res.n_speakers_hyp}/{res.n_speakers_ref}':>6}"
              f"{_der_color(res.der.der):>18}{DIM(f'{res.der.confusion*100:6.1f}%'):>16}"
              f"{CYAN(f'{res.latency.rtf:7.3f}')}{CYAN(f'{res.latency.emit_ms_p95:7.0f}')}")
    print()
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="streamdiarize", description="Low-latency streaming multi-talker diarization.")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("stream", help="print a live speaker-attributed transcript")
    ps.add_argument("--config", required=True)
    ps.set_defaults(func=_cmd_stream)

    pe = sub.add_parser("eval", help="DER + latency report for one config")
    pe.add_argument("--config", required=True)
    pe.set_defaults(func=_cmd_eval)

    pb = sub.add_parser("bench", help="all scenarios")
    pb.add_argument("--config-dir", default="configs")
    pb.set_defaults(func=_cmd_bench)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
