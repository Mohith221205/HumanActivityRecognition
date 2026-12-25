"""Command line: python -m har <command>"""

import argparse
import logging
import sys


def cmd_serve(args):
    from . import sources
    from .engine import Engine
    from .server import create_app
    from .training import load_model

    bundle = load_model()
    if args.demo:
        frames = sources.replay_frames(_demo_sessions(bundle["activities"]))
        mode = "demo"
    elif args.video:
        frames, mode = sources.video_frames(args.video), "video"
    else:
        frames, mode = sources.camera_frames(args.camera), "camera"
    engine = Engine(frames, bundle, mirror=mode == "camera", can_record=mode == "camera").start()
    print(f"Dashboard: http://localhost:{args.port}  (Ctrl+C to stop)")
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    try:
        create_app(engine, bundle, mode).run(host="127.0.0.1", port=args.port, threaded=True)
    finally:
        engine.stop()


def _demo_sessions(activities):
    """The longest recording of each activity."""
    from .data import load_all

    longest = {}
    for s in load_all():
        if s.activity in activities and s.seconds > longest.get(s.activity, s).seconds - 1e-9:
            longest[s.activity] = s
    if not longest:
        raise RuntimeError("No recordings to replay.")
    return [longest[a] for a in sorted(longest)]


def _dataset():
    from .data import load_all
    from .training import Dataset

    dataset = Dataset(load_all())
    skipped = [n for n, (used, possible) in dataset.coverage.items() if possible and not used]
    if skipped:
        print("Skipped, body not in view:", ", ".join(skipped))
    if dataset.too_small:
        print("Skipped, too little data:", ", ".join(dataset.too_small))
    return dataset


def _report(name, r):
    print(f"\n{name}: {r['accuracy']:.1%} on held-out data "
          f"({r['windows']} windows, {len(r['per_recording'])} recordings)")
    print(f"  {'activity':<14}{'precision':>10}{'recall':>9}{'windows':>9}")
    for a, m in r["per_activity"].items():
        print(f"  {a:<14}{m['precision']:>10.1%}{m['recall']:>9.1%}{m['windows']:>9}")
    worst = min(r["per_recording"].items(), key=lambda kv: kv[1]["accuracy"])
    print(f"  weakest recording: {worst[0]} at {worst[1]['accuracy']:.1%}")
    if r["untested"]:
        print(f"  untested, only one recording: {', '.join(r['untested'])}")


def cmd_evaluate(args):
    from .training import evaluate

    for name, result in evaluate(_dataset(), args.models).items():
        _report(name, result)


def cmd_train(args):
    from .training import MODEL_PATH, evaluate, train

    dataset = _dataset()
    metrics = evaluate(dataset, [args.model])[args.model]
    _report(args.model, metrics)
    train(dataset, args.model, metrics)
    print(f"\nTrained on all {len(dataset.sessions)} recordings and saved {MODEL_PATH}")


def cmd_sessions(args):
    from .data import load_all

    for s in load_all():
        print(f"{s.name:<45}{s.activity:<14}{s.person:<14}{s.seconds:>7.1f} s")


def cmd_import(args):
    import numpy as np

    from .data import Session, new_session_name, save_session
    from .sources import video_frames

    frames = [(f.time, f.keypoints, f.aspect) for f in video_frames(args.video, realtime=False)]
    found = [f for f in frames if f[1] is not None]
    if not found:
        raise RuntimeError("Nobody was found in that video.")
    session = Session(new_session_name(args.activity, args.person), args.activity.strip().lower(),
                      np.array([f[1] for f in found]), np.array([f[0] for f in found]),
                      found[0][2], args.person)
    print(f"Found a person in {len(found)} of {len(frames)} frames. Saved {save_session(session)}")


def main(argv=None):
    from .training import CANDIDATES, DEFAULT_MODELS

    parser = argparse.ArgumentParser(prog="har", description="Human activity recognition")
    commands = parser.add_subparsers(required=True, metavar="command")

    p = commands.add_parser("serve", help="open the live dashboard")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0, help="camera number (default 0)")
    source.add_argument("--video", help="use a video file instead of the camera")
    source.add_argument("--demo", action="store_true", help="replay recordings, no camera needed")
    p.add_argument("--port", type=int, default=5000)
    p.set_defaults(run=cmd_serve)

    p = commands.add_parser("evaluate", help="compare models on held-out recordings")
    p.add_argument("--models", nargs="+", choices=list(CANDIDATES), default=DEFAULT_MODELS,
                   help="temporal-cnn needs PyTorch")
    p.set_defaults(run=cmd_evaluate)

    p = commands.add_parser("train", help="evaluate, then train on everything and save")
    p.add_argument("--model", choices=list(CANDIDATES), default="random-forest")
    p.set_defaults(run=cmd_train)

    commands.add_parser("sessions", help="list recordings").set_defaults(run=cmd_sessions)

    p = commands.add_parser("import-video", help="add a video of one activity as a recording")
    p.add_argument("video")
    p.add_argument("--activity", required=True)
    p.add_argument("--person", required=True)
    p.set_defaults(run=cmd_import)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except KeyboardInterrupt:
        pass
    except (RuntimeError, ValueError, OSError) as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    main()
