"""Command line: `python -m agnost_pii download DIR [--onnx FILE]` (also
installed as `agnost-pii`). Downloads the pinned model into DIR, verifies the
checksums and prints the path; DIR then works offline as `model_dir` or
$AGNOST_PII_MODEL_DIR."""
import argparse
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(prog="agnost-pii", description="Agnost PII utilities")
    sub = parser.add_subparsers(dest="command", required=True)
    dl = sub.add_parser("download", help="download the pinned, checksum-verified model files")
    dl.add_argument("dir", help="target directory")
    dl.add_argument("--onnx", metavar="FILE", default=None,
                    help="also fetch an ONNX export: model.onnx, model_int8_mixed.onnx or model_int8.onnx")
    args = parser.parse_args(argv)

    from . import download_model
    path = download_model(args.dir)
    if args.onnx:
        if args.onnx not in ("model.onnx", "model_int8_mixed.onnx", "model_int8.onnx"):
            parser.error(f"unknown ONNX file {args.onnx!r}")
        download_model(args.dir, onnx_file=args.onnx)
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
