import argparse
import json

from obr_dg.formal.protocol import prepare_protocols


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare locked source-only validation splits for formal OBR-DG experiments")
    parser.add_argument("--dataset-root", default=r"E:\OBR-DG\dataset")
    parser.add_argument("--output-root", default=r"E:\OBR-DG\formal_protocols")
    args = parser.parse_args()
    manifest = prepare_protocols(args.dataset_root, args.output_root)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
