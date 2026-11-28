from __future__ import annotations

import argparse
from pathlib import Path

import torch

from consensusalign import ConsensusAlign
from consensusalign.data import read_manifest, read_tensor


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check ConsensusAlign-OVSS inputs before feature extraction.")
    parser.add_argument("--train-manifest", type=Path, default=Path("configs/coco_train.json"))
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args(argv)

    print(f"torch={torch.__version__}")
    print(f"cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"cuda:{i}={torch.cuda.get_device_name(i)}")
    print(f"data_root={args.data_root.resolve()} exists={args.data_root.exists()}")
    manifest = read_manifest(args.train_manifest)
    for modality in ("vision", "text"):
        for name, spec in manifest[modality].items():
            x = read_tensor(spec["path"])
            print(f"{modality}.{name}: shape={tuple(x.shape)} dtype={x.dtype} path={spec['path']}")
    if args.model:
        model = ConsensusAlign.load(args.model)
        print(f"checkpoint={args.model.resolve()}")
        print(f"seed={model.state.get('seed')}")
        print(f"vision_encoders={list(model.state['vision']['factors'])}")
        print(f"text_encoders={list(model.state['text']['factors'])}")
        print(f"saved_rows={bool(model.state.get('rows'))}")
    print("Input check complete.")


if __name__ == "__main__":
    main()
