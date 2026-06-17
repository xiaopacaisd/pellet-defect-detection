"""
核燃料芯块缺陷检测 - anomalib 对比实验脚本
对比: PatchCore(迁移学习) / PaDiM / WinCLIP(多模态大模型, zero/few-shot)

用法:
    python run_experiment.py --model patchcore
    python run_experiment.py --model winclip --kshot 0
    python run_experiment.py --model padim
"""
import argparse
import json
import time
from pathlib import Path

import torch

# --- Windows 补丁: anomalib 建 'latest' 软链在中文Win上报 WinError 1314/5, 直接替换为不用软链的版本 ---
from pathlib import Path as _Path
import anomalib.utils.path as _ap
import anomalib.engine.engine as _eng
def _versioned_dir_nosymlink(root):
    root = _Path(root)
    root.mkdir(parents=True, exist_ok=True)
    versions = [int(p.name[1:]) for p in root.glob("v*") if p.name[1:].isdigit()]
    new = root / f"v{max(versions) + 1 if versions else 0}"
    new.mkdir(parents=True, exist_ok=True)
    return new
_ap.create_versioned_dir = _versioned_dir_nosymlink
_eng.create_versioned_dir = _versioned_dir_nosymlink
# 用 TQDM 替换 Rich 进度条/摘要(Rich在GBK终端打印•会崩)
from lightning.pytorch.callbacks import TQDMProgressBar, ModelSummary
_eng.RichProgressBar = TQDMProgressBar
_eng.RichModelSummary = ModelSummary

from anomalib.data import Folder
from anomalib.engine import Engine
from anomalib.models import Patchcore, Padim, WinClip

# ---- 路径 ----
PELLET_ROOT = r"E:\Code\zhaoqingtao\zqtlab\anomalib\datasets\pellet3_gt100_enhance"
OUT_DIR = Path(r"E:\Code\XCY\results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_datamodule(image_size, batch=8):
    return Folder(
        name="pellet",
        root=PELLET_ROOT,
        normal_dir="train/good",
        abnormal_dir="test/defect",
        normal_test_dir="test/good",
        mask_dir="ground_truth/defect",
        image_size=image_size,
        train_batch_size=batch,
        eval_batch_size=batch,
        num_workers=0,          # Windows 下用 0 避免多进程问题
        task="segmentation",
        val_split_mode="same_as_test",  # 验证集=测试集, 保留完整150张test评估
        seed=42,
    )


def build_model(name, kshot):
    name = name.lower()
    if name == "patchcore":
        return Patchcore(backbone="wide_resnet50_2",
                         layers=["layer2", "layer3"],
                         coreset_sampling_ratio=0.1)
    if name == "padim":
        return Padim(backbone="resnet18",
                     layers=["layer1", "layer2", "layer3"])
    if name == "winclip":
        # class_name 用于构造 CLIP 文本提示 (a photo of a {class_name})
        return WinClip(class_name="pellet", k_shot=kshot)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kshot", type=int, default=0, help="WinCLIP few-shot 参考样本数")
    ap.add_argument("--imgsz", type=int, default=256)
    args = ap.parse_args()

    image_size = (args.imgsz, args.imgsz)
    print(f"[INFO] model={args.model} imgsz={image_size} cuda={torch.cuda.is_available()}")

    dm = build_datamodule(image_size)
    model = build_model(args.model, args.kshot)

    tag = args.model + (f"_k{args.kshot}" if args.model.lower() == "winclip" else "")
    engine = Engine(default_root_dir=str(OUT_DIR / tag),
                    accelerator="gpu", devices=1)

    t0 = time.time()
    engine.fit(model=model, datamodule=dm)
    fit_t = time.time() - t0

    t1 = time.time()
    results = engine.test(model=model, datamodule=dm)
    test_t = time.time() - t1

    out = {
        "model": tag,
        "image_size": image_size,
        "fit_seconds": round(fit_t, 1),
        "test_seconds": round(test_t, 1),
        "metrics": results,
    }
    out_file = OUT_DIR / f"metrics_{tag}.json"
    out_file.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n===== RESULT [{tag}] =====")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"fit={fit_t:.1f}s test={test_t:.1f}s -> {out_file}")


if __name__ == "__main__":
    main()
