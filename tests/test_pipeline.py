"""End-to-end verification test for the PatchCore-inspired pipeline on Bottle."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image

from src.config import DATASET_ROOT, MODELS_DIR, RESULTS_DIR, PatchCoreConfig
from src.dataset import MVTecDataset, discover_categories, get_category_stats
from src.evaluation import evaluate_detector
from src.patchcore import PatchCoreDetector
from src.utils import get_device_info


def main() -> None:
    print("1. Device info:", get_device_info())

    categories = discover_categories(DATASET_ROOT)
    print("2. Discovered categories:", categories)
    assert "bottle" in categories, "Bottle category must exist in dataset!"

    stats = get_category_stats("bottle", DATASET_ROOT)
    print("3. Bottle stats:", stats)
    assert stats["train_good_count"] > 0
    assert stats["test_total_count"] > 0

    train_ds = MVTecDataset("bottle", split="train", image_size=224)
    test_ds = MVTecDataset("bottle", split="test", image_size=224)
    sample = train_ds[0]
    assert sample["image"].shape == (3, 224, 224)
    assert sample["mask"].shape == (224, 224)
    print("4. Dataset sample shapes verified:", sample["image"].shape, sample["mask"].shape)

    config = PatchCoreConfig(
        image_size=224,
        batch_size=16,
        coreset_ratio=0.10,
        max_memory_samples=25000,
        threshold_percentile=99.0,
    )
    detector = PatchCoreDetector(config=config)
    patches, spatial_shape = detector.feature_extractor(
        sample["image"].unsqueeze(0).to(detector.device)
    )
    print("5. Feature extractor output:", patches.shape, "spatial:", spatial_shape)
    assert patches.ndim == 3 and patches.shape[2] == 384

    print("6. Fitting memory bank on bottle train/good...")
    fit_info = detector.fit(train_ds)
    print("   Fit summary:", fit_info)
    assert detector.is_fitted

    model_path = detector.save(MODELS_DIR / "bottle_patchcore.pt")
    print("7. Saved model to:", model_path)
    assert model_path.exists()

    loaded_detector = PatchCoreDetector.load(model_path)
    assert loaded_detector.is_fitted
    assert len(loaded_detector.memory_bank) == len(detector.memory_bank)
    print("8. Loaded model verified. Memory bank size:", len(loaded_detector.memory_bank))

    # Single-image PIL inference test
    defect_img_path = DATASET_ROOT / "bottle" / "test" / "broken_large" / "000.png"
    with Image.open(defect_img_path) as img:
        pred = loaded_detector.predict_pil(img)
    print(
        "9. Single image prediction:",
        pred["prediction_label"],
        f"score={pred['anomaly_score']:.4f}",
        f"threshold={pred['threshold']:.4f}",
        "map shape:",
        pred["anomaly_map"].shape,
        "orig map shape:",
        pred["anomaly_map_original"].shape,
    )
    assert pred["anomaly_map"].shape == (224, 224)

    print("10. Running full test-set evaluation on bottle...")
    eval_res = evaluate_detector(
        loaded_detector,
        category="bottle",
        dataset_root=DATASET_ROOT,
        results_dir=RESULTS_DIR,
        save_visuals=True,
    )
    print(
        f"    Image AUROC: {eval_res['image_auroc']:.4f} | "
        f"Precision: {eval_res['image_precision']:.4f} | "
        f"Recall: {eval_res['image_recall']:.4f} | "
        f"F1: {eval_res['image_f1']:.4f}"
    )
    print(
        f"    Pixel AUROC: {eval_res['pixel_auroc']:.4f} | "
        f"Precision: {eval_res['pixel_precision']:.4f} | "
        f"Recall: {eval_res['pixel_recall']:.4f} | "
        f"F1: {eval_res['pixel_f1']:.4f}"
    )
    print("    Confusion Matrix:", eval_res["confusion_matrix"])
    print("    Saved visuals:", len(eval_res["saved_visuals"]))
    print("ALL PIPELINE CHECKS PASSED!")


if __name__ == "__main__":
    main()
