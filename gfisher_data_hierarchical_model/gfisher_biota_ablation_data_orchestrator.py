import os
import json
import copy
import shutil
import argparse

from pycocowriter.coco_split_utils import rarity_stratified_split
from pycocowriter.cocomerge import (
    coco_remap_categories,
    coco_collapse_categories,
    coco_merge,
)

# ==========================================
# Ablation Experiment Constants
# ==========================================
# Hard-coded to document the exact experimental split in version control.
FINE_GRAINED_RATIO = 0.70
BIOTA_RATIO = 0.30
RANDOM_SEED = 42
COARSE_CATEGORY_NAME = "Biota"


def degrade_split_to_coarse_category(coco_dict: dict, target_category: str) -> dict:
    """
    Cast all categories and annotations in a COCO dictionary to a single coarse category.

    Operates on a deep copy to avoid mutating the caller's dictionary.

    Parameters
    ----------
    coco_dict : dict
        Source COCO dictionary whose annotations will be degraded.
    target_category : str
        The coarse taxonomic category name (e.g., "Biota").

    Returns
    -------
    dict
        A new COCO dictionary with all categories collapsed to `target_category`.
    """
    degraded = copy.deepcopy(coco_dict)
    categories = degraded.get("categories", [])

    if not categories:
        return degraded

    name_mapping = {cat["name"]: target_category for cat in categories}
    coco_remap_categories(degraded, name_mapping)
    coco_collapse_categories(degraded)

    # Clear any stale supercategory carried over from whichever fine-grained
    # category happened to survive the collapse.
    for cat in degraded.get("categories", []):
        if "supercategory" in cat:
            cat["supercategory"] = ""

    return degraded


def count_annotations_by_category(coco_dict: dict, category_name: str) -> int:
    """
    Count the number of annotations in a COCO dictionary matching a given category name.

    Parameters
    ----------
    coco_dict : dict
        COCO dataset dictionary.
    category_name : str
        Category name to count.

    Returns
    -------
    int
        Total annotation count for `category_name`.
    """
    target_ids = {
        cat["id"]
        for cat in coco_dict.get("categories", [])
        if cat.get("name") == category_name
    }
    if not target_ids:
        return 0
    return sum(
        1 for ann in coco_dict.get("annotations", [])
        if ann.get("category_id") in target_ids
    )


def materialize_staging_dir(
    staging_source: str,
    output_dir: str,
    train_coco_dict: dict,
    hierarchy_path: str,
) -> None:
    """
    Write a complete staging directory ready for `hierarchical_yolo/data_orchestrator.py`.

    Saves the transformed `train.json`, copies `val.json`, `test.json`, and `hierarchy.json`
    verbatim from `staging_source`, and symlinks the physical `train`, `val`, and `test`
    image vaults to avoid duplicating storage.

    Parameters
    ----------
    staging_source : str
        Path to the source GFISHER staging directory.
    output_dir : str
        Destination path for this derivative staging directory.
    train_coco_dict : dict
        The processed training split dictionary to write as `train.json`.
    hierarchy_path : str
        Path to the master `hierarchy.json` file.
    """
    os.makedirs(output_dir, exist_ok=True)

    # 1. Write the modified train.json
    train_out_path = os.path.join(output_dir, "train.json")
    with open(train_out_path, "w") as f:
        json.dump(train_coco_dict, f)
    print(f"  -> Wrote train.json ({len(train_coco_dict.get('images', []))} images, "
          f"{len(train_coco_dict.get('annotations', []))} annotations)")

    # 2. Copy val.json and test.json verbatim for apples-to-apples evaluation
    for eval_split in ("val.json", "test.json"):
        src_split = os.path.join(staging_source, eval_split)
        dst_split = os.path.join(output_dir, eval_split)
        if os.path.exists(src_split):
            shutil.copy2(src_split, dst_split)
            print(f"  -> Copied {eval_split} verbatim.")
        else:
            print(f"  -> Warning: {eval_split} not found in {staging_source}. Skipping...")

    # 3. Copy master hierarchy
    shutil.copy2(hierarchy_path, os.path.join(output_dir, "hierarchy.json"))
    print("  -> Copied hierarchy.json.")

    # 4. Symlink physical image vaults so downstream orchestrators resolve image paths
    for split_dir in ("train", "val", "test"):
        src_img_dir = os.path.abspath(os.path.join(staging_source, split_dir))
        dst_img_dir = os.path.join(output_dir, split_dir)

        if os.path.exists(src_img_dir):
            if os.path.islink(dst_img_dir):
                os.unlink(dst_img_dir)
            if not os.path.exists(dst_img_dir):
                os.symlink(src_img_dir, dst_img_dir)
                print(f"  -> Symlinked physical image vault: {split_dir}")


def main() -> None:
    """
    Executes the 70/30 Biota ablation data preparation pipeline for the GFISHER dataset.

    Phases:
    1. Validates the source staging directory and master hierarchy.
    2. Splits `train.json` into 70% fine-grained / 30% coarse-target via sequential
       rarity-stratified splitting (`sort_by_filename=True`).
    3. Casts the 30% split entirely to `"Biota"` and re-integrates it with the 70% split.
    4. Materializes two sibling staging directories (70/30 Biota-merged and 70% dropped)
       with identical `val.json`, `test.json`, `hierarchy.json`, and symlinked image vaults.
    """
    parser = argparse.ArgumentParser(
        description="GFISHER 70/30 Biota Ablation Data Orchestrator"
    )
    parser.add_argument(
        "--staging_source",
        type=str,
        required=True,
        help="Path to the output of gfisher_data_orchestrator.py (contains train/val/test.json and hierarchy.json)",
    )
    parser.add_argument(
        "--output_biota_merged",
        type=str,
        required=True,
        help="Target staging directory for the 70%% fine-grained + 30%% 'Biota' dataset",
    )
    parser.add_argument(
        "--output_dropped",
        type=str,
        required=True,
        help="Target staging directory for the 70%% fine-grained only (30%% dropped) dataset",
    )
    args = parser.parse_args()

    print("=" * 65)
    print("🧪 Initiating GFISHER 70/30 Biota Ablation Staging Pipeline")
    print(f"Staging Source:      {args.staging_source}")
    print(f"Output (70+30 Biota): {args.output_biota_merged}")
    print(f"Output (70 Dropped):  {args.output_dropped}")
    print(f"Split Ratio:         {FINE_GRAINED_RATIO:.0%} fine-grained / {BIOTA_RATIO:.0%} {COARSE_CATEGORY_NAME} (seed={RANDOM_SEED})")
    print("=" * 65)

    # ------------------------------------------
    # Phase 1: Validate Source & Load train.json
    # ------------------------------------------
    print("\n--- Phase 1: Validating Source Staging Directory ---")
    hierarchy_path = os.path.join(args.staging_source, "hierarchy.json")
    train_path = os.path.join(args.staging_source, "train.json")

    if not os.path.exists(hierarchy_path):
        raise FileNotFoundError(f"Missing master hierarchy at {hierarchy_path}")
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Missing training annotations at {train_path}")

    with open(hierarchy_path, "r") as f:
        hierarchy = json.load(f)

    all_taxa = set(hierarchy.keys()).union(set(hierarchy.values()))
    if COARSE_CATEGORY_NAME not in all_taxa:
        raise ValueError(
            f"Expected coarse category '{COARSE_CATEGORY_NAME}' was not found in {hierarchy_path}."
        )
    print(f"Verified '{COARSE_CATEGORY_NAME}' exists in master hierarchy ({len(all_taxa)} total taxa).")

    with open(train_path, "r") as f:
        train_coco_dict = json.load(f)

    orig_img_count = len(train_coco_dict.get("images", []))
    orig_ann_count = len(train_coco_dict.get("annotations", []))
    orig_biota_count = count_annotations_by_category(train_coco_dict, COARSE_CATEGORY_NAME)
    print(f"Loaded train.json: {orig_img_count} images, {orig_ann_count} annotations "
          f"({orig_biota_count} native '{COARSE_CATEGORY_NAME}').")

    # ------------------------------------------
    # Phase 2: Sequential Rarity-Stratified Split
    # ------------------------------------------
    print("\n--- Phase 2: Rarity-Stratified 70/30 Split (sort_by_filename=True) ---")
    train_70, train_30 = rarity_stratified_split(
        coco_dict=train_coco_dict,
        split_ratios=[FINE_GRAINED_RATIO, BIOTA_RATIO],
        sort_by_filename=True,  # Mitigates sequential video frame leakage across splits
        seed=RANDOM_SEED,
    )

    # Sanity check: guarantee zero image overlap between the two partitions
    ids_70 = {img["id"] for img in train_70.get("images", [])}
    ids_30 = {img["id"] for img in train_30.get("images", [])}
    overlap = ids_70.intersection(ids_30)
    if overlap:
        raise RuntimeError(f"Data integrity error: {len(overlap)} overlapping image IDs between 70% and 30% splits.")

    print(f"  -> 70% Fine-Grained Partition: {len(train_70['images'])} images, {len(train_70['annotations'])} annotations")
    print(f"  -> 30% Coarse-Target Partition: {len(train_30['images'])} images, {len(train_30['annotations'])} annotations")
    print("  -> Confirmed 0 overlapping image IDs between partitions.")

    # ------------------------------------------
    # Phase 3: Degrade 30% to 'Biota' & Re-merge
    # ------------------------------------------
    print(f"\n--- Phase 3: Degrading 30% Split to '{COARSE_CATEGORY_NAME}' & Re-integrating ---")
    train_30_biota = degrade_split_to_coarse_category(train_30, COARSE_CATEGORY_NAME)

    # Deep-copy train_70 before merging because coco_merge mutates input dicts in-place,
    # and we need train_70 preserved untouched for the 70%-dropped dataset.
    train_merged = coco_merge(
        copy.deepcopy(train_70),
        copy.deepcopy(train_30_biota),
    )

    # Preserve original dataset metadata if present
    if train_coco_dict.get("info"):
        train_merged["info"] = copy.deepcopy(train_coco_dict["info"])

    merged_img_count = len(train_merged.get("images", []))
    merged_ann_count = len(train_merged.get("annotations", []))
    merged_biota_count = count_annotations_by_category(train_merged, COARSE_CATEGORY_NAME)
    dropped_biota_count = count_annotations_by_category(train_70, COARSE_CATEGORY_NAME)

    if merged_img_count != orig_img_count or merged_ann_count != orig_ann_count:
        print(
            f"  -> Warning: Merged counts ({merged_img_count} imgs, {merged_ann_count} anns) "
            f"differ from source ({orig_img_count} imgs, {orig_ann_count} anns)."
        )

    print(f"  -> Merged Dataset:  {merged_img_count} images, {merged_ann_count} annotations "
          f"({merged_biota_count} '{COARSE_CATEGORY_NAME}' annotations; "
          f"+{merged_biota_count - dropped_biota_count} degraded from 30% split)")
    print(f"  -> Dropped Dataset: {len(train_70['images'])} images, {len(train_70['annotations'])} annotations "
          f"({dropped_biota_count} native '{COARSE_CATEGORY_NAME}' annotations)")

    # ------------------------------------------
    # Phase 4: Materialize Both Staging Directories
    # ------------------------------------------
    print("\n--- Phase 4: Materializing Derivative Staging Directories ---")
    print(f"\n[1/2] Materializing 70/30 Biota-Merged Staging Directory: {args.output_biota_merged}")
    materialize_staging_dir(
        staging_source=args.staging_source,
        output_dir=args.output_biota_merged,
        train_coco_dict=train_merged,
        hierarchy_path=hierarchy_path,
    )

    print(f"\n[2/2] Materializing 70% Dropped Staging Directory: {args.output_dropped}")
    materialize_staging_dir(
        staging_source=args.staging_source,
        output_dir=args.output_dropped,
        train_coco_dict=train_70,
        hierarchy_path=hierarchy_path,
    )

    print("\n" + "=" * 65)
    print("✅ GFISHER Biota Ablation Staging Complete!")
    print(f"  1. 70/30 Biota-Merged: {args.output_biota_merged}")
    print(f"  2. 70% Dropped:        {args.output_dropped}")
    print("Next step: Pass each directory to hierarchical_yolo/data_orchestrator.py")
    print("=" * 65)


if __name__ == "__main__":
    main()
