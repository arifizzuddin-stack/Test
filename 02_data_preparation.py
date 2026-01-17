"""
02_data_preparation.py - Data Cleaning and Splitting
Role: Data Engineer
"""

import os
import shutil
import random
from PIL import Image
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

RAW_DIR = 'data/raw'
PROCESSED_DIR = 'data/processed'
FRUIT_CLASSES = ['apple', 'orange', 'banana', 'mango', 'strawberry']
IMAGE_SIZE = (224, 224)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
MAX_IMAGES_PER_CLASS = 2000
RANDOM_SEED = 42


def create_output_directories():
    print("\n" + "="*60)
    print("STEP 1: Creating output directories")
    print("="*60)
    
    splits = ['train', 'val', 'test']
    
    for split in splits:
        for fruit in FRUIT_CLASSES:
            dir_path = os.path.join(PROCESSED_DIR, split, fruit)
            os.makedirs(dir_path, exist_ok=True)
    
    print(f"  ✓ Created directory structure in: {PROCESSED_DIR}/")
    print(f"    ├── train/ ({TRAIN_RATIO*100:.0f}%)")
    print(f"    ├── val/   ({VAL_RATIO*100:.0f}%)")
    print(f"    └── test/  ({TEST_RATIO*100:.0f}%)")


def is_valid_image(image_path):
    try:
        with Image.open(image_path) as img:
            img.verify()
        with Image.open(image_path) as img:
            img.load()
        return True
    except Exception:
        return False


def resize_and_save_image(src_path, dst_path, size):
    try:
        with Image.open(src_path) as img:
            if img.mode != 'RGB':
                img = img.convert('RGB')
            img_resized = img.resize(size, Image.LANCZOS)
            img_resized.save(dst_path, 'JPEG', quality=95)
        return True
    except Exception:
        return False


def get_image_files(directory):
    image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp'}
    files = []
    
    if not os.path.exists(directory):
        return files
    
    for filename in os.listdir(directory):
        ext = os.path.splitext(filename)[1].lower()
        if ext in image_extensions:
            files.append(os.path.join(directory, filename))
    
    return files


def clean_and_validate_images():
    print("\n" + "="*60)
    print("STEP 2: Validating and cleaning images")
    print("="*60)
    
    stats = {}
    
    for fruit in FRUIT_CLASSES:
        raw_fruit_dir = os.path.join(RAW_DIR, fruit)
        image_files = get_image_files(raw_fruit_dir)
        
        valid_images = []
        invalid_count = 0
        
        print(f"\n  Checking {fruit} images...")
        
        for img_path in tqdm(image_files, desc=f"    {fruit}", leave=False):
            if is_valid_image(img_path):
                valid_images.append(img_path)
            else:
                invalid_count += 1
                try:
                    os.remove(img_path)
                except:
                    pass
        
        stats[fruit] = {
            'total': len(image_files),
            'valid': len(valid_images),
            'removed': invalid_count,
            'valid_files': valid_images
        }
        
        print(f"    ✓ {fruit}: {len(valid_images)} valid, {invalid_count} removed")
    
    return stats


def split_dataset(stats):
    print("\n" + "="*60)
    print("STEP 3: Splitting dataset into train/val/test")
    print("="*60)
    
    random.seed(RANDOM_SEED)
    split_stats = {}
    
    for fruit in FRUIT_CLASSES:
        valid_files = stats[fruit]['valid_files']
        random.shuffle(valid_files)
        
        if len(valid_files) > MAX_IMAGES_PER_CLASS:
            valid_files = valid_files[:MAX_IMAGES_PER_CLASS]
            print(f"  {fruit.capitalize()}: Limited to {MAX_IMAGES_PER_CLASS} images")
        
        total = len(valid_files)
        train_end = int(total * TRAIN_RATIO)
        val_end = train_end + int(total * VAL_RATIO)
        
        train_files = valid_files[:train_end]
        val_files = valid_files[train_end:val_end]
        test_files = valid_files[val_end:]
        
        split_stats[fruit] = {
            'train': len(train_files),
            'val': len(val_files),
            'test': len(test_files),
            'files': {'train': train_files, 'val': val_files, 'test': test_files}
        }
        
        print(f"  {fruit.capitalize():12s}: train={len(train_files):4d}, val={len(val_files):4d}, test={len(test_files):4d}")
    
    return split_stats


def process_and_copy_images(split_stats):
    print("\n" + "="*60)
    print("STEP 4: Processing and copying images")
    print("="*60)
    
    processed_stats = {}
    
    for fruit in FRUIT_CLASSES:
        print(f"\n  Processing {fruit} images...")
        processed_stats[fruit] = {'train': 0, 'val': 0, 'test': 0}
        
        for split in ['train', 'val', 'test']:
            files = split_stats[fruit]['files'][split]
            dst_dir = os.path.join(PROCESSED_DIR, split, fruit)
            
            for i, src_path in enumerate(tqdm(files, desc=f"    {split}", leave=False)):
                dst_filename = f"{fruit}_{split}_{i:05d}.jpg"
                dst_path = os.path.join(dst_dir, dst_filename)
                
                if resize_and_save_image(src_path, dst_path, IMAGE_SIZE):
                    processed_stats[fruit][split] += 1
        
        total = sum(processed_stats[fruit].values())
        print(f"    ✓ {fruit}: {total} images processed")
    
    return processed_stats


def print_final_summary(processed_stats):
    print("\n" + "="*60)
    print("DATASET SUMMARY")
    print("="*60)
    
    train_total = sum(stats['train'] for stats in processed_stats.values())
    val_total = sum(stats['val'] for stats in processed_stats.values())
    test_total = sum(stats['test'] for stats in processed_stats.values())
    grand_total = train_total + val_total + test_total
    
    print(f"\n  {'Class':<12} {'Train':>8} {'Val':>8} {'Test':>8} {'Total':>8}")
    print(f"  {'-'*48}")
    
    for fruit in FRUIT_CLASSES:
        stats = processed_stats[fruit]
        total = stats['train'] + stats['val'] + stats['test']
        print(f"  {fruit.capitalize():<12} {stats['train']:>8} {stats['val']:>8} {stats['test']:>8} {total:>8}")
    
    print(f"  {'-'*48}")
    print(f"  {'TOTAL':<12} {train_total:>8} {val_total:>8} {test_total:>8} {grand_total:>8}")
    
    print(f"\n  Image size: {IMAGE_SIZE[0]}x{IMAGE_SIZE[1]} pixels")
    print(f"  Output directory: {PROCESSED_DIR}/")
    
    if grand_total < 5000:
        print(f"\n  ⚠ WARNING: Only {grand_total} images processed.")
    else:
        print(f"\n  ✓ SUCCESS! Dataset is ready for training.")
        print("\n  Next step: Run 03_model_training.py to train the models.")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("DATA PREPARATION SCRIPT")
    print("Data Engineer Script - Part 2 of 2")
    print("="*60)
    print(f"\nInput directory: {RAW_DIR}")
    print(f"Output directory: {PROCESSED_DIR}")
    print(f"Image size: {IMAGE_SIZE[0]}x{IMAGE_SIZE[1]}")
    print(f"Split ratios: train={TRAIN_RATIO}, val={VAL_RATIO}, test={TEST_RATIO}")
    
    create_output_directories()
    stats = clean_and_validate_images()
    split_stats = split_dataset(stats)
    processed_stats = process_and_copy_images(split_stats)
    print_final_summary(processed_stats)
    
    print("\n" + "="*60)
    print("DATA PREPARATION COMPLETE!")
    print("="*60)
