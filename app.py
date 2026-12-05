import os
import numpy as np
from collections import defaultdict
from PIL import Image

# ======================================================================
# STEP 1: LOADING DATASET
# ======================================================================

# ── CONFIG ──────────────────────────────────────────────────────────────
BASE_PATH  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Q1_sign", "sign_data")
TRAIN_PATH = os.path.join(BASE_PATH, "train")
TEST_PATH  = os.path.join(BASE_PATH, "test")

# ======================================================================
print("=" * 70)
print("STEP 1: LOADING DATASET")
print("=" * 70)


# ── BUILD GLOBAL CLASS MAPPING (train + test combined) ──────────────────
print("\nCreating global class mapping from all folders...")

all_classes = set()
for split_path in [TRAIN_PATH, TEST_PATH]:
    for folder in sorted(os.listdir(split_path)):
        if os.path.isdir(os.path.join(split_path, folder)):
            all_classes.add(folder)

# Sorted global mapping: folder_name → global class index
global_class_map = {cls: idx for idx, cls in enumerate(sorted(all_classes))}

print(f"Total unique classes across train and test: {len(global_class_map)}")


# ── HELPER: load one split ───────────────────────────────────────────────
def load_split(split_path, global_map):
    """
    Load all images from a split folder.
    Returns:
        images      : list of np.ndarray (H, W, C)  – raw, unresized
        labels      : list of int  (global class index)
        class_names : dict {global_idx: folder_name}  for classes found here
        per_class   : dict {global_idx: count}
    """
    images, labels = [], []
    class_names    = {}
    per_class      = defaultdict(int)

    for folder in sorted(os.listdir(split_path)):
        folder_path = os.path.join(split_path, folder)
        if not os.path.isdir(folder_path):
            continue

        cls_idx = global_map[folder]
        class_names[cls_idx] = folder

        for fname in os.listdir(folder_path):
            fpath = os.path.join(folder_path, fname)
            try:
                img = np.array(Image.open(fpath).convert("RGB"))
            except Exception:
                continue
            images.append(img)
            labels.append(cls_idx)
            per_class[cls_idx] += 1

    return images, labels, class_names, per_class


# ── LOAD TRAIN ───────────────────────────────────────────────────────────
print(f"\nLoading dataset from: sign_data\\train")
train_images, train_labels, train_class_names, train_per_class = load_split(
    TRAIN_PATH, global_class_map
)
print(f"Number of classes: {len(train_class_names)}")
print(f"Total images loaded: {len(train_images)}")

# ── LOAD TEST ────────────────────────────────────────────────────────────
print(f"\nLoading dataset from: sign_data\\test")
test_images, test_labels, test_class_names, test_per_class = load_split(
    TEST_PATH, global_class_map
)
print(f"Number of classes: {len(test_class_names)}")
print(f"Total images loaded: {len(test_images)}")

# ── SUMMARY ──────────────────────────────────────────────────────────────
print(f"\nTraining set: {len(train_images)} images")
print(f"Test set: {len(test_images)} images")
print(f"Number of training classes: {len(train_class_names)}")
print(f"Number of test classes: {len(test_class_names)}")
print(f"Image shape (example): {train_images[0].shape}")

sample_shapes = [train_images[i].shape for i in range(min(5, len(train_images)))]
print(f"\nSample of image shapes in dataset: {sample_shapes}")

# ======================================================================
print("\n" + "=" * 70)
print("DATASET DISTRIBUTION ANALYSIS")
print("=" * 70)

# ── TRAINING distribution ────────────────────────────────────────────────
N_SHOW = 10
print(f"\nSamples per class (Training) - First {N_SHOW}:")
for i, (cls_idx, count) in enumerate(sorted(train_per_class.items())[:N_SHOW]):
    print(f"  Class {cls_idx} ({train_class_names[cls_idx]}): {count} images")
remaining_train = len(train_per_class) - N_SHOW
if remaining_train > 0:
    print(f"  ... and {remaining_train} more classes")

# ── TEST distribution ────────────────────────────────────────────────────
print(f"\nSamples per class (Test) - First {N_SHOW}:")
for i, (cls_idx, count) in enumerate(sorted(test_per_class.items())[:N_SHOW]):
    print(f"  Class {cls_idx} ({test_class_names[cls_idx]}): {count} images")
remaining_test = len(test_per_class) - N_SHOW
if remaining_test > 0:
    print(f"  ... and {remaining_test} more classes")

print("\n✓ Dataset loaded successfully!")

# ======================================================================
print("\n" + "=" * 70)
print("TRAINING CLASSES NAMES")
print("=" * 70)
for cls_idx, folder_name in sorted(train_class_names.items()):
    print(f"{folder_name} folder to class {cls_idx}")

# ======================================================================
print("\n" + "=" * 70)
print("TESTING CLASSES NAMES")
print("=" * 70)
for cls_idx, folder_name in sorted(test_class_names.items()):
    print(f"{folder_name} folder to class {cls_idx}")

# ======================================================================
print("\n" + "=" * 70)
print(f"Total Training Classes: {len(train_class_names)}")
print(f"Total Testing Classes: {len(test_class_names)}")
print(f"Total Global Classes: {len(global_class_map)}")
print("=" * 70)

# ── STORE for next chunks ────────────────────────────────────────────────
# All variables below are available globally in the notebook:
#   train_images, train_labels, train_class_names, train_per_class
#   test_images,  test_labels,  test_class_names,  test_per_class
#   global_class_map

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import defaultdict

# ======================================================================
# STEP 2: VISUALIZATION
# ======================================================================
# NOTE: Assumes Chunk 1 has been run — the following variables must exist:
#   train_images, train_labels, train_class_names, train_per_class
#   test_images,  test_labels,  test_class_names,  test_per_class
#   global_class_map

print("=" * 70)
print("STEP 2: VISUALIZATION")
print("=" * 70)

# ──────────────────────────────────────────────────────────────────────
# 2.1  SAMPLE IMAGES — Genuine vs Forged side by side
# ──────────────────────────────────────────────────────────────────────
print("\n[2.1] Plotting sample genuine vs forged signatures...")

# Collect one genuine and one forged image for the first 6 signer IDs
def get_genuine_forged_pairs(images, labels, class_names, n_pairs=6):
    """Return list of (genuine_img, forged_img, signer_id) tuples."""
    # Group images by class index
    class_to_imgs = defaultdict(list)
    for img, lbl in zip(images, labels):
        class_to_imgs[lbl].append(img)

    pairs = []
    seen_signers = set()
    for cls_idx in sorted(class_names.keys()):
        folder = class_names[cls_idx]
        if folder.endswith("_forg"):
            continue                       # skip forged — we pair below
        signer_id = folder
        # find the matching forged class
        forg_folder = signer_id + "_forg"
        forg_idx    = None
        for k, v in class_names.items():
            if v == forg_folder:
                forg_idx = k
                break
        if forg_idx is None:
            continue
        if signer_id in seen_signers:
            continue
        seen_signers.add(signer_id)

        gen_imgs  = class_to_imgs[cls_idx]
        forg_imgs = class_to_imgs[forg_idx]
        if len(gen_imgs) == 0 or len(forg_imgs) == 0:
            continue
        pairs.append((gen_imgs[0], forg_imgs[0], signer_id))
        if len(pairs) == n_pairs:
            break
    return pairs

pairs = get_genuine_forged_pairs(train_images, train_labels, train_class_names, n_pairs=6)

fig, axes = plt.subplots(2, 6, figsize=(20, 6))
fig.suptitle("Sample Signatures: Genuine (Top) vs Forged (Bottom)",
             fontsize=16, fontweight='bold', y=1.02)

for col, (gen_img, forg_img, signer_id) in enumerate(pairs):
    axes[0, col].imshow(gen_img, cmap='gray')
    axes[0, col].set_title(f"Genuine\nSigner {signer_id}", fontsize=9, color='green')
    axes[0, col].axis('off')

    axes[1, col].imshow(forg_img, cmap='gray')
    axes[1, col].set_title(f"Forged\nSigner {signer_id}", fontsize=9, color='red')
    axes[1, col].axis('off')

plt.tight_layout()
plt.savefig("viz_01_genuine_vs_forged.png", dpi=150, bbox_inches='tight')
plt.show()
print("   ✓ Saved: viz_01_genuine_vs_forged.png")


# ──────────────────────────────────────────────────────────────────────
# 2.2  CLASS DISTRIBUTION — Training set bar chart
# ──────────────────────────────────────────────────────────────────────
print("\n[2.2] Plotting class distribution (train)...")

sorted_train = sorted(train_per_class.items())   # [(cls_idx, count), ...]
cls_indices  = [x[0] for x in sorted_train]
cls_counts   = [x[1] for x in sorted_train]
cls_labels   = [train_class_names[x[0]] for x in sorted_train]

# Colour: genuine = steelblue, forged = tomato
bar_colors = ['tomato' if '_forg' in train_class_names[idx] else 'steelblue'
              for idx in cls_indices]

fig, ax = plt.subplots(figsize=(22, 5))
bars = ax.bar(range(len(cls_indices)), cls_counts, color=bar_colors, edgecolor='white', linewidth=0.4)
ax.set_xticks(range(len(cls_indices)))
ax.set_xticklabels(cls_labels, rotation=90, fontsize=6)
ax.set_xlabel("Class (folder name)", fontsize=12)
ax.set_ylabel("Number of Images",    fontsize=12)
ax.set_title("Training Set — Images per Class  (🔵 Genuine | 🔴 Forged)",
             fontsize=14, fontweight='bold')
ax.grid(axis='y', linestyle='--', alpha=0.5)

# Legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='steelblue', label='Genuine'),
                   Patch(facecolor='tomato',    label='Forged')]
ax.legend(handles=legend_elements, fontsize=11)

plt.tight_layout()
plt.savefig("viz_02_class_distribution_train.png", dpi=150, bbox_inches='tight')
plt.show()
print("   ✓ Saved: viz_02_class_distribution_train.png")


# ──────────────────────────────────────────────────────────────────────
# 2.3  GENUINE vs FORGED COUNT — pie charts for train & test
# ──────────────────────────────────────────────────────────────────────
print("\n[2.3] Plotting genuine vs forged split (pie charts)...")

def count_gen_forg(per_class, class_names):
    genuine_count = forged_count = 0
    for cls_idx, cnt in per_class.items():
        if '_forg' in class_names[cls_idx]:
            forged_count  += cnt
        else:
            genuine_count += cnt
    return genuine_count, forged_count

train_gen, train_forg = count_gen_forg(train_per_class, train_class_names)
test_gen,  test_forg  = count_gen_forg(test_per_class,  test_class_names)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (gen, forg, title) in zip(axes, [
        (train_gen, train_forg, f"Training Set  (n={len(train_images)})"),
        (test_gen,  test_forg,  f"Test Set  (n={len(test_images)})")]):
    wedges, texts, autotexts = ax.pie(
        [gen, forg],
        labels=['Genuine', 'Forged'],
        colors=['steelblue', 'tomato'],
        autopct='%1.1f%%',
        startangle=90,
        textprops={'fontsize': 12}
    )
    for at in autotexts:
        at.set_fontsize(12)
        at.set_fontweight('bold')
    ax.set_title(title, fontsize=13, fontweight='bold')

fig.suptitle("Genuine vs Forged Image Split", fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig("viz_03_genuine_forged_pie.png", dpi=150, bbox_inches='tight')
plt.show()
print("   ✓ Saved: viz_03_genuine_forged_pie.png")


# ──────────────────────────────────────────────────────────────────────
# 2.4  IMAGE SHAPE DISTRIBUTION — width & height histograms
# ──────────────────────────────────────────────────────────────────────
print("\n[2.4] Plotting image shape distribution...")

all_heights = [img.shape[0] for img in train_images]
all_widths  = [img.shape[1] for img in train_images]

fig, axes = plt.subplots(1, 2, figsize=(14, 4))

axes[0].hist(all_heights, bins=30, color='steelblue', edgecolor='white')
axes[0].set_title("Distribution of Image Heights (Train)", fontsize=12, fontweight='bold')
axes[0].set_xlabel("Height (pixels)")
axes[0].set_ylabel("Count")
axes[0].axvline(np.mean(all_heights), color='red', linestyle='--',
                label=f"Mean: {np.mean(all_heights):.0f}px")
axes[0].legend()

axes[1].hist(all_widths, bins=30, color='darkorange', edgecolor='white')
axes[1].set_title("Distribution of Image Widths (Train)", fontsize=12, fontweight='bold')
axes[1].set_xlabel("Width (pixels)")
axes[1].set_ylabel("Count")
axes[1].axvline(np.mean(all_widths), color='red', linestyle='--',
                label=f"Mean: {np.mean(all_widths):.0f}px")
axes[1].legend()

plt.tight_layout()
plt.savefig("viz_04_image_shape_distribution.png", dpi=150, bbox_inches='tight')
plt.show()
print("   ✓ Saved: viz_04_image_shape_distribution.png")

print(f"\n   Image Height — Min: {min(all_heights)}px | Max: {max(all_heights)}px | Mean: {np.mean(all_heights):.0f}px")
print(f"   Image Width  — Min: {min(all_widths)}px  | Max: {max(all_widths)}px  | Mean: {np.mean(all_widths):.0f}px")


# ──────────────────────────────────────────────────────────────────────
# 2.5  PIXEL INTENSITY DISTRIBUTION — average across genuine & forged
# ──────────────────────────────────────────────────────────────────────
print("\n[2.5] Plotting pixel intensity distribution...")

def sample_pixels(images, labels, class_names, kind='genuine', n_samples=200):
    """Flatten pixel values from n_samples images of given kind."""
    pixels = []
    for img, lbl in zip(images, labels):
        folder = class_names.get(lbl, '')
        is_forg = '_forg' in folder
        if kind == 'genuine' and is_forg:
            continue
        if kind == 'forged' and not is_forg:
            continue
        # Convert to grayscale: if RGB, compute luminance; otherwise use as-is
        if img.ndim == 3:
            gray = np.dot(img[...,:3], [0.299, 0.587, 0.114]).astype(np.uint8)
        else:
            gray = img
        pixels.extend(gray.flatten().tolist())
        if len(pixels) > 1_000_000:      # cap for speed
            break
    return pixels

gen_pixels  = sample_pixels(train_images, train_labels, train_class_names, 'genuine')
forg_pixels = sample_pixels(train_images, train_labels, train_class_names, 'forged')

# Compute histograms with numpy first, then plot (memory-efficient)
gen_hist, bins = np.histogram(gen_pixels, bins=64, range=(0, 255), density=True)
forg_hist, _   = np.histogram(forg_pixels, bins=64, range=(0, 255), density=True)
bin_centers = (bins[:-1] + bins[1:]) / 2

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(bin_centers, gen_hist,  color='steelblue', linewidth=2, label='Genuine', alpha=0.7)
ax.plot(bin_centers, forg_hist, color='tomato',    linewidth=2, label='Forged',  alpha=0.7)
ax.fill_between(bin_centers, gen_hist,  alpha=0.3, color='steelblue')
ax.fill_between(bin_centers, forg_hist, alpha=0.3, color='tomato')
ax.set_title("Pixel Intensity Distribution — Genuine vs Forged (Grayscale)",
             fontsize=13, fontweight='bold')
ax.set_xlabel("Pixel Intensity (0–255)")
ax.set_ylabel("Density")
ax.legend(fontsize=12)
ax.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig("viz_05_pixel_intensity.png", dpi=150, bbox_inches='tight')
plt.show()
print("   ✓ Saved: viz_05_pixel_intensity.png")


# ──────────────────────────────────────────────────────────────────────
# 2.6  TRAIN vs TEST CLASS OVERLAP
# ──────────────────────────────────────────────────────────────────────
print("\n[2.6] Plotting Train vs Test class overlap...")

train_folders = set(train_class_names.values())
test_folders  = set(test_class_names.values())
only_train    = train_folders - test_folders
only_test     = test_folders  - train_folders
both          = train_folders & test_folders

fig, ax = plt.subplots(figsize=(7, 5))
venn_data = [len(only_train), len(both), len(only_test)]
venn_labels = [f"Train only\n({len(only_train)} classes)",
               f"Shared\n({len(both)} classes)",
               f"Test only\n({len(only_test)} classes)"]
colors = ['steelblue', 'mediumseagreen', 'tomato']
bars = ax.barh(venn_labels, venn_data, color=colors, edgecolor='white', height=0.5)
for bar, val in zip(bars, venn_data):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
            str(val), va='center', fontsize=13, fontweight='bold')
ax.set_xlabel("Number of Classes", fontsize=12)
ax.set_title("Class Overlap: Train vs Test", fontsize=13, fontweight='bold')
ax.set_xlim(0, max(venn_data) + 12)
ax.grid(axis='x', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig("viz_06_class_overlap.png", dpi=150, bbox_inches='tight')
plt.show()
print("   ✓ Saved: viz_06_class_overlap.png")


# ──────────────────────────────────────────────────────────────────────
# SUMMARY
# ──────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("VISUALIZATION COMPLETE")
print("=" * 70)
print("  Plots saved:")
print("    viz_01_genuine_vs_forged.png")
print("    viz_02_class_distribution_train.png")
print("    viz_03_genuine_forged_pie.png")
print("    viz_04_image_shape_distribution.png")
print("    viz_05_pixel_intensity.png")
print("    viz_06_class_overlap.png")
print(f"\n  Training  — Genuine: {train_gen} images | Forged: {train_forg} images")
print(f"  Test      — Genuine: {test_gen}  images | Forged: {test_forg}  images")
print(f"  Classes shared between train & test: {len(both)}")
print(f"  Classes only in train: {len(only_train)}")
print("=" * 70)



import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import random

# ======================================================================
# STEP 3: PREPROCESSING & AUGMENTATION
# ======================================================================
# NOTE: Assumes Chunk 1 variables are alive:
#   train_images, train_labels, train_class_names
#   test_images,  test_labels,  test_class_names
#   global_class_map

print("=" * 70)
print("STEP 3: PREPROCESSING & AUGMENTATION")
print("=" * 70)

# ──────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────
IMG_HEIGHT   = 128          # resize target height
IMG_WIDTH    = 256          # resize target width
AUG_PER_IMG  = 4           # augmented copies per original image
RANDOM_SEED  = 42

BASE_PATH    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Q1_sign", "sign_data")
AUG_TRAIN_PATH = os.path.join(BASE_PATH, "augmented_train")
AUG_TEST_PATH  = os.path.join(BASE_PATH, "augmented_test")

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ──────────────────────────────────────────────────────────────────────
# 3.1  PREPROCESSING FUNCTION
# ──────────────────────────────────────────────────────────────────────
print("\n[3.1] Defining preprocessing pipeline...")
print(f"      Target size : {IMG_HEIGHT} x {IMG_WIDTH}")
print(f"      Steps       : Resize → Grayscale → CLAHE → Normalize [0,1]")

def preprocess_image(img):
    """
    Resize → Grayscale → CLAHE (contrast enhancement) → Normalize to [0,1].
    Input : np.ndarray (H, W, 3) RGB
    Output: np.ndarray (IMG_HEIGHT, IMG_WIDTH) float32  in [0, 1]
    """
    # 1. Resize
    resized = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
    # 2. Grayscale
    gray    = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    # 3. CLAHE — improves contrast, helps VAE/GAN see stroke details
    clahe   = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    # 4. Normalize to [0, 1]
    normalized = enhanced.astype(np.float32) / 255.0
    return normalized

print("   ✓ Preprocessing function defined.")


# ──────────────────────────────────────────────────────────────────────
# 3.2  AUGMENTATION FUNCTIONS
# ──────────────────────────────────────────────────────────────────────
print("\n[3.2] Defining augmentation techniques...")
print("      Techniques  : Rotation | Scaling | Noise | Horizontal Flip |")
print("                    Brightness | Elastic Distortion | Shear")

def augment_image(img_float32):
    """
    Apply a RANDOM combination of augmentations to a preprocessed image.
    Input/Output: np.ndarray (H, W) float32 in [0, 1]
    """
    img = img_float32.copy()
    h, w = img.shape

    # ── Random Rotation (±15°) ─────────────────────────────────────────
    if random.random() > 0.3:
        angle  = random.uniform(-15, 15)
        M      = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        img    = cv2.warpAffine(img, M, (w, h),
                                borderMode=cv2.BORDER_REFLECT_101)

    # ── Random Scaling (0.85 – 1.15) ──────────────────────────────────
    if random.random() > 0.3:
        scale  = random.uniform(0.85, 1.15)
        new_h, new_w = int(h * scale), int(w * scale)
        scaled = cv2.resize(img, (new_w, new_h))
        # crop or pad back to original size
        if scale > 1.0:
            y0 = (new_h - h) // 2
            x0 = (new_w - w) // 2
            img = scaled[y0:y0 + h, x0:x0 + w]
        else:
            pad_h = (h - new_h) // 2
            pad_w = (w - new_w) // 2
            img   = np.pad(scaled,
                           ((pad_h, h - new_h - pad_h),
                            (pad_w, w - new_w - pad_w)),
                           mode='reflect')

    # ── Gaussian Noise ────────────────────────────────────────────────
    if random.random() > 0.4:
        noise = np.random.normal(0, 0.025, img.shape).astype(np.float32)
        img   = np.clip(img + noise, 0.0, 1.0)

    # ── Horizontal Flip ───────────────────────────────────────────────
    if random.random() > 0.5:
        img = cv2.flip(img, 1)

    # ── Brightness / Contrast Jitter ─────────────────────────────────
    if random.random() > 0.4:
        alpha = random.uniform(0.8, 1.2)    # contrast
        beta  = random.uniform(-0.05, 0.05) # brightness
        img   = np.clip(alpha * img + beta, 0.0, 1.0)

    # ── Shear ─────────────────────────────────────────────────────────
    if random.random() > 0.5:
        shear = random.uniform(-0.1, 0.1)
        M_shear = np.float32([[1, shear, 0],
                               [0, 1,     0]])
        img = cv2.warpAffine(img, M_shear, (w, h),
                             borderMode=cv2.BORDER_REFLECT_101)

    # ── Elastic Distortion (light) ────────────────────────────────────
    if random.random() > 0.6:
        alpha_e = random.uniform(4, 8)
        sigma_e = 3.0
        dx = cv2.GaussianBlur(
            (np.random.rand(h, w) * 2 - 1).astype(np.float32),
            (0, 0), sigma_e) * alpha_e
        dy = cv2.GaussianBlur(
            (np.random.rand(h, w) * 2 - 1).astype(np.float32),
            (0, 0), sigma_e) * alpha_e
        x_coords, y_coords = np.meshgrid(np.arange(w), np.arange(h))
        map_x = np.clip(x_coords + dx, 0, w - 1).astype(np.float32)
        map_y = np.clip(y_coords + dy, 0, h - 1).astype(np.float32)
        img   = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT_101)

    return img.astype(np.float32)

print("   ✓ Augmentation functions defined.")


# ──────────────────────────────────────────────────────────────────────
# 3.3  VISUALIZE AUGMENTATION PIPELINE
# ──────────────────────────────────────────────────────────────────────
print("\n[3.3] Visualizing augmentation pipeline on sample images...")

# Pick one genuine and one forged sample
sample_genuine_img = None
sample_forged_img  = None
for img, lbl in zip(train_images, train_labels):
    fname = train_class_names.get(lbl, '')
    if sample_genuine_img is None and '_forg' not in fname:
        sample_genuine_img = img
    if sample_forged_img is None and '_forg' in fname:
        sample_forged_img = img
    if sample_genuine_img is not None and sample_forged_img is not None:
        break

fig, axes = plt.subplots(2, 6, figsize=(22, 7))
fig.suptitle("Augmentation Pipeline — Genuine (Top) & Forged (Bottom)",
             fontsize=15, fontweight='bold')

for row, (raw_img, label) in enumerate([(sample_genuine_img, "Genuine"),
                                         (sample_forged_img,  "Forged")]):
    preprocessed = preprocess_image(raw_img)

    # Col 0: original
    axes[row, 0].imshow(raw_img)
    axes[row, 0].set_title(f"{label}\nOriginal", fontsize=9,
                            color='green' if label == 'Genuine' else 'red')
    axes[row, 0].axis('off')

    # Col 1: preprocessed
    axes[row, 1].imshow(preprocessed, cmap='gray')
    axes[row, 1].set_title("Preprocessed\n(CLAHE + Norm)", fontsize=9, color='navy')
    axes[row, 1].axis('off')

    # Col 2-5: augmented versions
    aug_titles = ["Aug #1", "Aug #2", "Aug #3", "Aug #4"]
    for col in range(2, 6):
        aug = augment_image(preprocessed)
        axes[row, col].imshow(aug, cmap='gray')
        axes[row, col].set_title(aug_titles[col - 2], fontsize=9, color='darkorange')
        axes[row, col].axis('off')

plt.tight_layout()
plt.savefig("viz_07_augmentation_pipeline.png", dpi=150, bbox_inches='tight')
plt.show()
print("   ✓ Saved: viz_07_augmentation_pipeline.png")


# ──────────────────────────────────────────────────────────────────────
# 3.4  PREPROCESS ALL IMAGES (no augmentation yet — just clean arrays)
# ──────────────────────────────────────────────────────────────────────
print("\n[3.4] Preprocessing all train and test images...")

def preprocess_split(images, labels, class_names, split_name):
    proc_images = []
    proc_labels = []
    print(f"   Processing {split_name} ({len(images)} images)...")
    for img, lbl in tqdm(zip(images, labels), total=len(images),
                         desc=f"   Preprocess {split_name}", ncols=80):
        proc = preprocess_image(img)
        proc_images.append(proc)
        proc_labels.append(lbl)
    return np.array(proc_images, dtype=np.float32), np.array(proc_labels, dtype=np.int64)

X_train, y_train = preprocess_split(train_images, train_labels, train_class_names, "Train")
X_test,  y_test  = preprocess_split(test_images,  test_labels,  test_class_names,  "Test")

print(f"\n   ✓ X_train shape : {X_train.shape}  (N, H, W)")
print(f"   ✓ X_test  shape : {X_test.shape}")
print(f"   ✓ y_train shape : {y_train.shape}")
print(f"   ✓ y_test  shape : {y_test.shape}")


# ──────────────────────────────────────────────────────────────────────
# 3.5  SAVE AUGMENTED DATA TO FOLDERS
# ──────────────────────────────────────────────────────────────────────
print("\n[3.5] Saving augmented images to disk...")
print(f"      Augmented train → {AUG_TRAIN_PATH}")
print(f"      Augmented test  → {AUG_TEST_PATH}")
print(f"      Augmentations per original image : {AUG_PER_IMG}")

def save_augmented_split(images, labels, class_names,
                         out_root, aug_per_img, split_name):
    """
    For each original image:
      1. Save the preprocessed original  as  <folder>/<id>_orig.png
      2. Save aug_per_img augmented copies as  <folder>/<id>_aug_<k>.png
    Folder structure mirrors the original dataset:
      out_root/
        001/
          img0001_orig.png
          img0001_aug_0.png
          ...
        001_forg/
          ...
    """
    os.makedirs(out_root, exist_ok=True)
    total_saved = 0

    # Group images by class
    from collections import defaultdict
    class_to_data = defaultdict(list)
    for img, lbl in zip(images, labels):
        class_to_data[lbl].append(img)

    for cls_idx, raw_imgs in tqdm(class_to_data.items(),
                                   desc=f"   Saving {split_name}",
                                   ncols=80):
        folder_name = class_names[cls_idx]
        save_dir    = os.path.join(out_root, folder_name)
        os.makedirs(save_dir, exist_ok=True)

        for img_id, raw_img in enumerate(raw_imgs):
            preprocessed = preprocess_image(raw_img)

            # Save original preprocessed
            orig_path = os.path.join(save_dir, f"img{img_id:04d}_orig.png")
            cv2.imwrite(orig_path,
                        (preprocessed * 255).astype(np.uint8))
            total_saved += 1

            # Save augmented copies
            for k in range(aug_per_img):
                aug_img  = augment_image(preprocessed)
                aug_path = os.path.join(save_dir, f"img{img_id:04d}_aug_{k}.png")
                cv2.imwrite(aug_path,
                            (aug_img * 255).astype(np.uint8))
                total_saved += 1

    return total_saved

print("\n   → Saving augmented TRAIN set...")
train_saved = save_augmented_split(
    train_images, train_labels, train_class_names,
    AUG_TRAIN_PATH, AUG_PER_IMG, "Train"
)

print("\n   → Saving augmented TEST set...")
test_saved = save_augmented_split(
    test_images, test_labels, test_class_names,
    AUG_TEST_PATH, AUG_PER_IMG, "Test"
)

print(f"\n   ✓ Augmented train images saved : {train_saved}")
print(f"   ✓ Augmented test  images saved : {test_saved}")
print(f"   ✓ Total images on disk         : {train_saved + test_saved}")


# ──────────────────────────────────────────────────────────────────────
# 3.6  VERIFY SAVED FOLDER STRUCTURE
# ──────────────────────────────────────────────────────────────────────
print("\n[3.6] Verifying saved folder structure...")

def verify_saved_folders(out_root, class_names):
    folders  = sorted([f for f in os.listdir(out_root)
                        if os.path.isdir(os.path.join(out_root, f))])
    print(f"   Folders found : {len(folders)}")
    print(f"   First 5 folders:")
    for f in folders[:5]:
        count = len(os.listdir(os.path.join(out_root, f)))
        print(f"      {f}/   →  {count} images")
    print(f"      ...")

print(f"\n   augmented_train/")
verify_saved_folders(AUG_TRAIN_PATH, train_class_names)

print(f"\n   augmented_test/")
verify_saved_folders(AUG_TEST_PATH, test_class_names)


# ──────────────────────────────────────────────────────────────────────
# 3.7  BUILD AUGMENTED ARRAYS FOR TRAINING (load from disk into RAM)
# ──────────────────────────────────────────────────────────────────────
print("\n[3.7] Loading augmented dataset into memory for model training...")

def load_augmented_split(aug_root, global_map, max_images=5000):
    """Load saved augmented images back into numpy arrays with memory cap."""
    images, labels = [], []
    total_loaded = 0
    for folder in tqdm(sorted(os.listdir(aug_root)),
                       desc=f"   Loading {os.path.basename(aug_root)}",
                       ncols=80):
        folder_path = os.path.join(aug_root, folder)
        if not os.path.isdir(folder_path):
            continue
        cls_idx = global_map.get(folder, None)
        if cls_idx is None:
            continue
        for fname in sorted(os.listdir(folder_path)):
            if total_loaded >= max_images:
                break
            fpath = os.path.join(folder_path, fname)
            try:
                img = np.array(Image.open(fpath).convert('L'))
                img = img.astype(np.float32) / 255.0
                images.append(img)
                labels.append(cls_idx)
                total_loaded += 1
            except Exception:
                continue
        if total_loaded >= max_images:
            break
    return np.array(images, dtype=np.float32), np.array(labels, dtype=np.int64)

X_train_aug, y_train_aug = load_augmented_split(AUG_TRAIN_PATH, global_class_map)
X_test_aug,  y_test_aug  = load_augmented_split(AUG_TEST_PATH,  global_class_map)

print(f"\n   ✓ X_train_aug shape : {X_train_aug.shape}  ← (original + {AUG_PER_IMG} augs) × train")
print(f"   ✓ X_test_aug  shape : {X_test_aug.shape}")
print(f"   ✓ y_train_aug shape : {y_train_aug.shape}")
print(f"   ✓ y_test_aug  shape : {y_test_aug.shape}")


# ──────────────────────────────────────────────────────────────────────
# SUMMARY
# ──────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("PREPROCESSING & AUGMENTATION COMPLETE")
print("=" * 70)
print(f"  Image size             : {IMG_HEIGHT} × {IMG_WIDTH} (H × W)")
print(f"  Preprocessing steps    : Resize → Grayscale → CLAHE → Normalize")
print(f"  Augmentations per img  : {AUG_PER_IMG}  (Rotation, Scale, Noise,")
print(f"                           Flip, Brightness, Shear, Elastic)")
print(f"  Original train images  : {len(train_images)}")
print(f"  Augmented train total  : {X_train_aug.shape[0]}")
print(f"  Original test  images  : {len(test_images)}")
print(f"  Augmented test  total  : {X_test_aug.shape[0]}")
print(f"  Saved to disk:")
print(f"    → {AUG_TRAIN_PATH}")
print(f"    → {AUG_TEST_PATH}")
print("=" * 70)
print("\n  Variables ready for model chunks:")
print("    X_train_aug, y_train_aug  ← augmented train (float32, [0,1])")
print("    X_test_aug,  y_test_aug   ← augmented test  (float32, [0,1])")
print("    X_train, y_train          ← preprocessed only (no aug)")
print("    X_test,  y_test           ← preprocessed only (no aug)")
print("=" * 70)