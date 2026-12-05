# Generative Models for Image Generation

This project contains three image-generation experiments in [`gans code.ipynb`](./gans%20code.ipynb):

1. **Q1 — Signature generation:** a Variational Autoencoder (VAE) and an unconditional GAN trained on signature images.
2. **Q2 — Cat/dog image generation:** a GAN trained on a local CIFAR-style image-folder dataset.
3. **Q3 — Sketch-to-photo translation:** a conditional GAN trained on paired face sketches and photos.

These are separate experiments with different datasets, model definitions, and output folders. The notebook reuses names such as `Generator` and `Discriminator`, so run cells in order and restart the kernel before switching between experiments.

## What each experiment does

### Q1: Signature Generation using VAE and GAN

**Purpose:** Explore two ways to generate signature-like images. The VAE learns a latent representation that can reconstruct and sample images; the GAN learns to generate images that its discriminator cannot distinguish from real signatures. Grayscale conversion and CLAHE emphasize signature strokes, while augmentation expands the relatively small training set.

**Input and preprocessing**

- Reads images from `Q1_sign/sign_data/train` and `Q1_sign/sign_data/test`, organized in class-named subfolders.
- The notebook's saved output reports **1,649 training images**, **500 test images**, **128 training classes**, and **42 test classes**.
- Resizes each image to **128 × 256**, converts it to grayscale, applies CLAHE contrast enhancement, and normalizes pixel values to `[0, 1]`.
- Saves the preprocessed original and four randomly augmented versions of each image. The saved notebook output reports **8,245 augmented training images** and **2,500 augmented test images**.
- The VAE and GAN train on the augmented image arrays. Although folder labels are loaded, neither model is conditioned on those labels.

**Models and training**

- **VAE:** Three convolutional encoder stages map an image to a 64-dimensional latent distribution; a decoder reconstructs the image. Training runs for 50 epochs with batch size 32. The training cell uses MSE reconstruction loss plus KL-divergence loss, with KL weight warming up over the first 10 epochs.
- **GAN:** A 64-dimensional random vector is expanded into a `1 × 128 × 256` image. A convolutional discriminator predicts real or generated. Training runs for 50 epochs with batch size 32 and binary cross-entropy losses.

**Saved notebook results**

- The VAE's lowest logged test loss was **409.2371**. At epoch 50, its logged train loss was **389.9696** and test loss was **439.0150**. Its five-sample reconstruction comparison reported mean MSE **0.013315**.
- The GAN's lowest logged **training** generator loss was **3.5328**; its epoch-50 average training generator loss was **4.6804**.
- The notebook saves generated GAN grids during training and shows VAE reconstructions and samples.

These are loss values and sample outputs, not a direct measure that generated signatures are authentic or useful. The VAE test evaluation uses the augmented test images, so its reported test loss is not based solely on untouched test examples.

**Outputs**

- Augmented images: `Q1_sign/sign_data/augmented_train/` and `Q1_sign/sign_data/augmented_test/`
- VAE weights, history, latent values, evaluation plots, reconstructions, and samples: `Q1_sign/`
- GAN weights, history, loss/accuracy plots, and per-epoch generated grids: `q1_Gans/`
- VAE/GAN comparison plot: `FAST_VAE_vs_GAN.png` in the notebook's working directory
- Dataset and augmentation visualizations: `viz_01_...png` through `viz_07_...png` in the notebook's working directory

### Q2: Cat/dog image Generation using GAN

**Purpose:** Train a separate generator to produce small RGB images from random noise. The dataset is filtered to cats and dogs to focus the experiment on two animal classes.

**Input and preprocessing**

- Reads `Q2/CIFAR-10-images-master/train/` and `test/` using an `ImageFolder` layout, then selects the `cat` and `dog` folders.
- The saved notebook output reports **10,000 training images** and **2,000 test images** across those two classes.
- GAN images are resized/cropped to **32 × 32 RGB** and normalized to `[-1, 1]`.
- Writes selected dataset indices and class mapping to `gan_datasets.pkl` in the working directory. A preprocessing cell also writes settings to `Q2/gan_state.pkl`.

**Model and training**

- A DCGAN-style generator maps 128-dimensional random noise to a `3 × 32 × 32` image.
- A Siamese discriminator compares a real image and a generated image and returns a similarity score. The GAN trains for 100 epochs with batch size 128.
- Cat/dog labels select the images, but are not passed to the generator. Generation is therefore **not class-controlled**.

**Saved notebook results**

- At epoch 100, the logged training values were discriminator loss **0.3920**, generator loss **2.0375**, and similarity **0.1096**.
- The notebook does not report a held-out image-quality score such as FID. Treat these losses and the saved samples as training diagnostics, not proof of image quality.

**Outputs**

- Dataset plots, model weights, training plots, and history: `Q2/`
- Generated sample images: `Q2/generated_images/`
- Initial architecture smoke-test weights: `models_init.pt` in the working directory. The training cell creates fresh models and does not load this smoke-test checkpoint.

### Q3: Sketch-to-photo using conditional GAN

**Purpose:** Learn a paired image-to-image mapping: given a facial sketch, generate a corresponding photo. U-Net skip connections carry spatial details from the sketch to the output; the PatchGAN discriminator evaluates local sketch/photo realism; an L1 loss encourages the generated photo to match its paired target.

**Input and preprocessing**

- Expects `Q3_data/{train,val,test}/sketches/` and `Q3_data/{train,val,test}/photos/`.
- Sketch and photo files are paired by matching their base filenames.
- The saved notebook output reports **20,655 training pairs**, **1,000 validation pairs**, and **679 test pairs**.
- Resizes paired images to **256 × 256 RGB** and normalizes them to `[-1, 1]`. Training pairs receive random crop, horizontal flip, and color-jitter augmentation; validation/test pairs do not.

**Model and training**

- The U-Net generator takes a three-channel sketch and produces a three-channel photo.
- The PatchGAN discriminator receives the sketch concatenated with either its real photo or the generated photo.
- The generator combines adversarial loss and L1 image loss, weighted by 100. Training runs for 10 epochs with batch size 32.

**Saved notebook results**

- Final test-set L1 loss: **0.2835** (the test loss is calculated without the training-time weight of 100).
- Training loss decreased from **31.8675** at epoch 1 to **29.5415** at epoch 9 in the saved output; these logged `G_L1` values include the factor of 100.
- The validation loader is created but is not used to select the best checkpoint. The best generator is selected by training L1 loss, so the final test value is the main held-out result shown.

**Outputs**

- Dataset summary: `Q3/dataset_info.json`
- Sample and pixel-distribution plots: `Q3/plots/`
- Best generator and checkpoints: `Q3/models/`
- Training history: `Q3/losses/training_history.json`
- Training-history plot: `plots/training_history_curves.png` in the working directory
- The final notebook upload widget displays a generated photo, but does not save that inference result to disk. `Q3/generated_results/` and `Q3/augmented_samples/` are created by setup code but are not populated by the shown workflow.

## Running the notebook

1. Open the notebook with the project root as the working directory. Q2 and Q3 use paths relative to that directory.
2. Check that the input folders described above exist and follow the expected directory and class/pair naming conventions.
3. Run cells from top to bottom. Training cells can take substantial time and use GPU acceleration when available.
4. To run Q1 from this workspace, update its hard-coded base path: the notebook currently points to `C:\Users\DELL\Downloads\Gen2\Q1_sign\sign_data`, while this project is located elsewhere.
5. To use the Q3 upload widget, run the model and UI cells after the Q3 training cell has saved `Q3/models/best_G.pth`.

The notebook's displayed outputs are saved execution results and may not match the current files or a fresh run. The figures and losses in this README are transcribed from those saved outputs, not independently reproduced.

## Dependencies

The notebook imports PyTorch, torchvision, NumPy, Pillow, OpenCV, Matplotlib, scikit-learn, tqdm, and ipywidgets. The project [`requirements.txt`](./requirements.txt) currently lists only NumPy and Pillow (with OpenCV commented out), so it does not describe the full notebook environment. Install a PyTorch/torchvision build appropriate for your CPU or CUDA setup, plus the other imported packages, before running all notebook sections.
