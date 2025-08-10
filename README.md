# Custom OCR System

A custom Optical Character Recognition (OCR) system built with PyTorch that can recognize characters from images. The system includes both training and inference components, with support for custom character datasets.

## Features

- Custom CNN-based character recognition model
- Support for training on custom character datasets
- Character segmentation for line-based text recognition
- Real-time inference with debug visualization options
- Support for both CPU and GPU processing

## Project Structure

```
custom_ocr/
├── data/
│   ├── training_data/     # Training dataset organized by character classes
│   └── testing_data/      # Testing dataset organized by character classes
├── output/                # Directory for trained models and label files
├── sample_images/         # Sample images for testing
├── train.py              # Training script
├── infer_segment_recognize.py  # Inference script with segmentation
└── requirements.txt       # Project dependencies
```

## Requirements

- Python 3.x
- PyTorch
- torchvision
- OpenCV (cv2)
- PIL (Pillow)
- NumPy
- tqdm

Install all requirements using:
```bash
pip install -r requirements.txt
```

## Dataset Structure

Organize your dataset in the following structure:
```
data/
├── training_data/
│   ├── 0/
│   ├── 1/
│   ├── A/
│   ├── B/
│   └── ...
└── testing_data/
    ├── 0/
    ├── 1/
    ├── A/
    ├── B/
    └── ...
```
Each subdirectory should contain image files (.png) of the corresponding character class.

## Training

To train the model on your dataset:

```bash
python train.py --data_dir data --out_dir output --epochs 12 --batch_size 128 --img_size 32
```

Parameters:
- `--data_dir`: Path to the data directory (default: "data")
- `--out_dir`: Output directory for model and labels (default: "output")
- `--epochs`: Number of training epochs (default: 12)
- `--batch_size`: Batch size for training (default: 128)
- `--lr`: Learning rate (default: 0.001)
- `--img_size`: Input image size (default: 32)

The script will save:
- Best model weights as `output/best_model.pth`
- Character labels mapping as `output/labels.txt`

## Inference

To recognize text from an image:

```bash
python infer_segment_recognize.py sample_images/sample_line.png --model output/best_model.pth --labels output/labels.txt --img_size 32 --debug
```

Parameters:
- First argument: Path to the input image
- `--model`: Path to the trained model file (default: "output/best_model.pth")
- `--labels`: Path to the labels file (default: "output/labels.txt")
- `--img_size`: Input image size (default: 32)
- `--debug`: Enable debug visualization (optional)

If debug mode is enabled, the script will save `debug_segments.png` showing the character segmentation results.

## Model Architecture

The system uses a simple CNN architecture with:
- 3 convolutional layers with batch normalization and ReLU activation
- Max pooling layers for dimension reduction
- Adaptive average pooling for fixed-size feature maps
- Fully connected layers with dropout for classification

## Performance

The model uses various data augmentation techniques during training:
- Random affine transformations (rotation, translation, scale, shear)
- Grayscale conversion
- Normalization

The training process includes:
- Adam optimizer with learning rate scheduling
- Cross-entropy loss
- Validation accuracy monitoring for model selection

## License

[Add your chosen license here]

## Contributing

Feel free to open issues and pull requests to improve the project.

## Acknowledgments

[Add any acknowledgments or references here]
