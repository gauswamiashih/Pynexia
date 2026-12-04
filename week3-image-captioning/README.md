# Project 2: Deep Learning Image Captioning

Automatically generates natural-language captions for images using a pretrained CNN visual feature extractor and a Transformer sequence decoder, displaying the image alongside its generated caption.

## Architecture
- **Visual Backbone (`torchvision.models.resnet50`):** Extracts a 2048-D high-level visual feature representation.
- **Sequence Decoder (`nlpconnect/vit-gpt2-image-captioning`):** Generates coherent descriptive captions token-by-token using beam search.
- **Visualization (`matplotlib`):** Renders the input image with its generated caption and ResNet-50 feature summary.

## How to Run

```powershell
cd week3-image-captioning
pip install -r requirements.txt

# Run on a custom image
python image_captioner.py --image path/to/photo.jpg

# Run with auto-generated sample scene (headless save)
python image_captioner.py --no-gui --save output_caption.png
```

## Demo Preview

![Image Captioning Output](./output_caption.png)
