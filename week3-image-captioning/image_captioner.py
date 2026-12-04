"""
Deep Learning Image Captioning System.

Architecture:
  1. Visual Feature Extraction: Pretrained ResNet-50 CNN backbone (`torchvision`)
     extracts a 2048-D high-level visual feature embedding from the input image.
  2. Sequence Caption Generation: Pretrained Vision-Encoder-Decoder Transformer
     (`nlpconnect/vit-gpt2-image-captioning`) generates descriptive natural-language
     captions token-by-token.
  3. Side-by-Side Visualization: Displays the input image alongside the generated
     caption using Matplotlib (and optionally saves to disk via `--save`).
"""

import argparse
from pathlib import Path
from typing import Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import torch
from torchvision import models, transforms
from transformers import AutoTokenizer, VisionEncoderDecoderModel, ViTImageProcessor

DEFAULT_CAPTION_MODEL = "nlpconnect/vit-gpt2-image-captioning"


def create_sample_image(output_path: Path) -> Path:
    """Create a clean sample outdoor scene image if no input image is provided."""
    img = Image.new("RGB", (640, 420), color=(135, 206, 235))
    draw = ImageDraw.Draw(img)
    # Green grass field
    draw.rectangle([0, 270, 640, 420], fill=(76, 153, 0))
    # Sun
    draw.ellipse([510, 40, 590, 120], fill=(255, 223, 0))
    # Simple house
    draw.rectangle([180, 180, 380, 310], fill=(210, 180, 140), outline=(80, 50, 20), width=3)
    draw.polygon([(165, 180), (280, 100), (395, 180)], fill=(178, 34, 34))
    draw.rectangle([260, 240, 300, 310], fill=(101, 67, 33))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)
    return output_path


def extract_resnet_features(image: Image.Image, device: torch.device) -> np.ndarray:
    """Extract a 2048-dimensional visual feature vector using pretrained ResNet-50."""
    weights = models.ResNet50_Weights.DEFAULT
    backbone = models.resnet50(weights=weights)
    # Remove the final classification head to expose the 2048-D pooled feature vector
    feature_extractor = torch.nn.Sequential(*list(backbone.children())[:-1]).to(device)
    feature_extractor.eval()

    preprocess = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )
    tensor = preprocess(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        features = feature_extractor(tensor).squeeze().cpu().numpy()
    return features


def generate_caption(
    image: Image.Image, model_id: str, device: torch.device, max_length: int = 20
) -> str:
    """Generate a natural-language caption using VisionEncoderDecoderModel."""
    print(f"[Info] Loading captioning model '{model_id}'...")
    model = VisionEncoderDecoderModel.from_pretrained(model_id).to(device)
    processor = ViTImageProcessor.from_pretrained(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model.eval()

    pixel_values = processor(images=image.convert("RGB"), return_tensors="pt").pixel_values.to(device)
    with torch.no_grad():
        output_ids = model.generate(
            pixel_values,
            max_length=max_length,
            num_beams=4,
            early_stopping=True,
        )

    caption = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
    return caption


def display_result(
    image: Image.Image,
    caption: str,
    feature_dim: int,
    feature_norm: float,
    save_path: Optional[Path] = None,
    show_gui: bool = True,
) -> None:
    """Display the input image alongside its generated caption."""
    if not show_gui:
        matplotlib.use("Agg")

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.imshow(image.convert("RGB"))
    ax.axis("off")
    ax.set_title(
        f"Generated Caption: \"{caption.capitalize()}\"\n"
        f"(ResNet-50 Feature Vector: {feature_dim}-D | L2 Norm: {feature_norm:.2f})",
        fontsize=11,
        pad=12,
    )
    fig.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"[Saved] Captioned visualization -> {save_path}")

    if show_gui:
        plt.show()
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for image captioning."""
    parser = argparse.ArgumentParser(description="Deep Learning Image Captioning System.")
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Path to input image. Uses a generated sample scene if omitted.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_CAPTION_MODEL,
        help=f"Hugging Face captioning model (default: {DEFAULT_CAPTION_MODEL}).",
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=Path(__file__).resolve().parent / "output_caption.png",
        help="Path to save the captioned figure.",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Save visualization without opening a Matplotlib window.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for the Image Captioning system."""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    image_path = args.image
    if image_path is None:
        image_path = Path(__file__).resolve().parent / "sample_scene.jpg"
        create_sample_image(image_path)
        print(f"[Info] Created sample image at: {image_path}")

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = Image.open(image_path).convert("RGB")
    resnet_vec = extract_resnet_features(image, device)
    caption = generate_caption(image, args.model, device)

    print(f"\nInput Image : {image_path}")
    print(f"ResNet-50   : {resnet_vec.shape[0]}-D feature vector (L2 norm = {np.linalg.norm(resnet_vec):.2f})")
    print(f"Caption     : {caption}")

    display_result(
        image=image,
        caption=caption,
        feature_dim=int(resnet_vec.shape[0]),
        feature_norm=float(np.linalg.norm(resnet_vec)),
        save_path=args.save,
        show_gui=not args.no_gui,
    )


if __name__ == "__main__":
    main()
