"""
AI PowerPoint Generator using Structured NLP Outline Generation & python-pptx.

Takes a user-provided topic prompt, organizes content into cohesive sections with
logical slide hierarchy, and exports a styled `.pptx` presentation file.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
from typing import List

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

OUTPUT_DIR = Path(__file__).resolve().parent / "output"


@dataclass
class SlideSpec:
    """Structured representation of a single presentation slide."""

    title: str
    section: str
    bullets: List[str]
    notes: str = ""


def slugify(text: str) -> str:
    """Convert a topic string into a clean filename slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return cleaned[:50] or "presentation"


def extract_key_terms(topic: str) -> List[str]:
    """Extract meaningful keywords from the topic prompt for slide customization."""
    stop_words = {
        "a", "an", "the", "in", "on", "of", "for", "to", "and", "or", "with", "using", "by"
    }
    words = [w for w in re.findall(r"[A-Za-z0-9\-]+", topic) if w.lower() not in stop_words]
    return words or [topic.strip()]


def generate_structured_outline(topic: str, num_content_slides: int = 5) -> List[SlideSpec]:
    """
    Build a cohesive, hierarchical slide deck outline from `topic`.
    """
    clean_topic = topic.strip()
    keywords = extract_key_terms(clean_topic)
    focus_phrase = ", ".join(keywords[:3])

    catalog: List[SlideSpec] = [
        SlideSpec(
            title="Agenda & Executive Overview",
            section="01 | Introduction",
            bullets=[
                f"Purpose and scope of {clean_topic}",
                f"Core pillars: {focus_phrase}",
                "Key architecture, real-world use cases, and impact",
                "Implementation roadmap and next steps",
            ],
            notes=f"Introduce {clean_topic} and outline what the audience will learn.",
        ),
        SlideSpec(
            title=f"Understanding {clean_topic}",
            section="02 | Foundations",
            bullets=[
                f"Definition and motivation behind {clean_topic}",
                "Limitations of traditional manual or rule-only approaches",
                "How modern data-driven and AI workflows improve outcomes",
                "Key stakeholders and measurable success criteria",
            ],
            notes="Establish foundational context before diving into technical details.",
        ),
        SlideSpec(
            title="System Architecture & Workflow",
            section="03 | Technical Design",
            bullets=[
                "Stage 1: Input ingestion, validation, and preprocessing",
                f"Stage 2: Core modeling and intelligence for {focus_phrase}",
                "Stage 3: Evaluation, quality checks, and confidence scoring",
                "Stage 4: Deployment, monitoring, and continuous feedback loop",
            ],
            notes="Walk through the end-to-end pipeline from raw input to output.",
        ),
        SlideSpec(
            title="Real-World Applications & Benefits",
            section="04 | Impact",
            bullets=[
                "Faster decision-making through automated pattern discovery",
                "Consistent, repeatable quality across large-scale workloads",
                "Reduced manual effort and operational bottlenecks",
                f"Practical adoption examples related to {clean_topic}",
            ],
            notes="Highlight tangible business and engineering value.",
        ),
        SlideSpec(
            title="Challenges, Risks & Best Practices",
            section="05 | Governance",
            bullets=[
                "Data quality, bias mitigation, and edge-case handling",
                "Latency, scalability, and resource optimization",
                "Security, privacy, and human-in-the-loop verification",
                "Documentation, versioning, and automated testing",
            ],
            notes="Address practical trade-offs and responsible deployment.",
        ),
        SlideSpec(
            title="Conclusion & Future Roadmap",
            section="06 | Summary",
            bullets=[
                f"{clean_topic} delivers scalable, measurable value when well-structured",
                "Start with a clean baseline, measure rigorously, and iterate",
                "Next steps: pilot deployment, user feedback, and optimization",
                "Thank you — Questions & Discussion",
            ],
            notes="Summarize key takeaways and open the floor for Q&A.",
        ),
    ]

    return catalog[: max(2, min(num_content_slides, len(catalog)))]


def build_presentation(topic: str, slides: List[SlideSpec], output_path: Path) -> Path:
    """Render structured `SlideSpec` objects into a styled 16:9 `.pptx` file."""
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # Theme palette (Slate Dark + Cyan/Blue accents)
    navy = RGBColor(15, 23, 42)
    slate = RGBColor(51, 65, 85)
    accent = RGBColor(14, 165, 233)
    white = RGBColor(255, 255, 255)
    light_bg = RGBColor(248, 250, 252)

    # --- Slide 1: Title Slide ---
    title_slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = title_slide.background.fill
    bg.solid()
    bg.fore_color.rgb = navy

    title_box = title_slide.shapes.add_textbox(Inches(1.0), Inches(2.2), Inches(11.3), Inches(1.8))
    tf = title_box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = topic.strip()
    p.font.size = Pt(42)
    p.font.bold = True
    p.font.color.rgb = white

    sub_box = title_slide.shapes.add_textbox(Inches(1.0), Inches(4.1), Inches(11.0), Inches(1.0))
    stf = sub_box.text_frame
    sp = stf.paragraphs[0]
    sp.text = "Structured Presentation Generated by AI PowerPoint Generator"
    sp.font.size = Pt(20)
    sp.font.color.rgb = accent

    # --- Content Slides ---
    for idx, spec in enumerate(slides, start=2):
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        sbg = slide.background.fill
        sbg.solid()
        sbg.fore_color.rgb = light_bg

        # Top accent bar
        bar = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(0.15))
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent
        bar.line.fill.background()

        # Section kicker
        sec_box = slide.shapes.add_textbox(Inches(0.9), Inches(0.45), Inches(10.0), Inches(0.4))
        sec_p = sec_box.text_frame.paragraphs[0]
        sec_p.text = spec.section.upper()
        sec_p.font.size = Pt(12)
        sec_p.font.bold = True
        sec_p.font.color.rgb = accent

        # Slide title
        hdr_box = slide.shapes.add_textbox(Inches(0.9), Inches(0.85), Inches(11.5), Inches(0.9))
        hdr_tf = hdr_box.text_frame
        hdr_tf.word_wrap = True
        hp = hdr_tf.paragraphs[0]
        hp.text = spec.title
        hp.font.size = Pt(30)
        hp.font.bold = True
        hp.font.color.rgb = navy

        # Bullet points
        body_box = slide.shapes.add_textbox(Inches(1.1), Inches(2.0), Inches(11.2), Inches(4.6))
        btf = body_box.text_frame
        btf.word_wrap = True
        for b_idx, bullet in enumerate(spec.bullets):
            bp = btf.paragraphs[0] if b_idx == 0 else btf.add_paragraph()
            bp.text = f"•  {bullet}"
            bp.font.size = Pt(20)
            bp.font.color.rgb = slate
            bp.space_after = Pt(16)

        # Slide number footer
        num_box = slide.shapes.add_textbox(Inches(12.0), Inches(6.95), Inches(0.9), Inches(0.35))
        np_p = num_box.text_frame.paragraphs[0]
        np_p.text = f"{idx} / {len(slides) + 1}"
        np_p.font.size = Pt(11)
        np_p.font.color.rgb = slate

        if spec.notes:
            slide.notes_slide.notes_text_frame.text = spec.notes

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))
    return output_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for PowerPoint generation."""
    parser = argparse.ArgumentParser(description="AI PowerPoint (.pptx) Generator.")
    parser.add_argument("--topic", type=str, default=None, help="Presentation topic prompt.")
    parser.add_argument(
        "--slides",
        type=int,
        default=5,
        help="Number of content slides to include (2-6, default: 5).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output `.pptx` file path.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for the AI PowerPoint Generator."""
    args = parse_args()
    topic = args.topic
    if not topic:
        topic = input("Enter presentation topic prompt: ").strip()
    if not topic:
        raise ValueError("Topic prompt must not be empty.")

    outline = generate_structured_outline(topic, num_content_slides=args.slides)
    out_path = args.output or (OUTPUT_DIR / f"{slugify(topic)}.pptx")
    saved = build_presentation(topic, outline, out_path)

    print(f"Generated {len(outline) + 1} slides for topic: '{topic}'")
    for i, s in enumerate(outline, start=2):
        print(f"  Slide {i} [{s.section}]: {s.title}")
    print(f"[Saved] Presentation -> {saved}")


if __name__ == "__main__":
    main()
