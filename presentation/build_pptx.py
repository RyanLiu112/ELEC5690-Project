"""Assemble 16:9 PowerPoint deck (ELEC5690_Group02_Final_Presentation.pptx) from 300-DPI Beamer slides + speaker notes."""

from __future__ import annotations

from pathlib import Path
from pptx import Presentation
from pptx.util import Inches

PRES_DIR = Path(__file__).resolve().parent
SLIDE_PNG_DIR = Path("/tmp/slide_pngs")
OUT_PPTX = PRES_DIR / "ELEC5690_Group02_Final_Presentation.pptx"

SPEAKER_NOTES = [
    # Slide 1
    "[Yuxiao Ye — 0:00–0:20 | Part 1 (~25%)]\n"
    "Good morning Professor and TAs. We are Group 02, Yuxiao Ye and Runze Liu. "
    "Today we present our strictly from-scratch, portal-venous-only 3D liver lesion segmentation framework for TriALS Task 1. "
    "I will cover the clinical motivation, 80-scan dataset audit, and baseline findings before handing over to Runze for our core methodology and full results.",
    # Slide 2
    "[Yuxiao Ye — 0:20–0:50 | Part 1]\n"
    "Portal venous-phase CT is the clinical workhorse for oncology staging and surgical resection planning, yet single-hospital 3D U-Nets degrade sharply on unseen centers. "
    "Following the updated fair-ranking rules, our entire pipeline uses strictly the 80 public venous-phase scans with zero external datasets and zero publicly pretrained weights, evaluated on the unmodified official scorer. "
    "Crucially, 4 of the 6 ranked metrics score 6-connected lesion detection—so a stray 2-voxel false positive hurts precision as heavily as a missed hepatic mass.",
    # Slide 3
    "[Yuxiao Ye — 0:50–1:25 | Part 1]\n"
    "Before training any model, we audited all 80 scans (60 Egypt, 20 China) and found four coupled challenges: "
    "(1) 183 lesions span 7 orders of magnitude with a 22x median volume gap plus 7 sub-2mm^3 dust fragments in China; "
    "(2) Egyptian scans span a median of 623 slices vs. 271 in China—a 2.3x axial FOV disparity; "
    "(3) 6 Egyptian scans contain zero venous lesions, creating a 1.0-to-0.0 Dice cliff; and "
    "(4) raw intensities span -3024 to +13117 HU.",
    # Slide 4
    "[Yuxiao Ye — 1:25–2:00 | Part 1 -> Handoff to Runze]\n"
    "These shifts explain why vanilla 3D nnU-Net scores poorly: B0 emits 85 components for 30 lesions (Prec>.5 = 0.1529), and B1 solves only 1 of 6 empty scans across 80 cases. "
    "Equally important, auditing the starter Docker template exposed a critical bug: Model.py hardcoded `ret == 2` from 2-class LiTS templates, outputting all-zero masks on binary {0, 1} TriALS labels. "
    "We fixed this to verified binary uint8 output with automated tests. I will now hand over to Runze to present our methodology and experiments.",
    # Slide 5
    "[Runze Liu — 2:00–2:35 | Part 2 (~75%)]\n"
    "Thank you, Yuxiao. To solve each audited failure mode without external tools, I designed a three-stage pure from-scratch framework: "
    "(1) dual CT streams combining adaptive Raw HU with 3-channel radiologist multi-window inputs and CT physics OOD augmentation; "
    "(2) multi-scale residual encoders trained with dust-filtered instance sampling and ROI-scoped convex Blob Loss alongside a native whole-abdomen low-resolution model; and "
    "(3) consensus probability fusion decoded via exact component-memoized Nested-CV 3D Hysteresis v3.",
    # Slide 6
    "[Runze Liu — 2:35–3:15 | Part 2]\n"
    "Raw HU foreground z-scoring preserves cross-scanner calibration stability, while three zero-leakage linear windows amplify subtle hypodense liver contrast under simulated bolus, quantum-noise, and axial-blur shifts. "
    "Our custom dataloader removes the 7 dust fragments (<10 mm^3) and samples lesions by inverse-sqrt volume at zero epoch overhead. "
    "Our ROI-scoped local-shell Blob Loss amplifies small-lesion gradients over 20x, and convex weighting eliminates the 1.5x positive-patch bias of additive loss—lifting Fold-0 <100 mm^3 recall from 0/5 to 5/5.",
    # Slide 7
    "[Runze Liu — 3:15–3:55 | Part 2]\n"
    "To suppress extra-hepatic false positives without external organ segmenters, we scale ResEnc-L to 3.3-3.4x larger 3D FOV trained for 500 epochs, retain compact ResEnc-M for scale diversity, and introduce a purely from-scratch whole-abdomen 3d_lowres network (C1_LowRes) that doubles raw precision natively. "
    "At decoding, 3D Hysteresis v3 decouples seed confidence (0.60) from contour growth (0.15), applies 1-voxel closing, disables our earlier rescue-bypass bug, adds a giant-mass floor (0.003), and memoizes unique component subsets for an ~800x exact speedup enabling strict 5-fold Nested CV.",
    # Slide 8
    "[Runze Liu — 3:55–4:35 | Part 2]\n"
    "Every decision was validated quantitatively, including three clean negative ablations. "
    "Left: large-FOV ResEnc-L cuts Fold-0 raw FPs from 64 to 26 and solves empty TriALS-29 before post-processing. "
    "Conversely: (1) additive Blob Loss inflated FPs (65->78) and dropped Dice/c -6.6%; "
    "(2) scaling further to ResEnc-XL achieved peak LesDice (0.841) but overfit 64-scan folds (-5.2% Mean6); and "
    "(3) TopK-10% CE lowered recall on both streams (-6.0% Mean6). These negative findings guided our compute directly to 500-epoch ResEnc-L and native Global-FOV LowRes.",
    # Slide 9
    "[Runze Liu — 4:35–5:20 | Part 2]\n"
    "Here is our complete 80-case 5-fold pooled OOF leaderboard across 74 verified pure from-scratch runs under strict Nested CV. "
    "500-epoch Raw ResEnc-L reaches 0.6423 Mean6 as a single model. "
    "Adding native C1_LowRes triples strict precision to 0.6640 (hybrid) and solves 6/6 empty scans cleanly (4-model arith). "
    "Our 3-model champion (L500-Raw + L500-MW + M3) reaches peak 0.6408 Dice/case (+12.35%, 55 wins vs. 20 losses, Wilcoxon p = 2.8e-5) and peak 0.6546 Mean6 (+16.27%).",
    # Slide 10
    "[Runze Liu — 5:20–5:55 | Part 2]\n"
    "To simulate an unseen OOD hospital, we trained solely on 60 Egyptian scans and tested zero-shot on 20 Chinese scans with zero Chinese labels touched. "
    "Transferring one Egypt-calibrated Hysteresis v3 rule multiplies LOCO L-Raw strict precision by 25.7x (0.0123 -> 0.3158) and raises strict recall by +9.4% (0.2812 -> 0.3750) via 1-voxel tumor-rim reconnection. "
    "Notably, fixed physical multi-windowing degrades on shifted unseen scanners (0.3585), while adaptive Raw HU z-scoring reaches 0.5004 Mean6—showing why dual representations hedge ID contrast against OOD drift.",
    # Slide 11
    "[Runze Liu — 5:55–6:25 | Part 2]\n"
    "Across all 74 80-case runs on the Precision-Recall frontier, a pure-physics L2 CC reranker achieves high single-model specificity (P0=0.824, 6/6 empty), while Hysteresis v3 dominates balanced 6-metric ranking. "
    "Our offline Docker submission `finalproj-group02` packages the 3-model 500-epoch champion with sequential low_vram execution, converged Hysteresis v3 parameters, strict binary {0, 1} uint8 output, and 21 passing unit tests.",
    # Slide 12
    "[Runze Liu — 6:25–7:00 | Group 02 Summary]\n"
    "To summarize individual contributions transparently: I contributed ~75% (methodology, dual representations, instance sampling, convex Blob Loss, 7 five-fold models, negative ablations, LOCO study, exact memoized Hysteresis v3, Docker inference wrapper, figures, and primary report), "
    "while Yuxiao contributed ~25% (clinical background, related work, NIfTI audit checks, vanilla baseline and Docker ret==2 bug verification, slide support, and Part 1 delivery). "
    "In short, strictly from-scratch metric-aligned design achieves 0.6408 case Dice, 6/6 empty specificity with native global FOV, and 25.7x zero-shot OOD precision gain. Thank you—we welcome your questions!",
]


def main() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    pngs = sorted(SLIDE_PNG_DIR.glob("slide-*.png"))
    assert len(pngs) == len(SPEAKER_NOTES), f"Expected {len(SPEAKER_NOTES)} PNGs, found {len(pngs)}"

    for idx, (png_path, note_text) in enumerate(zip(pngs, SPEAKER_NOTES), start=1):
        slide = prs.slides.add_slide(blank_layout)
        slide.shapes.add_picture(str(png_path), Inches(0), Inches(0), width=prs.slide_width, height=prs.slide_height)
        notes_slide = slide.notes_slide
        tf = notes_slide.notes_text_frame
        tf.text = note_text
        print(f"  [OK] Slide {idx:02d}: {png_path.name} + embedded speaker notes ({len(note_text)} chars)")

    prs.save(str(OUT_PPTX))
    print(f"\nSaved 16:9 PowerPoint presentation -> {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
