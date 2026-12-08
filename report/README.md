# ELEC5690-26fall Final Project Report (Official CVPR 2027 Template)

Built directly on the official `cvpr-org/author-kit` (`cvpr2027` branch).

## How to Compile

### Option 1: Overleaf (Recommended)
1. Zip the `report/` directory:
   ```bash
   cd report && zip -r ../ELEC5690_Group02_CVPR2027_Report.zip .
   ```
2. Upload to [Overleaf](https://www.overleaf.com/), set compiler to **pdfLaTeX**, main document **`main.tex`**.

### Option 2: Local / Linux TeX Live
```bash
cd report
latexmk -pdf -interaction=nonstopmode main.tex
```

## Regenerating Figures from Verified CSVs
```bash
python scripts/generate_cvpr_figures.py
```
Outputs both vector `.pdf` and 300-DPI `.png` figures to `report/fig/`.

## Page Budget (per ELEC5690 Sec. E.1)
- **Main body**: max **8 pages** (excluding references and appendix).
- **References + Appendix (`sec/X_suppl.tex`)**: unlimited after page 8.
- Notice: Pending Wave 4a / full 5-fold CV rows are explicitly marked with `\todo{...}` / yellow shading and will be filled automatically once those runs finish on Merlin.
