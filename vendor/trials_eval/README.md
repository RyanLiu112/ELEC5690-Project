# Official TriALS Evaluation Scripts (Vendored Unmodified)

- **Source**: https://github.com/xmed-lab/TriALS/tree/main/eval_scripts
- **Purpose**: Exact course-mandated evaluation script (`evaluate.py` + `helpers/`).
- **Policy**: **DO NOT MODIFY** any file in this directory. All custom pre-flight checks, metric parsing, lesion-size diagnostics, and bootstrap statistics live in `src/trials_g02/eval/`.

## The 6 Ranked Course Metrics
1. `lesion_dice_per_case`
2. `lesion_dice`
3. `lesion_precision`
4. `lesion_precision_greater_zero`
5. `lesion_recall`
6. `lesion_recall_greater_zero`
