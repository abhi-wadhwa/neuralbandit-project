#!/usr/bin/env bash
set -euo pipefail
paper_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
output_dir="$paper_dir/../output/pdf"
mkdir -p "$output_dir"
cd "$paper_dir"
for document in main supplement; do
  latexmk -xelatex -interaction=nonstopmode -halt-on-error -file-line-error \
    -outdir=build/course "$document.tex"
done
cp build/course/main.pdf "$output_dir/Abhi_Wadhwa_Deep_Learning_Final_Project.pdf"
cp build/course/supplement.pdf "$output_dir/Abhi_Wadhwa_Deep_Learning_Supplement.pdf"
printf '%s\n' "$output_dir/Abhi_Wadhwa_Deep_Learning_Final_Project.pdf" \
  "$output_dir/Abhi_Wadhwa_Deep_Learning_Supplement.pdf"
