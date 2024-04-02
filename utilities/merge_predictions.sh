#!/bin/bash

# Loop from 0 to 385, and for each of them join the two images and crop them
for ((N=0; N<=385; N++))
do
    # Join the two images in a single PDF page
    convert -append plot_1_${N}.png plot_2_${N}.png plot_1_2_${N}.pdf
    # Crop the PDF page
    pdfcrop --margins '0 0 -50 0' plot_1_2_${N}.pdf plot_1_2_${N}_crop.pdf
done

# Merge all plots into a single PDF
# pdfunite $(ls plot_1_2_*_crop.pdf | sort -n) merged_plot_1_2.pdf
pdftk $(ls -v *crop.pdf) cat output merged.pdf

# Remove each single image and merged file
# rm plot_1_*.png
# rm plot_2_*.png 
# rm plot_1_2_*.pdf

echo "Done!"