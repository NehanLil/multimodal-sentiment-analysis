@echo off
REM Compile LaTeX Paper for Multimodal Sentiment Analysis
REM Requires: pdflatex (MiKTeX or TeX Live)

echo ============================================
echo Compiling: multimodal_sentiment_paper.tex
echo ============================================

cd /d "%~dp0"

REM Regenerate figures from the versioned paper metric snapshot
python generate_paper_figures.py

echo.
echo ============================================
echo Building PDF
echo ============================================

REM First pass
pdflatex -interaction=nonstopmode multimodal_sentiment_paper.tex

REM Second pass for references
pdflatex -interaction=nonstopmode multimodal_sentiment_paper.tex

REM Third pass for final
pdflatex -interaction=nonstopmode multimodal_sentiment_paper.tex

echo.
echo ============================================
echo Compilation complete!
echo Output: multimodal_sentiment_paper.pdf
echo ============================================

pause
