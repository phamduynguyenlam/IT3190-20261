# Slide thuật toán hiện tại

`algorithm_current.tex` gồm 16 slide Beamer tiếng Việt, giải thích pipeline entropy top-k + pseudo-gradient farthest-first từ trực giác đến công thức, ví dụ và mã giả. Nội dung bám theo code hiện tại; không đưa số liệu accuracy đang thay đổi vào slide.

Biên dịch bằng XeLaTeX (TeX Live hoặc MiKTeX):

```powershell
cd slides
xelatex -interaction=nonstopmode -halt-on-error algorithm_current.tex
xelatex -interaction=nonstopmode -halt-on-error algorithm_current.tex
```

Có thể tải file `.tex` lên Overleaf và chọn compiler **XeLaTeX**. Font dùng Arial nếu có, nếu không dùng TeX Gyre Heros. Tỷ lệ slide 16:9, không cần file ảnh bên ngoài.
