# bokuno

**Pre-alpha. Not ready for use.**

Manga OCR on the CPU that writes [mokuro](https://github.com/kha-white/mokuro)'s `.mokuro` format,
so readers made for mokuro can open the result. It uses
[PP-OCRv6_manga](https://huggingface.co/Kellenok/PP-OCRv6_manga) (about 23 MB of models) through
ONNX Runtime: no torch, no GPU needed (an NVIDIA GPU can be used).

It is not mokuro and gives different text: another model reads it. See `DESIGN.md`.

```
pip install "bokuno[cpu]"             # or "bokuno[cuda]" for an NVIDIA GPU (not both)
bokuno path/to/Title/Volume1          # writes path/to/Title/Volume1.mokuro
bokuno --html path/to/Title/Volume1   # also writes Volume1.html, a viewer
bokuno --parent-dir path/to/Title     # every volume folder in Title
bokuno --workers 4 path/to/Title/Volume1   # 4 pages at a time, each process with its own models
```

`--device auto` (default) uses an NVIDIA GPU when `bokuno[cuda]` is installed and the GPU works,
otherwise the CPU. `--device cuda` fails instead of falling back. `bokuno[cuda]` brings CUDA and
cuDNN itself; only the NVIDIA driver is needed.

```python
from bokuno import Bokuno

Bokuno().process_volume("path/to/Title/Volume1", progress=lambda done, total: print(done, total))
```

The models are downloaded from Hugging Face on first use.

## Credits

- Output format and file layout: [mokuro](https://github.com/kha-white/mokuro) by kha-white
  (no mokuro code is used).
- Models: [PP-OCRv6_manga](https://huggingface.co/Kellenok/PP-OCRv6_manga) by Kellenok,
  fine-tuned from PaddlePaddle's PP-OCRv6 (Apache-2.0). Detection post-processing follows the
  model's example script. Its training data reportedly includes AnimeText (CC BY-NC-SA 4.0).
- Text clean-up follows [manga-ocr](https://github.com/kha-white/manga-ocr)'s (Apache-2.0).

## Licence

Apache-2.0
