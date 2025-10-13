<div align="center">

StyleNet: ML style transfers built for deployment 🧠
-
<div align="left">

### So, what's the problem with existing style transfers? 

<div align="center">

| Method             | inference | quality           | memory      | efficiency | architecture       | dynamic? | ONNX? |
|--------------------|-----------|-------------------|-------------|------------|--------------------|----------|-------|
| Pretrained style   | ~100x     | Shite filter 💩  | 0.9GB        | 💩💩       | Pretrained CNN     | ❌       | ❌   |
| Traditional VGG    | 1x        | Real art 🖼️🤩    | 17GB        | 💩         | Backprop CNN       | ✅       | ❌   |
| StyTR2             | 5x        | Low-res 🌉😎     | 60GB+ (OOM) | 😎         | Vision transformer | ✅       | ❌   |
| SANet VGG          | 15x       | Painting 🎑🌌    | 2.7GB       | 🤩         | Fixed feature VGG  | ✅       | ❌   |
| **StyleNet 🧠**   | **20x**    | **Painting** 🌠🌃| 2.4GB       | 🤩🤩      | **Custom SANet**   | ✅       | ✅   |

<div align="left">

- Inference times and memory usage on M2 **CPU** doing a 720p inference with StyleNet run on ONNX Runtime
- Efficiency is based on balancing inference time and output quality; quality is subjective
- StyTR2 conducted with 512p resolution because 720p ran out of memory (took over 60GB)

### 


### Results!! 😎
