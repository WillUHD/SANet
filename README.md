<div align="center">

StyleNet: ML style transfers built for deployment 🧠
-
<div align="left">

### So, what's the problem with existing style transfers? 

<div align="center">

| Method             | inference | quality           | efficiency | architecture       | dynamic? | ONNX? |
|--------------------|-----------|-------------------|------------|--------------------|----------|-------|
| Pretrained style   | ~100x     | Shite filter 💩  | 💩💩       | Pretrained CNN     | ❌       | ❌   |
| Traditional VGG    | 1x        | Real art 🖼️🤩    | 💩         | Backprop CNN       | ✅       | ❌   |
| StyTR2             | 5x        | Low-res 🌉😎     | 😎         | Vision transformer | ✅       | ❌   |
| SANet VGG          | 15x       | Painting 🎑🌌    | 🤩         | Fixed feature VGG  | ✅       | ❌   |
| StyleNet 🧠        | 20x       | Painting 🌠🌃    | 🤩🤩       | SANet export       | ✅       | ✅   |

<div align="left">

> - Inference times on M2 CPU doing a 720p inference
> - Efficiency is based on balancing inference time and output quality
> - StyTR2 conducted with 512p resolution because 720p ran out of memory (took over 60GB)

## Results!! 😎
