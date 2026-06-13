![SHSID Banner in Starry Night](/shsid/banner/banner-rhone.png)

<div align="center">

StyleNet: ML style transfers built for deployment
===
<div align="left">

### Brief
- StyleNet uses the **Style Adversarial Network (SANet)** algorithm by [Park & Lee, 2017](https://arxiv.org/abs/1812.02342v5)
- It [exports a custom ONNX model](https://www.github.com/WillUHD/StyleNet/blob/mail/export-dyn.py) from the fixed feature weight normalized VGG and 500k transformer/decoder ckpt models (credit to [GlebSBrykin](https://www.github.com/GlebSBrykin/SANET) for the weights and SANet code). 
- The run scripts are specifically optimized for Apple silicon GPU inference (thanks to `onnxruntime` 1.26's optimizations), bringing the run time down to under 1s on a 1080p image.
- Existing neural style transfers aren't designed for edge inference with hardware acceleration on Apple silicon: 
  - Pretrained CNN models only support 1 style at a specific resolution, albeit being lightweight and fast to run
  - Research models like StyTR2 are ViTs that take up an enormous amount of RAM (even for CPU inference)
  - VGG itself delivers results but can be very expensive to run per image due to being a backprop CNN, not designed for ONNX edge deployment
  - AdaIN uses a 160k ckpt decoder and only shifts the style in 1 step during ReLU 4 normalization process, resulting in subpar style transfers

### Efficiency benefits of this implementation
- **First-hand ONNX support**: Most style transfers are designed to work in PyTorch, which doesn't have good EP support (exclusive to CUDA/MPS). ONNX (especially 1.26+) delivers much more optimized runs on the same GPU.
- **Inherits SANet**: Uses the deployment-friendly SANet algorithm, meaning low memory and compute requirement for quality results. 
  - SANet samples the entire image (rather than VGG's pattern-based AA lookup), which can result in smaller patterns (but not a reduction in quality).
  - SANet's `MaxPool(ceil_mode=True)` in the `/transform/Add` node requires `relu4_1` spatial dims to exactly match `upsample(relu5_1)`, meaning the resolution is inherently limited to multiples of 16!
- **Dynamic resolution and style**: SANet's algorithm uses CoreML friendly opsets like MaxPool2d and ReLU, which are easy to accelerate for dynamic styles (it's very hard to do so on other methods due to heavy algorithm chaining). The model itself is dynamic-axes for variable resolution, but keep in mind that when running on CoreML, each resolution has to be JIT compiled separately.
- **Deployment focus**: What results is a fast running VGG-quality model that takes a predictable time for similar resolutions, capable of running on a variety of EPs (eg. CoreML, Dml, VINO AI Boost). 
- **Benchmark**: 
  - 1080p takes ~970ms, 720p takes ~270ms to run per image.
  - The full Python runtime takes ~2GB (peak ~4.5GB) of memory in [`run-prev.py`](/run-prev.py) 1080p instance.

### Results!! 😎
Here are some sample results on SHSID's campus using StyleNet! 

<img width="550" height="365" alt="shangzhong-1.png" src="shsid/shangzhong/shangzhong-1.png" />

<img width="730" height="664" alt="longmen-Starry.png" src="shsid/longmen/longmen-Starry.png" />

<img width="1000" height="667" alt="zhentao-chicago_stylized_wave.png" src="shsid/zhentao/zhentao-chicago_stylized_wave.png" />

<img width="1024" height="576" alt="xianmian-design.png" src="shsid/xianmian/xianmian-design.png" />

### Run
- `run-prev.py`: Live webcam feed, hit space to start, get a grid preview of all the styles, click on desired style and generate. Great for demos. 
- `run-capture.py`: Live webcam feed, hit space to generate. Argument `--style` dictates the style from `style/` folder. 
- `export-dyn.py`: The model export script
- The model is very straightforward, input `content` and `style` tensors to get `stylized` tensor out. 

---

> [SHSID Data Science club](https://github.com/SHSID-Data-science-Club)
> 
> willuhd
