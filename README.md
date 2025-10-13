<div align="center">

StyleNet: ML style transfers built for deployment
-
<div align="left">

### Brief
- StyleNet uses the **Style Adversarial Network (SANet)** paper by [Park & Lee, 2017](https://arxiv.org/abs/1812.02342v5)
- It [exports a custom ONNX model](https://www.github.com/WillUHD/StyleNet/blob/mail/export-dyn.py), extracting fixed feature weights from a normalized VGG and generated using decoder and transformer 500k checkpoint models (credit to [GlebSBrykin](https://www.github.com/GlebSBrykin/SANET) for the weights and SANet code). 
- Existing style transfer models are either **fast but low quality (pretrained), or higher quality but very slow (manual VGG).**
- **StyTR2** is a research-focused model that takes up an enormous amount of RAM even for a low resolution CPU inference (60GB+ for 720p, OS killed) which is highly unideal for deployment purposes. Personally, its output is not that much better than SANet. 
- **AdaIN** has a similar deployment-oriented structure and also uses the same normalized VGG model (with 160k checkpoint decoder). However, its normalization only shifts the style in 1 step (ReLU 4) which typically sacrifices inference time in exchange for quality.

### Summary of issues with existing pre-diffusion style transfers

<div align="center">

| Method             | how fast? | how good?         | RAM usage?  | efficiency | architecture       | dynamic? | ONNX? |
|--------------------|-----------|-------------------|-------------|------------|--------------------|----------|-------|
| Pretrained style   | ~100x     | Shite 💩          | 0.9GB       | 💩💩       | Pretrained CNN    | ❌       | ❌   |
| Traditional VGG    | 1x        | Real art 🖼️🤩    | 17GB        | 💩         | Backprop CNN       | ✅       | ❌   |
| StyTR2             | 5x        | Low-res 🌉😎     | 60GB+ (OOM) | 😎         | Vision transformer | ✅       | ❌   |
| SANet VGG          | 15x       | Painting 🎑🌌    | 2.7GB       | 🤩         | Fixed feature VGG  | ✅       | ❌   |
| **StyleNet 🧠**   | **20x**    | **Painting** 🌠🌃| **2.4GB**   | 🤩🤩      | **Exported SANet**  | ✅       | ✅   |

<div align="left">

> - Inference times and memory usage on M2 **CPU** doing a 720p inference with StyleNet run on ONNX Runtime
> - Efficiency is based on balancing inference time and output quality (and memory); quality is subjective
> - StyTR2 conducted with 512p resolution because 720p ran out of memory (took over 60GB)

### Efficiency benefits of this implementation
- **First hand ONNX support**: All other methods ran on PyTorch, which doesn't have as much EP support (only CUDA/MPS). ONNX has a lot more hardware accelerators, leading to much faster inferences (up to 20% speedup in my case).
- **Inherits SANet**: Unlike other implementations, SANet's algorihtm balances speed and quality and is much more deployment-friendly, producing high quality images using many hidden layers and isn't a RAM hog. (Note that a full graph in-memory is still required when using CoreML and that scales exponentially with pixel count.) Because it comes from VGG, it also fully understands what to color each part of the image in (sky, subject, etc), grouping similar features together. 
- **Dynamic resolution and style**: SANet's algorithm is relatively simple and uses mature opsets like MaxPool2d and ReLU, making export to ONNX really simple, especially with the requirements of dynamic axes for variable resolution (pretrained models/head of VGG backprop inherently cannot be made dynamic due to their weird operations, based on past experimentation). 
- **Deployment focus**: What results is a very fast running model that sometiems gets up to the quality of VGG images, all while taking a very predictable short time for equivalent resolutions. It's also very friendly to many hardware accelerators not just CUDA, like Dml/VINO on Intel AI Boost and CoreML on ANE. Due to SANet's nature of sampling the entire image (rather than traditional VGG's more "antialiasing" lookup), the patterns will be smaller, but that does not mean a reduction in output quality just a different style in my opinion.
- Essentially, this is just SANet code implemented in ONNX, but it comes with a background of experimentation with each of these for the optimal style solution, making this arguably the highest efficiency style transfer made open source on GitHub (and the first ONNX-based one at that too). 

### Results!! 😎
Here are some sample (albeit lower resolution) results on SHSID's campus using StyleNet! 

<img width="550" height="365" alt="SHSID_01__1" src="https://github.com/user-attachments/assets/71aecf4b-b991-44bb-acff-311e2a9cd31d" />

> Shangzhong Rd front gate in the style of Van Gogh's _Starry Night Over the Rhone_ (rhone.jpg)

<img width="730" height="664" alt="shsid__Starry" src="https://github.com/user-attachments/assets/a0b6386e-25a2-4aa1-8d9f-1d238e630f15" />

> Longmen building in the style of Van Gogh's _Starry Night_ (starry.jpg)

<img width="1000" height="667" alt="ztb__chicago_stylized_wave" src="https://github.com/user-attachments/assets/06f0ec2d-9545-4f08-b749-51e23a76025f" />

> ZTB Zhentao building in the style of Hokusai's _The Great Wave_ (wave.jpg)

<img width="1024" height="576" alt="XMT__design" src="https://github.com/user-attachments/assets/1807ae29-5b16-4694-be12-aa9cc75043b8" />

> XMT Xianmian building in the style of Hillary White's _Caffe Terrace at Night_ (design.jpg) 

### How to run? 
- `cd` to folder
- run `chmod +x ./download.sh` to make the download script runnable
- run `./download.sh` to download the models (hack if you just need the resultant ONNX)
- create a `venv` if not already, and install: `pip install -r req.txt`
- the rest should be runnable !
    - `run-prev.py`: Live webcam feed, hit space to start, get a grid preview of all the styles, click on desired style and generate. Progress bar is set to a fixed rate of 23 seconds (since the inference time is so predictable). Great for demos. 
    - `run-capture.py`: Live webcam feed, hit space to generate. Argument `--style` dictates the style from `style/` folder. 
    - `export-dyn.py`: The open source model export script. Essentially no different from SANet implementations, but hack if you want to
    - The model is very straightforward, input `content` and `style` tensors to get `stylized` tensor out. 

# 

> for the [SHSID Data Science club](https://github.com/SHSID-Data-science-Club)
> 
> willuhd
