# run a camera demo!!
# last modified oct 4 2025 by willuhd (github.com/willuhd)

import argparse
import onnxruntime as ort
import numpy as np
import cv2
import time
import torch
import torchvision.transforms.functional as F
import os
from datetime import datetime

# extends the frame without distort
def preprocess_letterbox(frame, target_dims: tuple):
    target_w, target_h = target_dims
    frame_h, frame_w, _ = frame.shape
    scale = min(target_w / frame_w, target_h / frame_h)
    new_w, new_h = int(frame_w * scale), int(frame_h * scale)
    resized_frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    padded_frame = np.full((target_h, target_w, 3), 0, dtype=np.uint8)
    top_pad = (target_h - new_h) // 2
    left_pad = (target_w - new_w) // 2
    padded_frame[top_pad:top_pad + new_h, left_pad:left_pad + new_w] = resized_frame
    frame_rgb = cv2.cvtColor(padded_frame, cv2.COLOR_BGR2RGB)
    tensor = F.to_tensor(frame_rgb)
    crop_info = (top_pad, left_pad, new_h, new_w)
    return tensor.unsqueeze(0), crop_info

# using distort to fit dimensions
def preprocess_stretch(frame, target_dims: tuple):
    target_w, target_h = target_dims
    resized_frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
    frame_rgb = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
    tensor = F.to_tensor(frame_rgb)
    return tensor.unsqueeze(0), None 

# crop it back
def postprocess_letterbox(tensor, crop_info: tuple, original_dims: tuple, brightness=0):
    top_pad, left_pad, new_h, new_w = crop_info
    original_w, original_h = original_dims
    tensor = tensor.squeeze(0).clamp(0, 1)
    image_np = np.transpose(tensor.cpu().numpy(), (1, 2, 0))
    image_rgb = (image_np * 255).astype(np.uint8)
    cropped_rgb = image_rgb[top_pad:top_pad + new_h, left_pad:left_pad + new_w]
    final_rgb = cv2.resize(cropped_rgb, (original_w, original_h), interpolation=cv2.INTER_LANCZOS4)
    final_bgr = cv2.cvtColor(final_rgb, cv2.COLOR_RGB2BGR)
    return apply_brightness(final_bgr, brightness)

# stretch it back
def postprocess_stretch(tensor, original_dims: tuple, brightness=0):
    original_w, original_h = original_dims
    tensor = tensor.squeeze(0).clamp(0, 1)
    image_np = np.transpose(tensor.cpu().numpy(), (1, 2, 0))
    image_rgb = (image_np * 255).astype(np.uint8)
    final_rgb = cv2.resize(image_rgb, (original_w, original_h), interpolation=cv2.INTER_LANCZOS4)
    final_bgr = cv2.cvtColor(final_rgb, cv2.COLOR_RGB2BGR)
    return apply_brightness(final_bgr, brightness)

# some styles are too dark and results in a weird dark image
# so I added brightness adjust to make it brighter 
def apply_brightness(bgr_image, brightness_change: int):
    if brightness_change != 0:
        hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        v_new = np.clip(v.astype(np.int16) + brightness_change, 0, 255).astype(np.uint8)
        final_hsv = cv2.merge((h, s, v_new))
        return cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR)
    return bgr_image

def main(args):
    MODEL_DIMS = (args.inference_width, args.inference_height)
    save_dir = "runs"
    os.makedirs(save_dir, exist_ok=True)

    print(f"Loading {args.model}")
    providers = [
        # 'CoreMLExecutionProvider',
        'CPUExecutionProvider']
    session = ort.InferenceSession(args.model, providers=providers)

    print(f"provider: {session.get_providers()[0]}")
    print(f"input size: {MODEL_DIMS[0]}x{MODEL_DIMS[1]}")
    print(f"method: '{args.method}'")

    print(f"processing: {args.style}")
    try:
        style_image_cv = cv2.imread(args.style)
        if style_image_cv is None: raise FileNotFoundError(f"Could not read: {args.style}")
        if args.method == 'letterbox':
            style_tensor, _ = preprocess_letterbox(style_image_cv, MODEL_DIMS)
        else: style_tensor, _ = preprocess_stretch(style_image_cv, MODEL_DIMS)
            
    except Exception as e:
        print(f"Error: {e}")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Can't open webcam")
        return
        
    cv2.namedWindow('StyleNet', cv2.WINDOW_NORMAL)
    is_frozen = False
    last_live_frame, display_frame = None, None

    while True:
        if not is_frozen:
            ret, frame = cap.read()
            if not ret: break
            last_live_frame = cv2.flip(frame, 1)
            display_frame = last_live_frame
        
        if display_frame is not None:
            cv2.imshow('StyleNet', display_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27: break
        elif key == ord(' '):

            # freez ecamera, place text, and do inference
            is_frozen = not is_frozen
            if is_frozen:
                print(f"\n[{datetime.now().strftime('%H:%M:%S')}] running inference...")
                frozen_frame = last_live_frame.copy()
                original_dims = (frozen_frame.shape[1], frozen_frame.shape[0]) # W, H

                cv2.putText(frozen_frame, "Stylizing...", (20, 50), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 255), 1)
                cv2.imshow('StyleNet', frozen_frame)
                cv2.waitKey(1)

                if args.method == 'letterbox':
                    content_tensor, crop_info = preprocess_letterbox(last_live_frame, MODEL_DIMS)
                else: content_tensor, crop_info = preprocess_stretch(last_live_frame, MODEL_DIMS)

                input_feed = {'content': content_tensor.numpy(), 'style': style_tensor.numpy()}

                start_time = time.time()
                output_np = session.run(['stylized'], input_feed)[0]
                end_time = time.time()
                print(f"completed in {end_time - start_time:.4f}s")
                
                # idk if python has switch statements or not and its late but this works
                if args.method == 'letterbox':
                    stylized_bgr = postprocess_letterbox(torch.from_numpy(output_np), crop_info, original_dims, args.brightness)
                else: stylized_bgr = postprocess_stretch(torch.from_numpy(output_np), original_dims, args.brightness)

                display_frame = stylized_bgr

                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                save_path = os.path.join(save_dir, f"{timestamp}.png")
                cv2.imwrite(save_path, display_frame)
                print(f"Saved: {save_path}")
            else:
                display_frame = last_live_frame
                print("\n")
        
        if is_frozen and stylized_bgr is not None:
            display_frame = stylized_bgr
        else: display_frame = last_live_frame

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="StyleNet Webcam")
    parser.add_argument('--style', type=str, required=True, help='style image')
    parser.add_argument('--model', type=str, default='StyleNet.onnx', help='StyleNet ONNX model')
    parser.add_argument('--inference-width', type=int, default=1280, help='width of model')
    parser.add_argument('--inference-height', type=int, default=720, help='height of model')
    parser.add_argument('--method', type=str, choices=['letterbox', 'stretch'], default='letterbox', 
                        help="Preprocess method: \n" \
                        "Letterbox = image padding -> inference -> crop output back \n" \
                        "Stretch = image stretch -> inference -> stretch output back ")
    parser.add_argument('--brightness', type=int, default=15, help='0 = no brightness change')
    args = parser.parse_args()
    main(args)
    