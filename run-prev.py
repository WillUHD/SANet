# run a camera demo + previews !
# last modified oct 9 2025 by willuhd (github.com/willuhd)

import argparse
import onnxruntime as ort
import numpy as np
import cv2
import time
import torch
import torchvision.transforms.functional as F
import os
from datetime import datetime
import math
import threading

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

def create_image_grid(images, grid_shape, cell_size, final_dims):
    grid_h, grid_w = grid_shape
    cell_h, cell_w = cell_size
    canvas = np.full((grid_h * cell_h, grid_w * cell_w, 3), 40, dtype=np.uint8)
    for i, img in enumerate(images):
        if i >= grid_h * grid_w: break
        row, col = i // grid_w, i % grid_w
        y_start, x_start = row * cell_h, col * cell_w
        
        if img.shape[0] != cell_h or img.shape[1] != cell_w:
            img_resized = cv2.resize(img, (cell_w, cell_h))
        else:
            img_resized = img
        canvas[y_start:y_start + cell_h, x_start:x_start + cell_w] = img_resized
    
    return cv2.resize(canvas, final_dims)

click_info = {"clicked": False, "coords": (0, 0)}

def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        click_info["clicked"] = True
        click_info["coords"] = (x, y)

def run_inference_thread(session, input_feed, result_dict):
    output_np = session.run(['stylized'], input_feed)[0]
    result_dict['output'] = output_np

def main(args):
    FULL_RES_DIMS = (args.inference_width, args.inference_height)
    THUMBNAIL_DIMS = (256, 144)
    
    save_dir = "runs"
    os.makedirs(save_dir, exist_ok=True)

    style_dir = args.style_dir
    if not os.path.isdir(style_dir):
        print(f"Error: Style directory not found at '{style_dir}'")
        return
    style_image_paths = sorted([os.path.join(style_dir, f) for f in os.listdir(style_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    if not style_image_paths:
        print(f"Error: No images found in '{style_dir}'")
        return

    print(f"Loading {args.model}")
    providers = ['CPUExecutionProvider']
    session = ort.InferenceSession(args.model, providers=providers)

    print(f"provider: {session.get_providers()[0]}")
    print(f"Full inference size: {FULL_RES_DIMS[0]}x{FULL_RES_DIMS[1]}")
    print(f"method: '{args.method}'")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Can't open webcam")
        return
        
    cv2.namedWindow('StyleNet', cv2.WINDOW_NORMAL)
    cv2.setMouseCallback('StyleNet', mouse_callback)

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
        if key == ord('q'): break
        elif key == ord(' '):
            is_frozen = not is_frozen
            if is_frozen:
                print(f"\n[{datetime.now().strftime('%H:%M:%S')}] entering style selection...")
                frozen_frame = last_live_frame.copy()
                click_info["clicked"] = False
                
                window_h, window_w, _ = frozen_frame.shape
                window_aspect = window_w / window_h

                num_styles = len(style_image_paths)
                best_layout = (1, num_styles)
                min_aspect_diff = float('inf')

                for c in range(1, num_styles + 1):
                    r = math.ceil(num_styles / c)
                    grid_aspect = (c * 16) / (r * 9) 
                    diff = abs(grid_aspect - window_aspect)
                    if diff < min_aspect_diff:
                        min_aspect_diff = diff
                        best_layout = (r, c)
                
                rows, cols = best_layout
                cell_w = window_w // cols
                cell_h = window_h // rows
                CELL_DISPLAY_DIMS = (cell_w, cell_h)

                grid_images = [cv2.imread(p) for p in style_image_paths if cv2.imread(p) is not None]
                
                grid_canvas = create_image_grid(grid_images, (rows, cols), CELL_DISPLAY_DIMS, (window_w, window_h))
                cv2.imshow('StyleNet', grid_canvas)
                cv2.waitKey(1)
                
                print("generating thumbnail previews...")
                
                cancelled = False
                for i in range(len(grid_images)):
                    style_img_cv = grid_images[i]
                    if args.method == 'letterbox':
                        content_tensor, _ = preprocess_letterbox(frozen_frame, THUMBNAIL_DIMS)
                        style_tensor, _ = preprocess_letterbox(style_img_cv, THUMBNAIL_DIMS)
                    else:
                        content_tensor, _ = preprocess_stretch(frozen_frame, THUMBNAIL_DIMS)
                        style_tensor, _ = preprocess_stretch(style_img_cv, THUMBNAIL_DIMS)

                    input_feed = {'content': content_tensor.numpy(), 'style': style_tensor.numpy()}
                    output_np = session.run(['stylized'], input_feed)[0]
                    preview_bgr = postprocess_stretch(torch.from_numpy(output_np), CELL_DISPLAY_DIMS, args.brightness)
                    
                    grid_images[i] = preview_bgr
                    grid_canvas = create_image_grid(grid_images, (rows, cols), CELL_DISPLAY_DIMS, (window_w, window_h))
                    cv2.imshow('StyleNet', grid_canvas)
                    k = cv2.waitKey(1) & 0xFF
                    if k == 27 or k == ord('q'): 
                        cancelled = True
                        break
                
                if cancelled:
                    is_frozen = False
                    print("selection cancelled, returning to live view.")
                    continue
                
                print("previews generated. click a style to apply.")

                selected_index = -1
                while True:
                    if click_info["clicked"]:
                        _, _, win_rect_w, win_rect_h = cv2.getWindowImageRect('StyleNet')
                        if win_rect_w <= 0 or win_rect_h <= 0: continue
                        x_scale = window_w / win_rect_w
                        y_scale = window_h / win_rect_h

                        x, y = click_info["coords"]
                        mapped_x, mapped_y = int(x * x_scale), int(y * y_scale)

                        col_clicked, row_clicked = mapped_x // cell_w, mapped_y // cell_h
                        clicked_idx = row_clicked * cols + col_clicked
                        if 0 <= clicked_idx < num_styles:
                            selected_index = clicked_idx
                            break
                        click_info["clicked"] = False
                    k = cv2.waitKey(20) & 0xFF
                    if k == 27 or k == ord('q'): break
                
                if selected_index == -1:
                    is_frozen = False
                    print("selection cancelled, returning to live view.")
                    continue

                style_name = os.path.basename(style_image_paths[selected_index])
                print(f"selected style: {style_name}")
                print(f"\n[{datetime.now().strftime('%H:%M:%S')}] running full resolution inference...")
                
                chosen_style_cv = cv2.imread(style_image_paths[selected_index])
                original_dims = (frozen_frame.shape[1], frozen_frame.shape[0])
                preview_thumbnail = grid_images[selected_index]

                if args.method == 'letterbox':
                    content_tensor, crop_info = preprocess_letterbox(frozen_frame, FULL_RES_DIMS)
                    style_tensor, _ = preprocess_letterbox(chosen_style_cv, FULL_RES_DIMS)
                else:
                    content_tensor, crop_info = preprocess_stretch(frozen_frame, FULL_RES_DIMS)
                    style_tensor, _ = preprocess_stretch(chosen_style_cv, FULL_RES_DIMS)
                
                input_feed = {'content': content_tensor.numpy(), 'style': style_tensor.numpy()}

                inference_result = {}
                thread = threading.Thread(target=run_inference_thread, args=(session, input_feed, inference_result))
                
                start_time = time.time()
                thread.start()

                thumb_h = int(original_dims[1] * 0.25)
                thumb_aspect_ratio = preview_thumbnail.shape[1] / preview_thumbnail.shape[0]
                thumb_w = int(thumb_h * thumb_aspect_ratio)
                thumbnail_resized = cv2.resize(preview_thumbnail, (thumb_w, thumb_h))
                y_offset = original_dims[1] - thumb_h - 10
                x_offset = original_dims[0] - thumb_w - 10

                progress_duration = 23.0
                bar_margin = 10
                bar_height = 20
                bar_y = original_dims[1] - bar_height - bar_margin
                bar_x = bar_margin
                bar_max_width = x_offset - bar_x - 10

                while thread.is_alive():
                    elapsed_time = time.time() - start_time
                    display_update_frame = frozen_frame.copy()
                    
                    display_update_frame[y_offset:y_offset+thumb_h, x_offset:x_offset+thumb_w] = thumbnail_resized
                    
                    progress = min(elapsed_time / progress_duration, 1.0)
                    current_bar_width = int(bar_max_width * progress)

                    cv2.rectangle(display_update_frame, (bar_x, bar_y), (bar_x + bar_max_width, bar_y + bar_height), (50, 50, 50), -1)
                    if current_bar_width > 0:
                        cv2.rectangle(display_update_frame, (bar_x, bar_y), (bar_x + current_bar_width, bar_y + bar_height), (0, 255, 255), -1)
                    cv2.rectangle(display_update_frame, (bar_x, bar_y), (bar_x + bar_max_width, bar_y + bar_height), (255, 255, 255), 1)

                    timer_text = f"StyleNet with {style_name} ({elapsed_time:.2f}s)"
                    cv2.putText(display_update_frame, timer_text, (20, 50), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 0, 0), 1, cv2.LINE_AA)
                    cv2.putText(display_update_frame, timer_text, (20, 50), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 255), 1, cv2.LINE_AA)
                    
                    cv2.imshow('StyleNet', display_update_frame)
                    cv2.waitKey(30)
                
                thread.join()
                end_time = time.time()
                output_np = inference_result['output']
                print(f"completed in {end_time - start_time:.4f}s")
                
                if args.method == 'letterbox':
                    stylized_bgr = postprocess_letterbox(torch.from_numpy(output_np), crop_info, original_dims, args.brightness)
                else:
                    stylized_bgr = postprocess_stretch(torch.from_numpy(output_np), original_dims, args.brightness)
                
                display_frame = stylized_bgr
                
                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                style_name_no_ext = os.path.splitext(style_name)[0]
                save_path = os.path.join(save_dir, f"{timestamp}_{style_name_no_ext}.png")
                cv2.imwrite(save_path, display_frame)
                print(f"saved: {save_path}")

            else:
                print("\nreturning to live view.")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="StyleNet Webcam")
    parser.add_argument('--style-dir', type=str, default='style', help='Directory containing style images')
    parser.add_argument('--model', type=str, default='stylenet.onnx', help='StyleNet ONNX model')
    parser.add_argument('--inference-width', type=int, default=1280, help='width of model for full resolution')
    parser.add_argument('--inference-height', type=int, default=720, help='height of model for full resolution')
    parser.add_argument('--method', type=str, choices=['letterbox', 'stretch'], default='letterbox', 
                        help="Preprocess method: \n" \
                        "Letterbox = image padding -> inference -> crop output back \n" \
                        "Stretch = image stretch -> inference -> stretch output back ")
    parser.add_argument('--brightness', type=int, default=15, help='0 = no brightness change')
    args = parser.parse_args()
    main(args)