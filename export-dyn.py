# SANet ONNX export using dynamic resolution and dynamic styles for StyleNet
# major props GlebSBrykin/SANET (github.com/glebsbrykin/sanet)
# last modified oct 9 2025 by willuhd (github.com/willuhd)

import argparse
import torch
import torch.nn as nn
from collections import OrderedDict
import os

spatial_mean_pool = nn.AdaptiveAvgPool2d((1, 1))

def calc_mean_std(feat, eps=1e-5):
    size = feat.size()
    assert (len(size) == 4)
    
    feat_mean = spatial_mean_pool(feat)
    feat_var = spatial_mean_pool(feat.pow(2)) - feat_mean.pow(2) + eps
    feat_std = feat_var.sqrt()
    
    return feat_mean, feat_std

def mean_variance_norm(feat):
    size = feat.size()
    mean, std = calc_mean_std(feat)
    normalized_feat = (feat - mean.expand(size)) / std.expand(size)
    return normalized_feat

# 500k checkpt model (better quality than StyTR2's 160k)
decoder = nn.Sequential(
    nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(512, 256, (3, 3)), nn.ReLU(),
    nn.Upsample(scale_factor=2, mode='nearest'),
    nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(256, 256, (3, 3)), nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(256, 256, (3, 3)), nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(256, 256, (3, 3)), nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(256, 128, (3, 3)), nn.ReLU(),
    nn.Upsample(scale_factor=2, mode='nearest'),
    nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(128, 128, (3, 3)), nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(128, 64, (3, 3)), nn.ReLU(),
    nn.Upsample(scale_factor=2, mode='nearest'),
    nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(64, 64, (3, 3)), nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(64, 3, (3, 3)),
)

# VGG module (for vgg_normalized.pth, to extract fixed feature weights)
# CoreML EP's main struggle is at ceil_more=True but we can't really do anything
vgg = nn.Sequential(
    nn.Conv2d(3, 3, (1, 1)),
    nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(3, 64, (3, 3)), nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(64, 64, (3, 3)), nn.ReLU(),
    nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True), # must be true to avoid repeating artifacts
    nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(64, 128, (3, 3)), nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(128, 128, (3, 3)), nn.ReLU(),
    nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
    nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(128, 256, (3, 3)), nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(256, 256, (3, 3)), nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(256, 256, (3, 3)), nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(256, 256, (3, 3)), nn.ReLU(),
    nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
    nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(256, 512, (3, 3)), nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(512, 512, (3, 3)), nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(512, 512, (3, 3)), nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(512, 512, (3, 3)), nn.ReLU(),
    nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
    nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(512, 512, (3, 3)), nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(512, 512, (3, 3)), nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(512, 512, (3, 3)), nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(512, 512, (3, 3)), nn.ReLU()
)

# creds SANet paper by Park & Lee: arxiv.org/abs/1812.02342v5
class SANet(nn.Module):
    def __init__(self, in_planes):
        super(SANet, self).__init__()
        self.f = nn.Conv2d(in_planes, in_planes, (1, 1))
        self.g = nn.Conv2d(in_planes, in_planes, (1, 1))
        self.h = nn.Conv2d(in_planes, in_planes, (1, 1))
        self.sm = nn.Softmax(dim = -1)
        self.out_conv = nn.Conv2d(in_planes, in_planes, (1, 1))
    
    # adding the style over each layer to the content image
    def forward(self, content, style):
        F = self.f(mean_variance_norm(content))
        G = self.g(mean_variance_norm(style))
        H = self.h(style)
        b, c, h, w = F.size()
        F = F.view(b, -1, w * h).permute(0, 2, 1)
        b, c, h, w = G.size()
        G = G.view(b, -1, w * h)
        S = torch.bmm(F, G)
        S = self.sm(S)
        b, c, h, w = H.size()
        H = H.view(b, -1, w * h)
        O = torch.bmm(H, S.permute(0, 2, 1))
        b, c, h, w = content.size()
        O = O.view(b, c, h, w)
        O = self.out_conv(O)
        O += content # preserve content but add style
        return O

class Transform(nn.Module):
    def __init__(self, in_planes):
        super(Transform, self).__init__()
        self.sanet4_1 = SANet(in_planes = in_planes)
        self.sanet5_1 = SANet(in_planes = in_planes)
        self.upsample5_1 = nn.Upsample(scale_factor=2, mode='nearest')
        self.merge_conv_pad = nn.ReflectionPad2d((1, 1, 1, 1))
        self.merge_conv = nn.Conv2d(in_planes, in_planes, (3, 3))
    def forward(self, content4_1, style4_1, content5_1, style5_1):
        return self.merge_conv(self.merge_conv_pad(self.sanet4_1(content4_1, style4_1) + 
                                                   self.upsample5_1(self.sanet5_1(content5_1, style5_1))))

class SANet_Inference_Model(nn.Module):
    def __init__(self, vgg_encoder, transform, decoder):
        super().__init__()
        enc_layers = list(vgg_encoder.children())
        self.enc_1 = nn.Sequential(*enc_layers[:4])
        self.enc_2 = nn.Sequential(*enc_layers[4:11])
        self.enc_3 = nn.Sequential(*enc_layers[11:18])
        self.enc_4 = nn.Sequential(*enc_layers[18:31])
        self.enc_5 = nn.Sequential(*enc_layers[31:44])
        self.transform = transform
        self.decoder = decoder

    def forward(self, content, style):
        style_feat_1 = self.enc_1(style)
        style_feat_2 = self.enc_2(style_feat_1)
        style_feat_3 = self.enc_3(style_feat_2)
        style_feat_4 = self.enc_4(style_feat_3)
        style_feat_5 = self.enc_5(style_feat_4)
        content_feat_1 = self.enc_1(content)
        content_feat_2 = self.enc_2(content_feat_1)
        content_feat_3 = self.enc_3(content_feat_2)
        content_feat_4 = self.enc_4(content_feat_3)
        content_feat_5 = self.enc_5(content_feat_4)
        stylized_features = self.transform(content_feat_4, style_feat_4, content_feat_5, style_feat_5)
        stylized_image = self.decoder(stylized_features)
        return stylized_image

def main(args):
    device = torch.device("cpu") # change to cuda/mps !
    vgg_encoder = vgg
    transform_net = Transform(in_planes=512) # 512 hidden layers
    decoder_net = decoder
    
    print("Loading weights ...")
    try:
        vgg_encoder.load_state_dict(torch.load(args.vgg_path, map_location=device))
        transform_net.load_state_dict(torch.load(args.transform_path, map_location=device))
        decoder_state_dict = torch.load(args.decoder_path, map_location=device)

        # load weights  Hack
        if next(iter(decoder_state_dict)).startswith('module.'):
            new_state_dict = OrderedDict((k[7:], v) for k, v in decoder_state_dict.items())
            decoder_net.load_state_dict(new_state_dict)
        else: decoder_net.load_state_dict(decoder_state_dict)
    except FileNotFoundError as e:
        print(f"Weight file not found {e}")
        exit()

    inference_model = SANet_Inference_Model(vgg_encoder, transform_net, decoder_net)
    inference_model.to(device).eval()
    
    print(f"Creating: {args.h}x{args.w})")
    dummy_input = torch.randn(1, 3, args.h, args.w, requires_grad=False, device=device)

    print(f"Exporting to {args.output_path}...")
    
    try:
        torch.onnx.export(
            inference_model,
            (dummy_input, dummy_input),
            args.output_path,
            export_params=True,
            opset_version=args.opset,
            do_constant_folding=True,
            input_names=['content', 'style'],
            output_names=['stylized'],

            # dynamic resolution (doesn't hurt performance)
            dynamic_axes={
                'content': {0: 'batch_size', 2: 'height', 3: 'width'},
                'style': {0: 'batch_size', 2: 'height', 3: 'width'},
                'stylized': {0: 'batch_size', 2: 'height', 3: 'width'}
            }
        )
        print("\n" + "="*50)
        print(f"Model saved to {args.output_path}")
        print("="*50 + "\n")
    except Exception as e:
        print("\n" + "!"*50)
        print(f"Failed !!! : {e}")
        print("!"*50 + "\n")
        return

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="StyleNet ONNX Exporter based on SANet")
    parser.add_argument('--vgg', type=str, default='./models/vgg_normalised.pth')
    parser.add_argument('--decoder', type=str, default='./models/decoder_iter_500000.pth')
    parser.add_argument('--transform', type=str, default='./models/transformer_iter_500000.pth')
    
    # this does not change the dynamic resolution property of model (we have dynamic axes already)
    # providing dummy inputs just ensures the model doesn't have a compile failure at runtime
    parser.add_argument('-h', type=int, default=512, help="dummy width")
    parser.add_argument('-w', type=int, default=768, help="dummy height")
    
    # for opsets 17+, not fully supported by torch so be careful, 17 is recommended
    parser.add_argument('--opset', type=int, default=17, help="opset")
    parser.add_argument('--output', type=str, default="sanet_dynamic.onnx", help="export modelfile path")
    
    args = parser.parse_args()
    
    for path in [args.vgg_path, args.decoder_path, args.transform_path]:
        if not os.path.exists(path):
            print(f" Weight file not found at {path}")
            exit()
            
    main(args)
