#!/bin/bash

models="models"
url="https://file.garden/aJSHHExjjB1KFGN6/StyleNet/"

vggModels=(
    "models/vgg_normalised.pth"
    "models/transformer_iter_500000.pth"
    "models/decoder_iter_500000.pth"
)

styleNet=("stylenet.onnx")

if [ ! -d "$models" ]; then
    echo "Making directory $models"
    mkdir -p "$models"
else
    echo
fi

download_file() {
    local remote_path=$1
    local target_dir=$2
    local filename=$(basename "$remote_path")
    local local_path="$target_dir/$filename"
    local full_url="${url}${remote_path}"

    if [ -f "$local_path" ]; then
        echo "Skipping $filename, already exists"
    else
        echo "Downloading $filename to $local_path"
        if curl -L -o "$local_path" "$full_url"; then
            echo "   Download finished for $filename"
        else
            echo "   Failed to download $filename from $full_url"
            rm -f "$local_path"
        fi
    fi
}

for file_path in "${vggModels[@]}"; do
    download_file "$file_path" "$models"
done

for file_name in "${styleNet[@]}"; do
    download_file "$file_name" "."
done

echo "All files downloaded"
