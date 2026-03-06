import urllib.request
import os
import ssl
from oemer import MODULE_PATH

CHECKPOINTS_URL = {
    "1st_model.onnx": "https://github.com/BreezeWhite/oemer/releases/download/checkpoints/1st_model.onnx",
    "1st_weights.h5": "https://github.com/BreezeWhite/oemer/releases/download/checkpoints/1st_weights.h5",
    "2nd_model.onnx": "https://github.com/BreezeWhite/oemer/releases/download/checkpoints/2nd_model.onnx",
    "2nd_weights.h5": "https://github.com/BreezeWhite/oemer/releases/download/checkpoints/2nd_weights.h5"
}

def download_file(title, url, save_path):
    print(f"\n[START] Downloading {title} ({url}) ...")
    try:
        # Create unverified context if SSL fails
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        
        with urllib.request.urlopen(url, context=ctx) as response, open(save_path, 'wb') as out_file:
            # We don't need a progress bar, just block until done so we don't spam terminal
            data = response.read()
            out_file.write(data)
        print(f"[SUCCESS] Saved {title} to {save_path} ({os.path.getsize(save_path) / 1024 / 1024:.1f} MB)")
    except Exception as e:
        print(f"[ERROR] Failed to download {title}: {e}")

def main():
    print(f"Oemer Module Path: {MODULE_PATH}")
    for title, url in CHECKPOINTS_URL.items():
        save_dir = "unet_big" if title.startswith("1st") else "seg_net"
        full_dir = os.path.join(MODULE_PATH, "checkpoints", save_dir)
        os.makedirs(full_dir, exist_ok=True)
        
        # Oemer hardcodes the expectation of "model.onnx" and "weights.h5" inside these folders
        save_name = title.split("_")[1]
        save_path = os.path.join(full_dir, save_name)
        
        if not os.path.exists(save_path) or os.path.getsize(save_path) < 1024:
            download_file(title, url, save_path)
        else:
            print(f"[SKIP] {save_path} already exists ({os.path.getsize(save_path) / 1024 / 1024:.1f} MB)")

if __name__ == "__main__":
    main()
