import os
from PIL import Image
import oemer
from oemer.inference import inference
from oemer import MODULE_PATH

print("Oemer imported successfully from:", getattr(oemer, '__file__', 'Unknown'))
print("Module path:", MODULE_PATH)

print("\nTo prove it's installed and ready, generating an empty test image...")
img_path = "test_empty.png"
Image.new('RGB', (800, 600), color='white').save(img_path)

print("\nRunning inference (this will trigger checkpoint downloads if missing)...")
chk_path = os.path.join(MODULE_PATH, "checkpoints/unet_big")

try:
    # use_tf=False means it uses ONNX Runtime which is fast and already installed via uv
    staff_symbols_map, _ = inference(chk_path, img_path, use_tf=False)
    print("\nSUCCESS! Inference completed.")
    print(f"Result matrix shape: {staff_symbols_map.shape}")
except Exception as e:
    print(f"\nERROR during inference: {e}")
finally:
    if os.path.exists(img_path):
        os.remove(img_path)
