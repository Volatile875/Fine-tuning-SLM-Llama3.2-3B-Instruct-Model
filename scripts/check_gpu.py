import torch
import platform
import psutil

print("=" * 55)
print("LLAMA FINE-TUNING - HARDWARE DIAGNOSTICS")
print("=" * 55)

print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

ram = psutil.virtual_memory()

print("Total RAM:", round(ram.total / 1024**3, 2), "GB")
print("Available RAM:", round(ram.available / 1024**3, 2), "GB")

if torch.cuda.is_available():

    print("\nGPU:", torch.cuda.get_device_name(0))

    props = torch.cuda.get_device_properties(0)

    print("Compute capability:", torch.cuda.get_device_capability(0))

    print(
        "Total VRAM:",
        round(props.total_memory / 1024**3, 2),
        "GB"
    )

    free, total = torch.cuda.mem_get_info(0)

    print(
        "Free VRAM:",
        round(free / 1024**3, 2),
        "GB"
    )

    print(
        "Used VRAM:",
        round((total - free) / 1024**3, 2),
        "GB"
    )

else:
    print("\nWARNING: CUDA GPU not detected.")

print("\nDiagnostics completed.")
print("=" * 55)
