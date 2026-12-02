"""Match MuJoCo's NVIDIA EGL device to the leased CUDA card by PCI address."""

import argparse
import ctypes
import json
import os
import subprocess
import sys

EGL_CUDA_DEVICE_NV = 0x323A
MUJOCO_DEVICE_LIMIT = 10


def egl_cuda_devices():
    library = ctypes.CDLL("libEGL.so.1")
    get_proc = library.eglGetProcAddress
    get_proc.argtypes = [ctypes.c_char_p]
    get_proc.restype = ctypes.c_void_p
    query_address = get_proc(b"eglQueryDevicesEXT")
    attribute_address = get_proc(b"eglQueryDeviceAttribEXT")
    if not query_address or not attribute_address:
        raise RuntimeError("EGL NVIDIA device enumeration is unavailable")
    query = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
                            ctypes.POINTER(ctypes.c_int))(query_address)
    attribute = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int,
                                ctypes.POINTER(ctypes.c_ssize_t))(attribute_address)
    count = ctypes.c_int()
    devices = (ctypes.c_void_p * MUJOCO_DEVICE_LIMIT)()
    if not query(len(devices), devices, ctypes.byref(count)):
        raise RuntimeError("EGL refused to enumerate the render devices")

    cuda = ctypes.CDLL("libcuda.so.1")
    if cuda.cuInit(0):
        raise RuntimeError("CUDA driver initialization failed during PCI lookup")
    addresses = {}
    for index, device in enumerate(devices[:count.value]):
        ordinal = ctypes.c_ssize_t()
        if attribute(device, EGL_CUDA_DEVICE_NV, ctypes.byref(ordinal)):
            address = ctypes.create_string_buffer(32)
            if cuda.cuDeviceGetPCIBusId(address, len(address), ordinal.value):
                raise RuntimeError(f"Cannot determine PCI address of EGL device {index}")
            addresses[index] = address.value.decode().lower()
    return addresses


def leased_pci(gpu):
    pci = subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-gpu=pci.bus_id", "--format=csv,noheader"],
        text=True,
    ).strip().lower()
    domain, bus, device = pci.split(":")
    return f"{int(domain, 16):04x}:{bus}:{device}"


def egl_ordinal(gpu):
    pci = leased_pci(gpu)
    candidates = [index for index, address in egl_cuda_devices().items() if address == pci]
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one NVIDIA EGL device for GPU {gpu} at PCI {pci}, found {candidates}")
    return {"egl_device": candidates[0], "pci_bus_id": pci}


def pin_egl_device():
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    # Query physical ordinals in a separate process. The caller retains its CUDA mask.
    environment = os.environ.copy()
    environment.pop("CUDA_VISIBLE_DEVICES", None)
    environment.pop("CUDA_DEVICE_ORDER", None)
    result = json.loads(subprocess.check_output([sys.executable, __file__, gpu], env=environment, text=True))
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(result["egl_device"])
    print(f"MuJoCo renderer {result}, CUDA lease {gpu}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu")
    args = parser.parse_args()
    print(json.dumps(egl_ordinal(args.gpu)))


if __name__ == "__main__":
    main()
