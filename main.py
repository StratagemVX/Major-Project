import torch


def main() -> None:
    cuda_available = torch.cuda.is_available()
    print(f"CUDA available: {cuda_available}")
    if cuda_available:
        print(f"Device: {torch.cuda.get_device_name(0)}")
    else:
        print("Device: CPU")


if __name__ == "__main__":
    main()
