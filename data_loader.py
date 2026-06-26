# data_loader.py - COPY NGUYÊN FILE NÀY
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split

def get_data_loaders(batch_size=64, val_split=0.2):
    """
    Hàm tải dữ liệu CIFAR-10 và chia thành train, validation, test
    """
    print("Đang tải và xử lý dữ liệu CIFAR-10...")
    
    # Transform: Chuyển ảnh sang tensor và chuẩn hóa
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    
    # Tải tập train
    full_train_dataset = torchvision.datasets.CIFAR10(
        root='./data', 
        train=True, 
        download=True, 
        transform=transform
    )
    
    # Tải tập test
    test_dataset = torchvision.datasets.CIFAR10(
        root='./data', 
        train=False, 
        download=True, 
        transform=transform
    )
    
    # Chia train thành train (80%) và validation (20%)
    val_size = int(len(full_train_dataset) * val_split)
    train_size = len(full_train_dataset) - val_size
    train_dataset, val_dataset = random_split(full_train_dataset, [train_size, val_size])
    
    # Tạo DataLoader
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"✅ Train: {len(train_dataset)} ảnh")
    print(f"✅ Validation: {len(val_dataset)} ảnh")
    print(f"✅ Test: {len(test_dataset)} ảnh")
    
    return train_loader, val_loader, test_loader

# Test thử
if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_data_loaders()
    print("\n🎯 Dữ liệu đã sẵn sàng!")