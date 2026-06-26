import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
import time

# ==================== DATA ====================
def get_data():
    print("Đang tải dữ liệu...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    train = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    test = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    val_size = int(len(train) * 0.2)
    train, val = random_split(train, [len(train)-val_size, val_size])
    return (DataLoader(train, 64, shuffle=True), 
            DataLoader(val, 64, shuffle=False), 
            DataLoader(test, 64, shuffle=False))

# ==================== MODELS ====================
class CNN_Base(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64*4*4, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, 64*4*4)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

class CNN_Improved(nn.Module):
    def __init__(self, dropout=0.25):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64*4*4, 256)
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(256, 128)
        self.drop2 = nn.Dropout(dropout)
        self.fc3 = nn.Linear(128, 10)
    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = x.view(-1, 64*4*4)
        x = F.relu(self.fc1(x))
        x = self.drop1(x)
        x = F.relu(self.fc2(x))
        x = self.drop2(x)
        x = self.fc3(x)
        return x

# ==================== TRAIN ====================
def train_model(model, train_loader, val_loader, optimizer, epochs, device, name):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    best_acc = 0
    start = time.time()
    
    print(f"\n🚀 {name}")
    for epoch in range(1, epochs+1):
        model.train()
        loss_sum = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
        
        model.eval()
        correct = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                _, pred = torch.max(model(images), 1)
                correct += (pred == labels).sum().item()
        
        avg_loss = loss_sum / len(train_loader)
        val_acc = 100 * correct / len(val_loader.dataset)
        if val_acc > best_acc:
            best_acc = val_acc
        
        print(f"  Epoch {epoch:2d}/{epochs} | Loss: {avg_loss:.4f} | Val Acc: {val_acc:.2f}%")
    
    return {'loss': avg_loss, 'val_acc': best_acc, 'time': time.time()-start}

def test_model(model, test_loader, device, name):
    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            _, pred = torch.max(model(images), 1)
            correct += (pred == labels).sum().item()
    acc = 100 * correct / len(test_loader.dataset)
    print(f"🎯 {name} Test: {acc:.2f}%")
    return acc

# ==================== MAIN ====================
def main():
    EPOCHS = 5
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"📌 Device: {device}\n")
    train_loader, val_loader, test_loader = get_data()
    
    results = []
    
    print("="*60)
    print("🔬 CIFAR-10 EXPERIMENTS (5 EPOCHS - NHANH)")
    print("="*60)
    
    # B1
    print("\n🔵 B1: Base CNN + SGD")
    model = CNN_Base()
    opt = optim.SGD(model.parameters(), lr=0.01)
    h = train_model(model, train_loader, val_loader, opt, EPOCHS, device, "Base_CNN_SGD")
    t = test_model(model, test_loader, device, "Base_CNN_SGD")
    results.append(("Base_CNN_SGD", h, t))
    
    # B2.1
    print("\n🟢 B2.1: Improved + SGD+Momentum")
    model = CNN_Improved(0.25)
    opt = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    h = train_model(model, train_loader, val_loader, opt, EPOCHS, device, "Improved_SGD_Momentum")
    t = test_model(model, test_loader, device, "Improved_SGD_Momentum")
    results.append(("Improved_SGD_Momentum", h, t))
    
    # B2.2
    print("\n🟢 B2.2: Improved + Adam")
    model = CNN_Improved(0.25)
    opt = optim.Adam(model.parameters(), lr=0.001)
    h = train_model(model, train_loader, val_loader, opt, EPOCHS, device, "Improved_Adam")
    t = test_model(model, test_loader, device, "Improved_Adam")
    results.append(("Improved_Adam", h, t))
    
    # B2.3
    print("\n🟢 B2.3: Improved + Adam + Dropout 0.5")
    model = CNN_Improved(0.5)
    opt = optim.Adam(model.parameters(), lr=0.001)
    h = train_model(model, train_loader, val_loader, opt, EPOCHS, device, "Improved_Adam_Dropout05")
    t = test_model(model, test_loader, device, "Improved_Adam_Dropout05")
    results.append(("Improved_Adam_Dropout05", h, t))
    
    # Kết quả
    print("\n" + "="*60)
    print("📊 KẾT QUẢ (5 epochs)")
    print("="*60)
    print(f"{'Mô hình':<30} | {'Loss':<10} | {'Val Acc':<10} | {'Test Acc':<10} | {'Time'}")
    print("-"*70)
    for name, h, t in results:
        print(f"{name:<30} | {h['loss']:<10.4f} | {h['val_acc']:<10.2f} | {t:<10.2f} | {h['time']:.1f}s")
    
    # Kết luận
    best = max(results, key=lambda x: x[2])
    worst = min(results, key=lambda x: x[2])
    print("\n" + "="*60)
    print(f"✅ MÔ HÌNH TỐT NHẤT: {best[0]} (Test Acc: {best[2]:.2f}%)")
    print(f"   Cải thiện: +{best[2] - worst[2]:.2f}% so với baseline")
    print("="*60)

if __name__ == "__main__":
    main()