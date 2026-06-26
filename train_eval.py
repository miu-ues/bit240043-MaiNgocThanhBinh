# train_eval.py
import torch
import time

def train_and_evaluate(model, train_loader, val_loader, optimizer, criterion, num_epochs, device, name=""):
    model.to(device)
    
    train_losses = []
    val_accs = []
    best_acc = 0.0
    
    start_time = time.time()
    
    print(f"\n🚀 Training {name} on {device}...")
    print("-" * 60)
    
    for epoch in range(1, num_epochs + 1):
        # TRAIN
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        avg_loss = running_loss / len(train_loader)
        train_acc = 100 * correct / total
        train_losses.append(avg_loss)
        
        # VALIDATION
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        val_acc = 100 * correct / total
        val_accs.append(val_acc)
        
        if val_acc > best_acc:
            best_acc = val_acc
        
        # In kết quả mỗi 5 epochs
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{num_epochs} | Loss: {avg_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")
    
    total_time = time.time() - start_time
    
    # Tìm epoch hội tụ
    convergence = find_convergence(val_accs)
    
    print(f"\n✅ {name} done! Time: {total_time:.2f}s | Best Val: {best_acc:.2f}% | Converge: epoch {convergence}")
    
    return {
        'train_losses': train_losses,
        'val_accs': val_accs,
        'best_val_acc': best_acc,
        'total_time': total_time,
        'convergence': convergence
    }

def test_model(model, test_loader, device, name=""):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    acc = 100 * correct / total
    print(f"🎯 {name} Test Accuracy: {acc:.2f}%")
    return acc

def find_convergence(accuracies, threshold=0.5, patience=3):
    """Tìm epoch bắt đầu hội tụ"""
    if len(accuracies) < patience:
        return len(accuracies)
    for i in range(patience, len(accuracies)):
        if abs(accuracies[i] - accuracies[i-patience]) < threshold:
            return i + 1
    return len(accuracies)