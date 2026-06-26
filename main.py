# main.py - BẢN ĐẦY ĐỦ
import torch
import torch.nn as nn
import torch.optim as optim
from data_loader import get_data_loaders
from models import CNN_Base, CNN_Improved
from train_eval import train_and_evaluate, test_model

def run_experiment(model, optimizer, num_epochs, exp_name):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader = get_data_loaders()
    criterion = nn.CrossEntropyLoss()
    
    history = train_and_evaluate(
        model, train_loader, val_loader, optimizer, criterion, 
        num_epochs, device, exp_name
    )
    
    test_acc = test_model(model, test_loader, device, exp_name)
    
    return {
        'name': exp_name,
        'history': history,
        'test_acc': test_acc
    }

def main():
    NUM_EPOCHS = 5  
    
    print("\n" + "="*70)
    print("🔬 CIFAR-10 CNN OPTIMIZATION EXPERIMENTS")
    print("="*70)
    
    results = []
    
    # ==================== B1: MÔ HÌNH CƠ SỞ ====================
    print("\n🔵 B1: BASE CNN (SGD, no BatchNorm, no Dropout)")
    print("-"*50)
    
    model1 = CNN_Base()
    opt1 = optim.SGD(model1.parameters(), lr=0.01, momentum=0.0)
    res1 = run_experiment(model1, opt1, NUM_EPOCHS, "Base_CNN_SGD")
    results.append(res1)
    
    # ==================== B2: MÔ HÌNH CẢI TIẾN ====================
    print("\n🟢 B2: IMPROVED CNN (BatchNorm + Dropout)")
    print("-"*50)
    
    # 2.1 SGD + Momentum
    print("\n--- 2.1: SGD + Momentum (dropout=0.25) ---")
    model2 = CNN_Improved(dropout_rate=0.25)
    opt2 = optim.SGD(model2.parameters(), lr=0.01, momentum=0.9)
    res2 = run_experiment(model2, opt2, NUM_EPOCHS, "Improved_SGD_Momentum")
    results.append(res2)
    
    # 2.2 Adam (dropout=0.25)
    print("\n--- 2.2: Adam (dropout=0.25) ---")
    model3 = CNN_Improved(dropout_rate=0.25)
    opt3 = optim.Adam(model3.parameters(), lr=0.001)
    res3 = run_experiment(model3, opt3, NUM_EPOCHS, "Improved_Adam")
    results.append(res3)
    
    # 2.3 Adam (dropout=0.5)
    print("\n--- 2.3: Adam (dropout=0.5) ---")
    model4 = CNN_Improved(dropout_rate=0.5)
    opt4 = optim.Adam(model4.parameters(), lr=0.001)
    res4 = run_experiment(model4, opt4, NUM_EPOCHS, "Improved_Adam_Dropout05")
    results.append(res4)
    
    # ==================== B3: BẢNG SO SÁNH ====================
    print("\n\n" + "="*80)
    print("📊 B3: BẢNG SO SÁNH KẾT QUẢ")
    print("="*80)
    
    print(f"\n{'Mô hình':<30} | {'Train Loss':<12} | {'Val Acc (%)':<12} | {'Test Acc (%)':<12} | {'Time (s)':<10} | {'Converge'}")
    print("-"*90)
    
    for r in results:
        h = r['history']
        print(f"{r['name']:<30} | {h['train_losses'][-1]:<12.4f} | {h['best_val_acc']:<12.2f} | {r['test_acc']:<12.2f} | {h['total_time']:<10.2f} | {h['convergence']}")
    
    print("="*90)
    
    # ==================== B4: KẾT LUẬN ====================
    print("\n\n" + "="*80)
    print("🎯 B4: KẾT LUẬN")
    print("="*80)
    
    # Tìm mô hình tốt nhất
    best = max(results, key=lambda x: x['test_acc'])
    worst = min(results, key=lambda x: x['test_acc'])
    
    print(f"\n✅ MÔ HÌNH TỐT NHẤT: {best['name']}")
    print(f"   • Test Accuracy: {best['test_acc']:.2f}%")
    print(f"   • Validation Accuracy: {best['history']['best_val_acc']:.2f}%")
    print(f"   • Training Loss (cuối): {best['history']['train_losses'][-1]:.4f}")
    print(f"   • Thời gian huấn luyện: {best['history']['total_time']:.2f} giây")
    print(f"   • Epoch hội tụ: {best['history']['convergence']}")
    
    print(f"\n📉 MÔ HÌNH KÉM NHẤT: {worst['name']}")
    print(f"   • Test Accuracy: {worst['test_acc']:.2f}%")
    
    print("\n📝 GIẢI THÍCH:")
    print("   1. Batch Normalization: Giúp ổn định huấn luyện, tăng tốc hội tụ")
    print("   2. Dropout (0.25): Ngăn overfitting, cải thiện tổng quát hóa")
    print("   3. Adam Optimizer: Hội tụ nhanh nhất, accuracy cao nhất")
    print(f"   4. Cải thiện tổng: +{best['test_acc'] - worst['test_acc']:.2f}% so với baseline")
    
    print("\n" + "="*80)
    print("✅ HOÀN THÀNH!")
    print("="*80)

if __name__ == "__main__":
    main()