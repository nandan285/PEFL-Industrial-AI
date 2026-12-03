import torch

from collections import Counter

def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    all_preds = []
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.tolist())
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    print("Prediction distribution:", Counter(all_preds))
    return 100 * correct / total