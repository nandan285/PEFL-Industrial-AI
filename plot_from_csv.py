import csv
import matplotlib.pyplot as plt

# CSV se data read karne ka function
def load_metrics_from_csv(filename):
    epochs = []
    accuracy = []
    loss = []
    with open(filename, mode='r') as file:
        csv_reader = csv.DictReader(file)
        for row in csv_reader:
            epochs.append(int(row['Round']))
            accuracy.append(float(row['Accuracy']))
            loss.append(float(row['Loss']))
    return epochs, accuracy, loss

# 1. Apni dono CSV files load karo 
epochs_05, acc_05, loss_05 = load_metrics_from_csv("results/metrics_eps_1.25.csv")
epochs_20, acc_20, loss_20 = load_metrics_from_csv("results/metrics_eps_2.0.csv")

# 2. Common Y-axis limits set karna comparison ke liye
# Accuracy percentage me hoti hai, isliye 0 se 100 fix karna sabse best hai
acc_y_limit = [0, 100]  

# Loss ke liye dono CSVs me jo sabse bada loss hai usme thoda padding (0.5) add kar denge
max_loss_value = max(max(loss_05), max(loss_20))
loss_y_limit = [0, max_loss_value + 0.5]

# Paper style settings
plt.style.use('default')
color = 'tab:blue'

# --- Fig 3(a): Accuracy (ε = 0.5) ---
plt.figure(figsize=(5, 4))
plt.plot(epochs_05, acc_05, color=color, linewidth=2)
plt.ylim(acc_y_limit)  # Y-axis fix kiya
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("(a) Accuracy for ε = 1.25")
plt.grid(True)
plt.tight_layout()
plt.savefig("results/Fig_3a.png")
plt.close()

# --- Fig 3(b): Loss (ε = 0.5) ---
plt.figure(figsize=(5, 4))
plt.plot(epochs_05, loss_05, color=color, linewidth=2)
plt.ylim(loss_y_limit)  # Y-axis fix kiya
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("(b) Loss for ε = 1.25")
plt.grid(True)
plt.tight_layout()
plt.savefig("results/Fig_3b.png")
plt.close()

# --- Fig 3(c): Accuracy (ε = 2.0) ---
plt.figure(figsize=(5, 4))
plt.plot(epochs_20, acc_20, color=color, linewidth=2)
plt.ylim(acc_y_limit)  # Y-axis fix kiya (Same as Fig 3a)
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("(c) Accuracy for ε = 2.0")
plt.grid(True)
plt.tight_layout()
plt.savefig("results/Fig_3c.png")
plt.close()

# --- Fig 3(d): Loss (ε = 2.0) ---
plt.figure(figsize=(5, 4))
plt.plot(epochs_20, loss_20, color=color, linewidth=2)
plt.ylim(loss_y_limit)  # Y-axis fix kiya (Same as Fig 3b)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("(d) Loss for ε = 2.0")
plt.grid(True)
plt.tight_layout()
plt.savefig("results/Fig_3d.png")
plt.close()

print("Graphs generated with matching Y-axis limits for accurate comparison!")