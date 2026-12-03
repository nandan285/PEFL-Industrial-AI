import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/delta_vs_accuracy.csv")

plt.figure(figsize=(7, 5))
# Delta values ko log scale ya string format mein plot karo
plt.plot(df['Delta'].astype(str), df['Accuracy'], marker='o', color='purple', linewidth=2)

plt.xlabel('Privacy Parameter $\delta$')
plt.ylabel('Test Accuracy (%)')
plt.title('Real Data: $\delta$ vs. Accuracy')
plt.grid(True)
plt.savefig("results/Fig_4a_Real_Delta_Accuracy.png")
plt.show()