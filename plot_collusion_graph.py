import pandas as pd
import matplotlib.pyplot as plt

# CSV load karo (Pandas iske liye best hai)
df = pd.read_csv("results/collusion_data.csv")

# Data ko pivot table mein convert karo (Epsilon aur Ratio ke hisaab se)
pivot_df = df.pivot(index='Ratio', columns='Epsilon', values='Accuracy')

# Bar Plot
ax = pivot_df.plot(kind='bar', figsize=(8, 5), color=['skyblue', 'salmon'], edgecolor='black')

plt.ylabel('Accuracy (%)')
plt.xlabel('Collusion Ratio (%)')
plt.title('Impact of Collusion on Model Accuracy')
plt.ylim([70, 95])
plt.xticks(rotation=0)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend(title='Epsilon')

plt.tight_layout()
plt.savefig("results/Fig_4_Collusion_Impact_CSV.png")
plt.show()