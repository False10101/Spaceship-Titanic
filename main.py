import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. SETUP & LOAD
train = pd.read_csv('train.csv')

# Feature Engineering for EDA only
train[['Deck', 'Num', 'Side']] = train['Cabin'].str.split('/', expand=True)
train['Group_ID'] = train['PassengerId'].apply(lambda x: int(x.split('_')[0]))
train['TotalSpend'] = train[['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']].sum(axis=1)
train['HasSpent'] = train['TotalSpend'] > 0

# Set Style
sns.set_theme(style="whitegrid")

# ==========================================
# SLIDE 4: SPACE (The Side Bias)
# ==========================================
plt.figure(figsize=(10, 6))
# Calculate percentages for better storytelling
side_transport = train.groupby('Side')['Transported'].mean() * 100
ax = sns.barplot(x=side_transport.index, y=side_transport.values, palette=['#ff6b6b', '#4ecdc4'])
plt.title('THE STRUCTURAL ANOMALY: Survival Rate by Ship Side', fontsize=16, weight='bold')
plt.ylabel('Transported Percentage (%)', fontsize=12)
plt.xlabel('Side (P = Port, S = Starboard)', fontsize=12)
plt.ylim(0, 60)
# Add labels
for i, v in enumerate(side_transport.values):
    ax.text(i, v + 1, f"{v:.1f}%", ha='center', fontsize=14, weight='bold')
plt.show()

# ==========================================
# SLIDE 5: TIME (The Booking Timeline)
# ==========================================
plt.figure(figsize=(12, 6))
# Order decks from Top (A) to Bottom (G)
deck_order = ['A', 'B', 'C', 'D', 'E', 'F', 'G']
sns.boxplot(data=train, x='Deck', y='Group_ID', order=deck_order, palette='viridis')
plt.title('THE TIMELINE: Did Late Arrivals Get Different Decks?', fontsize=16, weight='bold')
plt.ylabel('Group ID (Proxy for Booking Time)', fontsize=12)
plt.xlabel('Deck Level (A = Top, G = Bottom)', fontsize=12)
plt.show()

# ==========================================
# SLIDE 6: ENERGY (The Rich Neighborhoods)
# ==========================================
# Create a Pivot table for the heatmap
pivot_spend = train.pivot_table(index='Deck', columns='Side', values='TotalSpend', aggfunc='mean')
# Reorder index
pivot_spend = pivot_spend.reindex(deck_order)

plt.figure(figsize=(10, 6))
sns.heatmap(pivot_spend, annot=True, fmt=".0f", cmap='Greens', cbar_kws={'label': 'Avg Total Spend ($)'})
plt.title('ENERGY DENSITY: Where did the Wealthy Live?', fontsize=16, weight='bold')
plt.ylabel('Deck Level', fontsize=12)
plt.xlabel('Ship Side', fontsize=12)
plt.show()

# ==========================================
# EXTRA SLIDE: ZERO SPENDING (The Economic Cliff)
# ==========================================
plt.figure(figsize=(8, 5))
spend_transport = train.groupby('HasSpent')['Transported'].mean() * 100
ax = sns.barplot(x=['Zero Spending', 'Spenders'], y=spend_transport.values, palette='magma')
plt.title('THE ECONOMIC CLIFF: Survival by Spending Status', fontsize=16, weight='bold')
plt.ylabel('Transported Percentage (%)')
for i, v in enumerate(spend_transport.values):
    ax.text(i, v + 1, f"{v:.1f}%", ha='center', fontsize=14, weight='bold')
plt.show()