import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── Load ──────────────────────────────────────────────────────────────────────
train = pd.read_csv('train.csv')
test  = pd.read_csv('test.csv')

# ── Minimal prep (no imputation — this is EDA only) ───────────────────────────
for df in [train, test]:
    df[['Deck', 'Num', 'Side']] = df['Cabin'].str.split('/', expand=True)
    df['TotalSpend'] = df[['RoomService','FoodCourt','ShoppingMall','Spa','VRDeck']].sum(axis=1)
    df['ZeroSpend']  = (df['TotalSpend'] == 0)

# ── Shared style ──────────────────────────────────────────────────────────────
TRANS_COL   = '#DD8452'   # orange  = Transported
NOTRANS_COL = '#4C72B0'   # blue    = Not Transported
GREY        = '#cccccc'

plt.rcParams.update({
    'font.family'       : 'DejaVu Sans',
    'axes.spines.top'   : False,
    'axes.spines.right' : False,
    'axes.spines.left'  : False,
    'axes.spines.bottom': False,
    'xtick.bottom'      : False,
    'ytick.left'        : False,
})


# ==============================================================================
# VISUAL 1 — DATA QUALITY  (horizontal bar | donut | line)
# ==============================================================================
fig1 = plt.figure(figsize=(19, 6))
fig1.suptitle('Visual 1 — Dataset Overview & Data Quality',
              fontsize=16, fontweight='bold', y=1.01)
gs = gridspec.GridSpec(1, 3, figure=fig1, wspace=0.4)


# ── 1A: Missing values — horizontal bar ──────────────────────────────────────
ax1a = fig1.add_subplot(gs[0])

missing_pct = (train.isnull().sum() / len(train) * 100).sort_values(ascending=False)
missing_pct = missing_pct[missing_pct > 0]

bar_colors = ['#d62728' if p > 5 else '#ff7f0e' if p > 2 else '#aec7e8'
              for p in missing_pct]
bars = ax1a.barh(missing_pct.index, missing_pct.values, color=bar_colors, height=0.6)
ax1a.invert_yaxis()
ax1a.set_xlabel('Missing (%)', fontsize=10)
ax1a.set_title('1A — Missing Values per Column', fontweight='bold', fontsize=11)
ax1a.set_xlim(0, missing_pct.max() * 1.35)

for bar, pct in zip(bars, missing_pct.values):
    ax1a.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
              f'{pct:.1f}%', va='center', fontsize=9)

legend_els = [
    mpatches.Patch(color='#aec7e8', label='< 2%'),
    mpatches.Patch(color='#ff7f0e', label='2–5%'),
    mpatches.Patch(color='#d62728', label='> 5%'),
]
ax1a.legend(handles=legend_els, fontsize=8, loc='lower right', frameon=False)
ax1a.tick_params(axis='y', labelsize=9)


# ── 1B: Target balance — donut chart ─────────────────────────────────────────
ax1b = fig1.add_subplot(gs[1])

counts = train['Transported'].value_counts()
labels = ['Not Transported', 'Transported']
sizes  = [counts[False], counts[True]]
colors = [NOTRANS_COL, TRANS_COL]

wedges, texts = ax1b.pie(
    sizes,
    labels=None,
    colors=colors,
    startangle=90,
    wedgeprops=dict(width=0.45, edgecolor='white', linewidth=2),
)

# center text
total = sum(sizes)
ax1b.text(0, 0.08, f'{total:,}', ha='center', va='center',
          fontsize=15, fontweight='bold', color='#333333')
ax1b.text(0, -0.18, 'passengers', ha='center', va='center',
          fontsize=9, color='#777777')

# percentage labels on wedges
for i, (wedge, val) in enumerate(zip(wedges, sizes)):
    angle  = (wedge.theta1 + wedge.theta2) / 2
    x      = 0.72 * np.cos(np.radians(angle))
    y      = 0.72 * np.sin(np.radians(angle))
    ax1b.text(x, y, f'{val/total*100:.1f}%\n({val:,})',
              ha='center', va='center', fontsize=9, fontweight='bold',
              color='white' if i == 0 else 'white')

legend_patches = [mpatches.Patch(color=c, label=l) for c, l in zip(colors, labels)]
ax1b.legend(handles=legend_patches, fontsize=9, loc='lower center',
            bbox_to_anchor=(0.5, -0.08), frameon=False, ncol=1)
ax1b.set_title('1B — Target Variable Distribution', fontweight='bold', fontsize=11)


# ── 1C: Age groups — line plot ────────────────────────────────────────────────
ax1c = fig1.add_subplot(gs[2])

bins        = [0, 12, 18, 30, 50, 120]
bin_labels  = ['<12', '12–18', '18–30', '30–50', '50+']
train['AgeGroup'] = pd.cut(train['Age'], bins=bins, labels=bin_labels)

grouped = (train.groupby('AgeGroup', observed=True)['Transported']
           .agg(['mean', 'count'])
           .reset_index())
grouped['mean'] *= 100
x = range(len(grouped))

ax1c.plot(x, grouped['mean'], color=TRANS_COL, linewidth=2.5,
          marker='o', markersize=8, zorder=3, label='Transport Rate')
ax1c.fill_between(x, grouped['mean'], alpha=0.12, color=TRANS_COL)
ax1c.axhline(50, color='grey', linestyle='--', linewidth=1, label='50% baseline')

for xi, (_, row) in zip(x, grouped.iterrows()):
    ax1c.text(xi, row['mean'] + 1.5, f"{row['mean']:.1f}%",
              ha='center', va='bottom', fontsize=8.5, fontweight='bold',
              color=TRANS_COL)
    ax1c.text(xi, row['mean'] - 4.5, f"n={int(row['count']):,}",
              ha='center', va='top', fontsize=7.5, color='#777777')

ax1c.set_xticks(list(x))
ax1c.set_xticklabels(bin_labels, fontsize=9)
ax1c.set_xlabel('Age Group', fontsize=10)
ax1c.set_ylabel('Transported Rate (%)', fontsize=10)
ax1c.set_ylim(30, 80)
ax1c.set_title('1C — Age Group vs Transported Rate', fontweight='bold', fontsize=11)
ax1c.legend(fontsize=8, frameon=False)
ax1c.spines['left'].set_visible(True)
ax1c.spines['bottom'].set_visible(True)

plt.tight_layout()
plt.savefig('visual1_data_quality.png', dpi=150, bbox_inches='tight')
print("Saved visual1_data_quality.png")
plt.show()


# ==============================================================================
# VISUAL 2 — KEY RELATIONSHIPS
# (stat callout | stacked bar | grouped bar | heatmap)
# ==============================================================================
fig2 = plt.figure(figsize=(18, 11))
fig2.suptitle('Visual 2 — Feature Relationships with Target',
              fontsize=16, fontweight='bold')
gs2 = gridspec.GridSpec(2, 2, figure=fig2, wspace=0.38, hspace=0.45)


# ── 2A: CryoSleep — big stat callout ─────────────────────────────────────────
ax2a = fig2.add_subplot(gs2[0, 0])
ax2a.set_facecolor('#f9f9f9')
ax2a.set_xlim(0, 1)
ax2a.set_ylim(0, 1)
ax2a.axis('off')
ax2a.set_title('2A — CryoSleep vs Transported Rate', fontweight='bold', fontsize=12)

cryo_rate     = train[train['CryoSleep'] == True]['Transported'].mean() * 100
not_cryo_rate = train[train['CryoSleep'] == False]['Transported'].mean() * 100
cryo_n        = train['CryoSleep'].value_counts()

# left callout — not in cryo
ax2a.add_patch(mpatches.FancyBboxPatch((0.03, 0.15), 0.42, 0.7,
               boxstyle='round,pad=0.02', color=NOTRANS_COL, alpha=0.15))
ax2a.text(0.24, 0.72, 'Not in CryoSleep', ha='center', va='center',
          fontsize=10, color='#333333', fontweight='bold')
ax2a.text(0.24, 0.50, f'{not_cryo_rate:.1f}%', ha='center', va='center',
          fontsize=30, color=NOTRANS_COL, fontweight='bold')
ax2a.text(0.24, 0.28, f'transported\nn = {cryo_n[False]:,}', ha='center', va='center',
          fontsize=9, color='#555555')

# right callout — in cryo
ax2a.add_patch(mpatches.FancyBboxPatch((0.55, 0.15), 0.42, 0.7,
               boxstyle='round,pad=0.02', color=TRANS_COL, alpha=0.15))
ax2a.text(0.76, 0.72, 'In CryoSleep', ha='center', va='center',
          fontsize=10, color='#333333', fontweight='bold')
ax2a.text(0.76, 0.50, f'{cryo_rate:.1f}%', ha='center', va='center',
          fontsize=30, color=TRANS_COL, fontweight='bold')
ax2a.text(0.76, 0.28, f'transported\nn = {cryo_n[True]:,}', ha='center', va='center',
          fontsize=9, color='#555555')

ax2a.text(0.5, 0.50, 'vs', ha='center', va='center',
          fontsize=14, color='#999999', fontstyle='italic')


# ── 2B: ZeroSpend — stacked percentage bar ────────────────────────────────────
ax2b = fig2.add_subplot(gs2[0, 1])
ax2b.set_title('2B — Spending Behavior vs Transported', fontweight='bold', fontsize=12)

spend_groups = train.groupby('ZeroSpend')['Transported'].value_counts(normalize=True).unstack()
spend_groups.index = ['Spent Something', 'Zero Spending']
spend_groups.columns = ['Not Transported', 'Transported']

spend_groups[['Not Transported', 'Transported']].plot(
    kind='bar', stacked=True, ax=ax2b,
    color=[NOTRANS_COL, TRANS_COL], edgecolor='white', linewidth=1.5, width=0.5
)

# percentage labels inside bars
for i, (idx, row) in enumerate(spend_groups.iterrows()):
    not_t = row['Not Transported']
    t     = row['Transported']
    ax2b.text(i, not_t / 2,        f'{not_t*100:.1f}%', ha='center', va='center',
              color='white', fontsize=11, fontweight='bold')
    ax2b.text(i, not_t + t / 2,    f'{t*100:.1f}%',     ha='center', va='center',
              color='white', fontsize=11, fontweight='bold')

ax2b.set_xticklabels(spend_groups.index, rotation=0, fontsize=10)
ax2b.set_ylabel('Proportion', fontsize=10)
ax2b.set_ylim(0, 1.05)
ax2b.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax2b.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])
ax2b.spines['left'].set_visible(True)
ax2b.spines['bottom'].set_visible(True)
ax2b.legend(['Not Transported', 'Transported'], fontsize=9,
            loc='upper right', frameon=False)
ax2b.tick_params(axis='x', bottom=True)


# ── 2C: HomePlanet — grouped bar ─────────────────────────────────────────────
ax2c = fig2.add_subplot(gs2[1, 0])
ax2c.set_title('2C — HomePlanet vs Transported', fontweight='bold', fontsize=12)

planet_groups = train.groupby('HomePlanet')['Transported'].value_counts().unstack()
planet_groups.columns = ['Not Transported', 'Transported']
planets = planet_groups.index.tolist()

x      = np.arange(len(planets))
width  = 0.35

b1 = ax2c.bar(x - width/2, planet_groups['Not Transported'],
              width, color=NOTRANS_COL, label='Not Transported', edgecolor='white')
b2 = ax2c.bar(x + width/2, planet_groups['Transported'],
              width, color=TRANS_COL,   label='Transported',     edgecolor='white')

for bar in list(b1) + list(b2):
    ax2c.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 15,
              f'{int(bar.get_height()):,}', ha='center', va='bottom', fontsize=8.5)

ax2c.set_xticks(x)
ax2c.set_xticklabels(planets, fontsize=10)
ax2c.set_ylabel('Count', fontsize=10)
ax2c.legend(fontsize=9, frameon=False)
ax2c.spines['left'].set_visible(True)
ax2c.spines['bottom'].set_visible(True)
ax2c.tick_params(axis='x', bottom=True)


# ── 2D: Deck × Side — heatmap of transport rate ───────────────────────────────
ax2d = fig2.add_subplot(gs2[1, 1])
ax2d.set_title('2D — Cabin Deck × Side Transport Rate (%)', fontweight='bold', fontsize=12)

deck_order  = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'T']
valid_decks = [d for d in deck_order if d in train['Deck'].dropna().unique()]

heatmap_data = (
    train.groupby(['Deck', 'Side'])['Transported']
    .mean() * 100
).unstack()
heatmap_data = heatmap_data.reindex(valid_decks)

# count data for annotation
count_data = train.groupby(['Deck', 'Side'])['Transported'].count().unstack()
count_data  = count_data.reindex(valid_decks)

annot = heatmap_data.copy().astype(str)
for deck in heatmap_data.index:
    for side in heatmap_data.columns:
        rate = heatmap_data.loc[deck, side]
        cnt  = count_data.loc[deck, side] if deck in count_data.index else np.nan
        if pd.notna(rate):
            annot.loc[deck, side] = f'{rate:.1f}%\nn={int(cnt)}'
        else:
            annot.loc[deck, side] = 'N/A'

sns.heatmap(
    heatmap_data,
    ax=ax2d,
    annot=annot,
    fmt='',
    cmap='RdYlGn',
    vmin=30, vmax=70,
    linewidths=0.5,
    linecolor='white',
    cbar_kws={'label': 'Transport Rate (%)', 'shrink': 0.85},
    annot_kws={'size': 9}
)
ax2d.set_xlabel('Side (P = Port, S = Starboard)', fontsize=10)
ax2d.set_ylabel('Deck', fontsize=10)
ax2d.tick_params(axis='both', labelsize=9)

plt.tight_layout()
plt.savefig('visual2_key_relationships.png', dpi=150, bbox_inches='tight')
print("Saved visual2_key_relationships.png")
plt.show()

print("\nDone. Saved: visual1_data_quality.png and visual2_key_relationships.png")