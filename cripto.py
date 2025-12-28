import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

try:
    df = pd.read_csv('Cryptocurrency/cripto.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values(by=['Symbol', 'Date'])
except Exception as e:
    print(f"Error: CSV file not found or could not be loaded. {e}")
    exit()


df['Returns'] = df.groupby('Symbol')['Price'].transform(lambda x: x.pct_change())
df['Volatility'] = df.groupby('Symbol')['Returns'].transform(lambda x: x.rolling(window=5).std())

df['Normalized_Price'] = df.groupby('Symbol')['Price'].transform(lambda x: (x / x.iloc[0]) * 100)

sns.set_theme(style="darkgrid")

plt.figure(figsize=(12, 6))
sns.lineplot(data=df, x='Date', y='Price', hue='Symbol', linewidth=2)
plt.yscale('log') 
plt.title('1. Price Trend Comparison (Logarithmic Scale)', fontsize=15, fontweight='bold')
plt.ylabel('Price in USD (Log Scale)')
plt.xticks(rotation=45)
plt.tight_layout()
print("Closing window will open the Growth Analysis...")
plt.show()



# Growth Analysis (Base 100)
plt.figure(figsize=(12, 6))
sns.lineplot(data=df, x='Date', y='Normalized_Price', hue='Symbol', linewidth=2.5)
plt.title('2. Price Growth Comparison (Starting from Base 100)', fontsize=15, fontweight='bold')
plt.ylabel('Growth from Initial Price (%)')
plt.axhline(100, color='black', linestyle='--') 
plt.xticks(rotation=45)
plt.tight_layout()
print("Closing window will open the Risk Analysis...")
plt.show()



#  Market Volatility (Risk Factor)
plt.figure(figsize=(12, 6))
sns.lineplot(data=df, x='Date', y='Volatility', hue='Symbol', linewidth=1.5)
plt.title('3. Market Volatility (Risk Analysis)', fontsize=15, fontweight='bold')
plt.ylabel('Volatility Score')
plt.xticks(rotation=45)
plt.tight_layout()
print("Closing window will open the Distribution Chart...")
plt.show()

# Stability Variance (Box Plot)
plt.figure(figsize=(12, 6))
sns.boxplot(data=df, x='Symbol', y='Returns', palette='Set2')
plt.title('4. Returns Variance (Which coin is more stable?)', fontsize=15, fontweight='bold')
plt.xticks(rotation=45)
plt.tight_layout()
print("Closing window will open the Correlation Heatmap...")
plt.show()

#  Correlation Heatmap
plt.figure(figsize=(10, 8))
pivot_df = df.pivot_table(index='Date', columns='Symbol', values='Price').corr()
sns.heatmap(pivot_df, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('5. Market Correlation Matrix', fontsize=15, fontweight='bold')
plt.tight_layout()
print("Analysis Completed!")
plt.show()

print("\n" + "="*50)
print(" STATISTICAL SUMMARY OF ALL COINS")
print("="*50)
summary = df.groupby('Symbol').agg({
    'Price': ['min', 'max', 'last'],
    'Volatility': 'mean'
}).round(2)
print(summary)