# Import libraries
import pandas as pd
from scipy.stats import spearmanr

# Create data
smip_scores = [70, 46, 94, 34, 20, 86, 18, 12, 56, 42]
dbms_scores = [60, 66, 90, 46, 16, 98, 24, 8, 32, 62]

# Compute Spearman Rank Correlation
correlation, p_value = spearmanr(smip_scores, dbms_scores)

# Display results
print(f"Spearman Rank Correlation Coefficient: {correlation:.4f}")
print(f"P-value: {p_value:.4f}")

# Interpretation
if p_value < 0.05:
    print("The correlation is statistically significant at the 5% level.")
else:
    print("The correlation is NOT statistically significant.")