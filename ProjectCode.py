# Load Dataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.decomposition import PCA

df = pd.read_csv("/content/netflix_titles.csv")
# Head
print('================== Head ==================')
df.head()
# Info
print('================== Info ==================')
df.info()
# Describe
print('================== Describe ==================')
print(df.describe())
    # Sample
print('================== Sample ==================')
df.sample(5)
print(df.sample(5))
# Remove unwanted column
if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])

print("======== MISSING VALUES BEFORE ========")
print(df.isnull().sum())

# Separate numerical and categorical columns
num_cols = df.select_dtypes(include=np.number).columns

# Handle missing values using Mean
df_mean = df.copy()

for col in num_cols:
    df_mean[col] = df_mean[col].fillna(df_mean[col].mean())

print("======== AFTER MEAN IMPUTATION ========")
print(df_mean.isnull().sum())
# HANDLE MISSING VALUES USING MEDIAN

df_median = df.copy()

for col in num_cols:
    df_median[col] = df_median[col].fillna(df_median[col].median())

print("======== AFTER MEDIAN IMPUTATION ========")
print(df_median.isnull().sum())
# DROP ROWS WITH MISSING VALUES

df_drop = df.dropna()

print("======== AFTER DROPPING MISSING VALUES ========")
print(df_drop.isnull().sum())
print("======== DUPLICATE RECORDS ========")

# Count duplicates
print("Number of duplicate rows:", df.duplicated().sum())

# Remove duplicates
df_no_duplicates = df.drop_duplicates()

print("After removing duplicates:", df_no_duplicates.duplicated().sum())
print("======== OUTLIER DETECTION USING IQR ========")

df_outlier_removed = df.copy()

for col in num_cols:
    Q1 = df_outlier_removed[col].quantile(0.25)
    Q3 = df_outlier_removed[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    df_outlier_removed = df_outlier_removed[
        (df_outlier_removed[col] >= lower_bound) &
        (df_outlier_removed[col] <= upper_bound)
    ]

print("After removing outliers, shape:", df_outlier_removed.shape)
# HANDLING INCONSISTENT DATA
print("======== HANDLING INCONSISTENT DATA ========")

cat_cols = df.select_dtypes(include=['object', 'string']).columns

for col in cat_cols:
    df[col] = df[col].str.lower().str.strip()

print("Inconsistent categorical data cleaned")
# DATA TYPE CONVERSION
print("======== DATA TYPE CONVERSION ========")

if 'Transaction_Date' in df.columns:
    df['Transaction_Date'] = pd.to_datetime(df['Transaction_Date'])
    print("Transaction_Date converted to datetime")

print(df.dtypes)
# SCALING DATA (STANDARDIZATION)

print("-------- SCALING DATA --------")

num_cols = df.select_dtypes(include=np.number).columns

scaler = StandardScaler()
df_scaled = df.copy()

df_scaled[num_cols] = scaler.fit_transform(df_scaled[num_cols])

print("Scaled Numerical Data:")
print(df_scaled[num_cols].head())
# NORMALIZATION (MIN-MAX)

print("======== NORMALIZATION ========")

normalizer = MinMaxScaler()
df_normalized = df.copy()

df_normalized[num_cols] = normalizer.fit_transform(df_normalized[num_cols])

print("Normalized Numerical Data:")
print(df_normalized[num_cols].head())
print("======== BINNING RELEASE YEAR ========")

df['Year_Group'] = pd.cut(
    df['release_year'],
    bins=3,
    labels=['Old', 'Middle', 'Recent']
)

print(df[['release_year', 'Year_Group']].head())
print("======== MEAN MEDIAN MODE ========")

print("Mean:")
print(df[num_cols].mean())

print("\nMedian:")
print(df[num_cols].median())

print("\nMode:")
print(df[num_cols].mode().iloc[0])
# HISTOGRAM

print("======== HISTOGRAM ========")

if len(num_cols) > 0:
    plt.hist(df[num_cols[0]])
    plt.title("Histogram of " + num_cols[0])
    plt.xlabel(num_cols[0])
    plt.ylabel("Frequency")
    plt.show()
# BAR PLOT

print("======== BAR PLOT ========")

if len(cat_cols) > 0:
    df[cat_cols[0]].value_counts().plot(kind='bar')
    plt.title("Bar Plot of " + cat_cols[0])
    plt.xlabel(cat_cols[0])
    plt.ylabel("Count")
    plt.show()
# SCATTER PLOT

print("======== SCATTER PLOT ========")

if len(num_cols) > 1:
    plt.scatter(df[num_cols[0]], df[num_cols[1]])
    plt.title("Scatter Plot")
    plt.xlabel(num_cols[0])
    plt.ylabel(num_cols[1])
    plt.show()
# ONE HOT ENCODING
print("========== ONE HOT ENCODING ==========")

# Specifically targeting categorical columns in the Netflix dataset
netflix_cat_cols = ['type', 'rating']
df_onehot = pd.get_dummies(df, columns=netflix_cat_cols)

print("One Hot Encoded Data Preview:")
print(df_onehot.head())# DUMMY VARIABLE CREATION
print("========== DUMMY VARIABLE CREATION ==========")

# Using 'type' and 'rating' for dummy creation with drop_first to avoid multicollinearity
cat_cols = ['type', 'rating']

if len(cat_cols) > 0:
    dummy_df = pd.get_dummies(df[cat_cols], drop_first=True)
    print("Dummy Variables Created:")
    print(dummy_df.head())# LABEL ENCODING
print("========== LABEL ENCODING ==========")

le = LabelEncoder()
df_label = df.copy()

# Applying label encoding to the primary categorical features
cat_cols = ['type', 'rating', 'listed_in']

for col in cat_cols:
    df_label[col] = le.fit_transform(df_label[col].astype(str))

print("Label Encoded Data Preview:")
print(df_label[cat_cols].head())# ENSURE DATE COLUMN IS DATETIME (IMPORTANT)
print("========== ENSURING DATE FORMAT ==========")

if 'date_added' in df.columns:
    # FIX: Use .astype(str) before .str.strip() to avoid the AttributeError
    df['date_added'] = pd.to_datetime(df['date_added'].astype(str).str.strip(), errors='coerce')
    print("date_added converted to datetime")

print(df['date_added'].dtype)

# FEATURE EXTRACTION
print("========== FEATURE EXTRACTION ==========")

if 'date_added' in df.columns:
    df['Year'] = df['date_added'].dt.year
    df['Month_FE'] = df['date_added'].dt.month
    df['Day'] = df['date_added'].dt.day

    print("Extracted Year, Month, Day from date_added")
    print(df[['date_added', 'Year', 'Month_FE', 'Day']].head())  # FEATURE SCALING
print("========== FEATURE SCALING ==========")

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
df_scaled = df.copy()

# For Netflix, numerical columns are usually 'release_year' or the extracted date features
num_cols = ['release_year', 'year_added', 'month_added']

# Drop rows with NaN in these columns before scaling to avoid errors
df_scaled = df_scaled.dropna(subset=num_cols)

df_scaled[num_cols] = scaler.fit_transform(df_scaled[num_cols])

print("Scaled Features Preview:")
print(df_scaled[num_cols].head())# DIMENSIONALITY REDUCTION (PCA)
print("========== DIMENSIONALITY REDUCTION ==========")

from sklearn.decomposition import PCA

pca = PCA(n_components=2)
pca_data = pca.fit_transform(df_scaled[num_cols])

pca_df = pd.DataFrame(pca_data, columns=['PC1', 'PC2'])

print("PCA Result:")
print(pca_df.head())import string

# Select text column - 'description' is most common for Netflix datasets
text_col = 'description'
df_text = df.copy()

# LOWER CASING
print("========== LOWER CASING ==========")

df_text[text_col] = df_text[text_col].astype(str).str.lower()

print(df_text[text_col].head())# REMOVING PUNCTUATION
print("========== REMOVING PUNCTUATION ==========")

df_text[text_col] = df_text[text_col].str.translate(
    str.maketrans('', '', string.punctuation)
)

print(df_text[text_col].head())
# TOKENIZATION
print("========== TOKENIZATION ==========")

# Splitting the cleaned description into a list of words
df_text['Tokens'] = df_text[text_col].str.split()

print(df_text[[text_col, 'Tokens']].head())
