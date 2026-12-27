
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Create output folder
os.makedirs("outputs", exist_ok=True)

sns.set_theme(style="whitegrid")

# 1. Load dataset
df = pd.read_csv("data/student-mat.csv", sep=";")

print("========== DATASET OVERVIEW ==========")
print("Shape:", df.shape)
print("\nFirst five records:")
print(df.head())

print("\nDataset information:")
df.info()

# 2. Check missing values
print("\n========== MISSING VALUES ==========")

missing = df.isnull().sum()
print(missing[missing > 0])

# Visualize missing values

# Visualize missing values
missing_columns = missing[missing > 0]

plt.figure(figsize=(12, 5))

if not missing_columns.empty:
    missing_columns.plot(kind="bar")
    plt.title("Missing Values by Column")
    plt.ylabel("Number of Missing Values")
else:
    plt.text(
        0.5, 0.5,
        "No Missing Values Found",
        ha="center",
        va="center",
        fontsize=16
    )
    plt.title("Missing Values Analysis")
    plt.xticks([])
    plt.yticks([])

plt.tight_layout()
plt.savefig("outputs/missing_values.png")
plt.close()


# 3. Handle missing values
for col in df.columns:
    if df[col].isnull().sum() > 0:
        if df[col].dtype in ["int64", "float64"]:
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])

# 4. Handle duplicate records
print("\n========== DUPLICATES ==========")
print("Duplicates before cleaning:", df.duplicated().sum())

df = df.drop_duplicates()

print("Duplicates after cleaning:", df.duplicated().sum())

# 5. Detect outliers using IQR
print("\n========== OUTLIER DETECTION ==========")

numeric_cols = ["age", "absences", "G1", "G2", "G3"]

outlier_counts = {}

for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    count = ((df[col] < lower) | (df[col] > upper)).sum()
    outlier_counts[col] = count

    print(f"{col}: {count} outliers")

# Preserve observations, but cap extreme absences
Q1 = df["absences"].quantile(0.25)
Q3 = df["absences"].quantile(0.75)
IQR = Q3 - Q1

lower = max(0, Q1 - 1.5 * IQR)
upper = Q3 + 1.5 * IQR

df["absences_original"] = df["absences"]
df["absences"] = df["absences"].clip(lower, upper)

# 6. Descriptive statistics
print("\n========== DESCRIPTIVE STATISTICS ==========")
print(df.describe())

# 7. Grade distribution
plt.figure(figsize=(9, 5))
sns.histplot(df["G3"], bins=15, kde=True)
plt.title("Distribution of Final Student Grades")
plt.xlabel("Final Grade")
plt.ylabel("Number of Students")
plt.tight_layout()
plt.savefig("outputs/grade_distribution.png")
plt.close()

# 8. Outlier visualization
plt.figure(figsize=(10, 5))
sns.boxplot(data=df[numeric_cols])
plt.title("Boxplot of Numerical Features")
plt.tight_layout()
plt.savefig("outputs/outlier_boxplot.png")
plt.close()

# 9. Correlation heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(
    df.select_dtypes(include=np.number).corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png")
plt.close()

# 10. Study time vs final grade
plt.figure(figsize=(8, 5))
sns.boxplot(x="studytime", y="G3", data=df)
plt.title("Study Time vs Final Grade")
plt.xlabel("Weekly Study Time Category")
plt.ylabel("Final Grade")
plt.tight_layout()
plt.savefig("outputs/studytime_vs_grade.png")
plt.close()

# 11. Average grade by gender
gender_grade = df.groupby("sex")["G3"].mean()

plt.figure(figsize=(7, 5))
gender_grade.plot(kind="bar")
plt.title("Average Final Grade by Gender")
plt.xlabel("Gender")
plt.ylabel("Average Final Grade")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("outputs/gender_performance.png")
plt.close()

# 12. Create cleaned dataset
df.to_csv("outputs/cleaned_dataset.csv", index=False)

# 13. Generate key findings
print("\n========== KEY FINDINGS ==========")

print("Total students:", len(df))
print("Average final grade:", round(df["G3"].mean(), 2))
print("Highest final grade:", df["G3"].max())
print("Lowest final grade:", df["G3"].min())
print("Average absences:", round(df["absences"].mean(), 2))

print("\nAverage grade by study time:")
print(df.groupby("studytime")["G3"].mean())

print("\nAverage grade by gender:")
print(gender_grade)

print("\nProject completed successfully!")
print("Check the outputs folder for charts and cleaned data.")
