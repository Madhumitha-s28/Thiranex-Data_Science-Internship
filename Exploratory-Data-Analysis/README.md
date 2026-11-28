# 🎢 Roller Coaster Data Analysis – EDA

## 📌 Overview
This project focuses on Exploratory Data Analysis (EDA) of a Roller Coaster dataset to understand trends, distributions, and relationships between different roller coaster characteristics using Python.

## 📊 Dataset
- **Source:** Kaggle – Roller Coaster Database
- **Original Size:** 1,087 rows × 56 columns
- **Selected Features:** 13 columns
- **Final Size:** 990 rows × 13 column

## 🛠️ Tools & Libraries
- Python
- Pandas – Data manipulation
- NumPy – Numerical operations
- Matplotlib – Data visualization
- Seaborn – Statistical visualization
- Kaggle Notebook – Development environment

## 🔍 Analysis Performed

### 1. Data Exploration
- Examined dataset dimensions, columns, and data types.
- Generated descriptive statistics.
- Selected relevant features for analysis.

### 2. Data Cleaning
- Converted opening dates into datetime format.
- Renamed columns for consistency.
- Identified missing values across features.
- Checked duplicate coaster records.
- Removed duplicates based on coaster name, location, and opening date.

### 3. Data Visualization & Analysis
- **Year Analysis:** Identified the top 10 years with the highest number of roller coasters introduced.
- **Speed Distribution:** Used histograms and KDE plots to understand coaster speed distributions.
- **Speed vs Height:** Explored the relationship between roller coaster speed and height using scatter plots.
- **Year-based Comparison:** Examined speed and height patterns across different introduction years.
- **Pairplot Analysis:** Compared numerical features such as year, speed, height, inversions, and G-force, categorized by coaster type.
- **Correlation Analysis:** Created a correlation matrix and heatmap to examine relationships between numerical variables.
- **Location Analysis:** Compared average roller coaster speeds across locations with at least 10 coasters, excluding the "Other" category.

## 💡 Key Learnings
- Gained practical experience in data cleaning and preprocessing.
- Learned to identify and handle duplicate records and missing values.
- Explored relationships and patterns using statistical visualizations.
- Improved understanding of correlation analysis and data interpretation.
- Developed hands-on experience with Python's data analysis and visualization libraries.

## 🚀 How to Run
1. Clone or download this repository.
2. Install the required libraries:
   `pip install pandas numpy matplotlib seaborn`
3. Download the dataset from Kaggle.
4. Open the `.ipynb` file in Jupyter Notebook or Google Colab.
5. Update the dataset path if required and run the cells.

## 👨‍💻 Project Details
**Project Type:** Exploratory Data Analysis (EDA)  
**Platform:** Kaggle Notebook  
**Domain:** Data Analytics  
**Language:** Python
