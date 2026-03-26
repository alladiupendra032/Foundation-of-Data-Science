# Data Science Foundations (FDS) — Full Lab Revision
### Aditya University — B.Tech AI & ML | Course Code: 241CS034

> All 5 units. Concepts + code. One place for lab exam revision.

---

## Index

| Unit | Topic | Notebook |
|------|-------|---------|
| [Unit 1](#unit-1--introduction-to-data-science) | Intro, Datasets, Data Structures | [unit1_intro_data_structures.ipynb](./unit1_intro_data_structures.ipynb) |
| [Unit 2](#unit-2--data-collection-and-preprocessing) | Stats, Missing Values, Outliers, Scaling | [unit2_preprocessing_stats.ipynb](./unit2_preprocessing_stats.ipynb) |
| [Unit 3](#unit-3--data-loading-storage-and-file-formats) | CSV, JSON, Excel, Web Scraping, MongoDB | [unit3_file_formats_scraping.ipynb](./unit3_file_formats_scraping.ipynb) |
| [Unit 4](#unit-4--exploratory-data-analysis-eda) | Histograms, Box Plots, Scatter, Correlation | [unit4_eda_visualization.ipynb](./unit4_eda_visualization.ipynb) |
| [Unit 5](#unit-5--data-science-tools) | Neo4j, Cypher, SQLite, NLTK | [unit5_neo4j_cypher.ipynb](./unit5_neo4j_cypher.ipynb) |
| [Setup](#setup) | Install all required packages | — |

---

## Setup

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy
pip install requests beautifulsoup4 openpyxl
pip install pymongo neo4j nltk
```

Run Jupyter:
```bash
jupyter notebook
```

---

## Unit 1 — Introduction to Data Science

**Notebook:** [unit1_intro_data_structures.ipynb](./unit1_intro_data_structures.ipynb)

### What is Data Science?
Process of extracting knowledge from data using statistics, programming, and domain knowledge.

**Lifecycle:** Problem Definition → Data Collection → Cleaning → EDA → Modeling → Deployment

---

### Practice 1 — Importing and Exploring Datasets

```python
import pandas as pd
import seaborn as sns

# Load built-in dataset
df = sns.load_dataset('iris')

df.head()            # first 5 rows
df.tail()            # last 5 rows
df.shape             # (rows, columns)
df.columns.tolist()  # column names
df.dtypes            # data type of each column
df.info()            # nulls, dtypes, memory
df.describe()        # count, mean, std, min, max, quartiles
df['col'].value_counts()  # frequency of each unique value
df.isnull().sum()    # count of missing values per column
```

---

### Practice 2 — Basic Data Structures

**NumPy Arrays — n-dimensional numeric container**
```python
import numpy as np

arr1d = np.array([10, 20, 30, 40, 50])
arr2d = np.array([[1,2,3],[4,5,6],[7,8,9]])

arr1d.shape    # (5,)
arr1d.sum()    # 150
arr1d.mean()   # 30.0
arr1d[:3]      # [10 20 30]  — slicing
arr2d[1][2]    # 6           — indexing
arr2d.T        # transpose
np.dot(A, B)   # matrix multiplication
```

**Pandas Series — 1D labeled array**
```python
s = pd.Series([85, 92, 78], index=['Alice', 'Bob', 'Charlie'])
s['Alice']    # 85
s[s > 80]     # Alice:85, Bob:92
```

**Pandas DataFrame — 2D table**
```python
df = pd.DataFrame({'Name':['Alice','Bob'], 'Score':[85,92]})

df['Name']              # single column
df[['Name','Score']]    # multiple columns
df[df['Score'] > 80]    # filter rows
df['Pass'] = df['Score'] >= 80  # add new column
```

---

## Unit 2 — Data Collection and Preprocessing

**Notebook:** [unit2_preprocessing_stats.ipynb](./unit2_preprocessing_stats.ipynb)

---

### Practice 1 — Summary Statistics

```python
df['Math'].mean()      # average
df['Math'].median()    # middle value — not affected by outliers
df['Math'].std()       # spread around mean
df['Math'].var()       # variance = std²
df['Math'].quantile(0.25)  # 25th percentile (Q1)
df['Math'].quantile(0.75)  # 75th percentile (Q3)

pd.Series([10,20,20,30,30,30]).mode()[0]  # most frequent = 30

df.describe()   # all of the above at once
```

---

### Practice 2 — Missing Values

```python
df.isnull().sum()    # count NaN per column

# Strategy 1 — Drop rows
df.dropna()

# Strategy 2 — Fill with mean (imputation)
df['Age'].fillna(df['Age'].mean())
df['Score'].fillna(df['Score'].median())

# Strategy 3 — Forward fill (use previous row's value)
df.ffill()
```

### Outlier Detection

```python
from scipy import stats

# IQR method — anything outside Q1 ± 1.5×IQR is outlier
Q1, Q3 = df['col'].quantile(0.25), df['col'].quantile(0.75)
IQR = Q3 - Q1
clean = df[(df['col'] >= Q1 - 1.5*IQR) & (df['col'] <= Q3 + 1.5*IQR)]

# Z-score method — |z| > 3 is outlier
z = np.abs(stats.zscore(df['col']))
clean = df[z < 3]
```

> **Mean vs Median:** Mean is affected by outliers. Median is more robust. Use median to fill missing values when outliers are present.

### Normalization vs Standardization

```python
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# Normalization — scales to [0, 1]
# Formula: (x - min) / (max - min)
normalized = MinMaxScaler().fit_transform(values)

# Standardization — mean=0, std=1
# Formula: (x - mean) / std
standardized = StandardScaler().fit_transform(values)
```

> Use **Normalization** when you need bounded range [0,1].  
> Use **Standardization** when data has varying scales and algorithm assumes Gaussian distribution.

---

## Unit 3 — Data Loading, Storage and File Formats

**Notebook:** [unit3_file_formats_scraping.ipynb](./unit3_file_formats_scraping.ipynb)

---

### CSV

```python
# Write
df.to_csv('file.csv', index=False)

# Read
df = pd.read_csv('file.csv')

# Read in chunks — for large files
for chunk in pd.read_csv('file.csv', chunksize=1000):
    process(chunk)
```

### Practice 1 — JSON

```python
import json

# Write JSON file
with open('data.json', 'w') as f:
    json.dump(data_list, f)

# Read JSON into DataFrame
df = pd.read_json('data.json')

# Flatten nested JSON (e.g. {"scores": {"math": 85}})
from pandas import json_normalize
df_flat = json_normalize(json_data)
# Creates columns like scores.math, scores.science
```

### Excel

```python
df.to_excel('file.xlsx', index=False, sheet_name='Sheet1')
df = pd.read_excel('file.xlsx', sheet_name='Sheet1')
```

### Practice 2 — Web Scraping with BeautifulSoup

```python
from bs4 import BeautifulSoup
import requests

# Parse HTML
soup = BeautifulSoup(html_string, 'html.parser')

soup.find('h1').text          # first h1 tag text
soup.find_all('tr')           # all table rows

# Extract table into DataFrame
table   = soup.find('table')
headers = [th.text for th in table.find_all('th')]
rows    = [[td.text for td in tr.find_all('td')]
           for tr in table.find_all('tr')[1:]]
df = pd.DataFrame(rows, columns=headers)

# Shortcut — pandas reads HTML tables directly
tables = pd.read_html('https://example.com')
df = tables[0]
```

### MongoDB with PyMongo

```python
from pymongo import MongoClient

client     = MongoClient('mongodb://localhost:27017/')
db         = client['studentdb']
collection = db['students']

collection.insert_many([{'name':'Alice','score':85}])  # insert
collection.find({}, {'_id':0})                          # read all
collection.find({'score': {'$gt': 80}}, {'_id':0})     # filter score > 80
collection.find_one({'name':'Alice'})                   # single doc

# Load into DataFrame
df = pd.DataFrame(list(collection.find({}, {'_id':0})))
```

---

## Unit 4 — Exploratory Data Analysis (EDA)

**Notebook:** [unit4_eda_visualization.ipynb](./unit4_eda_visualization.ipynb)

---

### Practice 1 — Histogram and Box Plot (Univariate)

**Univariate** = analysis of one variable at a time.

```python
import matplotlib.pyplot as plt
import seaborn as sns

# Histogram — shows frequency distribution
plt.hist(df['sepal_length'], bins=20, color='steelblue', edgecolor='black')
plt.title('Distribution of Sepal Length')
plt.xlabel('Value')
plt.ylabel('Frequency')
plt.show()

# All columns at once
df.hist(figsize=(10,6), bins=15)
plt.show()
```

```python
# Box Plot — shows median, IQR, and outliers
# Box = Q1 to Q3 (IQR), middle line = median, dots = outliers

df.boxplot(column=['sepal_length', 'petal_length'])
plt.show()

# Grouped by category
sns.boxplot(x='species', y='sepal_length', data=df)
plt.show()
```

---

### Practice 2 — Scatter Plot and Correlation (Bivariate)

**Bivariate** = relationship between two variables.

```python
# Scatter plot
plt.scatter(df['sepal_length'], df['petal_length'], alpha=0.6)
plt.xlabel('Sepal Length')
plt.ylabel('Petal Length')
plt.show()

# With color by category
sns.scatterplot(x='sepal_length', y='petal_length', hue='species', data=df)
plt.show()
```

```python
# Correlation coefficient
# Range: -1 to +1
# +1 = perfect positive, -1 = perfect negative, 0 = no linear relation

r = df['sepal_length'].corr(df['petal_length'])
print(f'Correlation: {r:.4f}')

# Full correlation matrix
df.corr(numeric_only=True)

# Heatmap
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm', fmt='.2f')
plt.show()
```

### Multivariate Analysis

```python
# Pair plot — scatter matrix for all feature pairs
sns.pairplot(df, hue='species')
plt.show()

# Covariance — how two variables vary together
df.cov(numeric_only=True)
```

> **Correlation vs Covariance:**  
> Covariance has units. Correlation is normalized to [-1, +1] — easier to interpret.

---

## Unit 5 — Data Science Tools

**Notebook:** [unit5_neo4j_cypher.ipynb](./unit5_neo4j_cypher.ipynb)

---

### Neo4j Concepts

| Term | Meaning | Syntax |
|------|---------|--------|
| Node | Entity (person, course) | `(p:Person {name:'Alice'})` |
| Relationship | Named connection between nodes | `-[:FRIENDS_WITH]->` |
| Property | Key-value on node or relationship | `{name:'Alice', age:22}` |
| Label | Type tag on a node | `:Person`, `:Course` |

---

### Practice 1 — Create Nodes and Relationships (Cypher)

```cypher
-- Create nodes
CREATE (a:Person {name: 'Alice', age: 22})
CREATE (b:Person {name: 'Bob',   age: 25})
CREATE (ds:Course {title: 'Data Science', credits: 3})

-- Create relationships
MATCH (a:Person {name: 'Alice'}), (b:Person {name: 'Bob'})
CREATE (a)-[:FRIENDS_WITH]->(b)

MATCH (a:Person {name: 'Alice'}), (c:Course {title: 'Data Science'})
CREATE (a)-[:ENROLLED_IN {year: 2024}]->(c)
```

---

### Practice 2 — Read Queries (Cypher)

```cypher
-- Get all Person nodes
MATCH (p:Person) RETURN p

-- Filter by property
MATCH (p:Person) WHERE p.age > 22 RETURN p.name, p.age

-- Order results
MATCH (p:Person) RETURN p.name AS Name, p.age AS Age ORDER BY p.age

-- Find Alice's friends
MATCH (a:Person {name: 'Alice'})-[:FRIENDS_WITH]->(friend)
RETURN friend.name

-- Find courses Alice is enrolled in
MATCH (a:Person {name: 'Alice'})-[:ENROLLED_IN]->(c:Course)
RETURN c.title

-- Count nodes
MATCH (p:Person) RETURN COUNT(p) AS total

-- Friends of friends (2 hops)
MATCH (a:Person {name: 'Alice'})-[:FRIENDS_WITH*2]->(fof)
RETURN fof.name
```

### Update and Delete (Cypher)

```cypher
-- Update property
MATCH (p:Person {name: 'Alice'}) SET p.age = 23

-- Delete node (only if no relationships)
MATCH (p:Person {name: 'Hank'}) DELETE p

-- Delete node AND all its relationships
MATCH (p:Person {name: 'Charlie'}) DETACH DELETE p

-- Clear entire database
MATCH (n) DETACH DELETE n
```

---

### Python Driver for Neo4j

```python
from neo4j import GraphDatabase

driver = GraphDatabase.driver('bolt://localhost:7687', auth=('neo4j', 'password'))

def run_query(query, params=None):
    with driver.session() as session:
        result = session.run(query, params or {})
        return [record.data() for record in result]

# Create node
run_query("CREATE (a:Person {name: $name, age: $age})", {'name':'Alice','age':22})

# Read
results = run_query("MATCH (p:Person) RETURN p.name AS name, p.age AS age")
for r in results:
    print(r)

driver.close()
```

---

### SQLite (built into Python — no install)

```python
import sqlite3

conn   = sqlite3.connect('students.db')
cursor = conn.cursor()

# Create table
cursor.execute('''CREATE TABLE IF NOT EXISTS students
                  (id INTEGER PRIMARY KEY, name TEXT, score REAL)''')
conn.commit()

# Insert
cursor.executemany('INSERT INTO students (name,score) VALUES (?,?)',
                   [('Alice',85),('Bob',92)])
conn.commit()

# Read into DataFrame
import pandas as pd
df = pd.read_sql_query('SELECT * FROM students WHERE score > 80', conn)
conn.close()
```

---

### NLTK — Basic Text Mining

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')

from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from collections import Counter

text = "Data Science uses statistics and programming."

# Sentence split
sentences = sent_tokenize(text)

# Word split
words = word_tokenize(text.lower())

# Remove stopwords — common words like 'is', 'the', 'and'
stop = set(stopwords.words('english'))
filtered = [w for w in words if w.isalpha() and w not in stop]

# Word frequency
freq = Counter(filtered)
print(freq.most_common(5))
```

---

## Quick Reference — Key Concepts

| Concept | One-liner |
|---------|-----------|
| DataFrame | 2D table with labeled rows and columns |
| Series | 1D labeled array |
| NaN | Missing value — handle by drop or fill |
| IQR | Q3 - Q1 — values outside 1.5×IQR are outliers |
| Z-score | How many std deviations from mean — outlier if \|z\|>3 |
| Normalization | Scale to [0,1] using (x-min)/(max-min) |
| Standardization | Scale to mean=0, std=1 using (x-mean)/std |
| Correlation | -1 to +1 — strength of linear relationship |
| Histogram | Frequency distribution of one variable |
| Box plot | Median + IQR + outliers of one variable |
| Scatter plot | Relationship between two numeric variables |
| Heatmap | Color-coded matrix — good for correlation |
| Node | Entity in a graph database |
| Relationship | Named edge between two nodes in graph |
| Cypher | Query language for Neo4j |
| MATCH | Find nodes/relationships in Cypher |
| CREATE | Add nodes/relationships in Cypher |
| DETACH DELETE | Remove node and all its relationships |

---

*Aditya University — B.Tech AI & ML — Data Science Foundations (241CS034)*
