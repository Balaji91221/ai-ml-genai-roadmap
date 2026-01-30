# 📋 Python for AI/ML Cheatsheet

## Data Types
```python
# Lists
my_list = [1, 2, 3]
my_list.append(4)        # [1, 2, 3, 4]
my_list.extend([5, 6])   # [1, 2, 3, 4, 5, 6]

# Dictionaries
my_dict = {'a': 1, 'b': 2}
my_dict.get('c', 0)      # Returns 0 if 'c' doesn't exist

# List Comprehensions
squares = [x**2 for x in range(10)]
even = [x for x in range(10) if x % 2 == 0]
```

## NumPy
```python
import numpy as np

# Create arrays
arr = np.array([1, 2, 3])
zeros = np.zeros((3, 3))
ones = np.ones((2, 4))
rand = np.random.randn(3, 3)

# Operations
arr.shape           # Dimensions
arr.reshape(3, 1)   # Reshape
arr.T               # Transpose
np.dot(a, b)        # Matrix multiplication
a @ b               # Same as np.dot()

# Indexing
arr[0]              # First element
arr[-1]             # Last element
arr[1:3]            # Slice
arr[arr > 0]        # Boolean indexing
```

## Pandas
```python
import pandas as pd

# Create DataFrame
df = pd.DataFrame({'A': [1, 2], 'B': [3, 4]})
df = pd.read_csv('file.csv')

# Selection
df['column']        # Select column
df[['A', 'B']]      # Multiple columns
df.loc[0]           # Row by label
df.iloc[0]          # Row by index
df.loc[0, 'A']      # Specific cell

# Filtering
df[df['A'] > 1]
df.query('A > 1 and B < 5')

# Aggregation
df.groupby('A').mean()
df.describe()       # Statistics
df.value_counts()   # Count unique

# Missing Data
df.isna().sum()
df.dropna()
df.fillna(0)

# Merge
pd.merge(df1, df2, on='key')
pd.concat([df1, df2])
```

## Matplotlib
```python
import matplotlib.pyplot as plt

# Basic plot
plt.plot(x, y)
plt.xlabel('X')
plt.ylabel('Y')
plt.title('Title')
plt.legend()
plt.show()

# Subplots
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes[0, 0].plot(x, y)

# Common plots
plt.scatter(x, y)
plt.bar(x, height)
plt.hist(data, bins=30)
plt.imshow(image)
```

## Scikit-learn
```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# Predict & evaluate
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(classification_report(y_test, y_pred))
```

## PyTorch
```python
import torch
import torch.nn as nn

# Tensors
x = torch.tensor([1.0, 2.0, 3.0])
x = torch.randn(3, 3)
x = x.to('cuda')     # Move to GPU

# Neural Network
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 10)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

# Training Loop
model = Model()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

for epoch in range(epochs):
    optimizer.zero_grad()
    outputs = model(inputs)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()
```

## Transformers (Hugging Face)
```python
from transformers import AutoTokenizer, AutoModel, pipeline

# Text classification pipeline
classifier = pipeline('sentiment-analysis')
result = classifier('I love this!')

# Load model & tokenizer
tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
model = AutoModel.from_pretrained('bert-base-uncased')

# Tokenize
inputs = tokenizer('Hello world', return_tensors='pt')
outputs = model(**inputs)
```

## LangChain
```python
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.chains import LLMChain

# Initialize LLM
llm = ChatOpenAI(model='gpt-4', temperature=0)

# Simple call
response = llm.invoke('Hello!')

# With prompt template
prompt = ChatPromptTemplate.from_template(
    'Explain {topic} in simple terms'
)
chain = prompt | llm
result = chain.invoke({'topic': 'machine learning'})
```
