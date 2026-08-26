import os
import sys
import pandas as pd
import numpy as np

# Force NumPy to print all elements in an array without truncating
np.set_printoptions(threshold=sys.maxsize)

# 1. Find the absolute path of the directory where this script currently lives
current_dir = os.path.dirname(os.path.abspath(__file__))

# 2. Dynamically attach the filename to that directory path
file_path = os.path.join(current_dir, 'aqi1.csv')

# Now you can safely load it from anywhere without terminal path errors
df = pd.read_csv(file_path)

# Extract and print the entire array
a = np.array(df['location'].unique())
print(a)
print(df.head())
print(np.array(df['location']))