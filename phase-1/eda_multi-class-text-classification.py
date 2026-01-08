# Multi-ClassText Classification using AWS SageMaker
# NOTE: First upload the dataset to s3, instead of uploading it to the EFS.

# Import libraries
import pandas as pd
import random

# Define the path to the data in s3
s3_path = "s3://hf-multiclass-text-classification-bucket-ak/training_data/newsCorpora.csv"

# Read the data from s3
df = pd.read_csv(s3_path, sep='\t', names=['ID', 'TITLE', 'URL', 'PUBLISHER', 'CATEGORY', 'STORY', 'HOSTNAME', 'TIMESTAMP'])

# Inspect the data
# print(df.head(10))

# Copy the dataframe to avoid modifying the original dataframe, which could cause data loss.
df_work = df.copy()

df_work = df_work[['TITLE', 'CATEGORY']]
# print(df_work.head(10))

# Creating a lookup table:
lookup_table = {
    'b': 'business',
    't': 'technology',
    'e': 'entertainment',
    'm': 'health'
}

# Map the categories to the lookup table
df_work['CATEGORY'] = df_work['CATEGORY'].map(lookup_table)
# print(df_work.head(10))

# Randomly get samples based on the categories
def get_random_title_by_category(df_work, category):
    # Filter the dataframe by the category
    filtered_df = df_work[df_work['CATEGORY'] == category]
    
    # Check if the dataframe is empty
    if filtered_df.empty:
        return None
    
    # Randomly sample the dataframe
    return filtered_df['TITLE'].sample().values[0]

""" Testing the function"""
# category = 'business'
# random_title = get_random_title_by_category(df_work, category)
# print(random_title)

# Visualisations
import matplotlib.pyplot as plt
import seaborn as sns

# Bar Chart
plt.figure(figsize=(10, 6))
sns.countplot(data=df_work, x='CATEGORY', order=df_work['CATEGORY'].value_counts().index)
plt.title('Distribution of Categories')
plt.xlabel('Category')
plt.ylabel('Count')
plt.show()

# Pie Chart
category_counts = df_work['CATEGORY'].value_counts()
plt.figure(figsize=(8, 8))
plt.pie(category_counts, labels=category_counts.index, autopct='%1.1f%%', startangle=140)
plt.title('Distribution of Categories')
plt.show()

"""NOTE:
    Whatever have been done until now, does not create any AWS Endpoints, because we have not yet trained or deployed any model via AWS SageMaker.
"""

