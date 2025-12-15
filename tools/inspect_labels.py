import pandas as pd

import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
train = pd.read_csv(os.path.join(ROOT, 'train.csv'))
print('Train count:', len(train))
print(train['label'].describe())
print('\nTop value counts:')
print(train['label'].value_counts().head(10))

# Also print unique label count and sample
print('\nUnique labels:', len(train['label'].unique()))
print('Sample labels:', train['label'].value_counts().sort_index().to_dict())
