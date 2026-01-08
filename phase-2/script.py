# Architecture of the model

# Import libraries
import os
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import argparse
from torch.utils.data import DataLoader, Dataset
from transformers import DistilBertTokenizer, DistilBertModel   #DistilBert is a smaller version of BERT, but it is still a good model for text classification.
import sagemaker

# Define the path to the data in s3 (AVOID HARDCODING THE PATH)
s3_bucket = os.environ.get("S3_BUCKET")
s3_path = f"s3://{s3_bucket}/training_data/newsCorpora.csv"

# Save directly to S3 using the path you already have
output_dir = os.environ.get("S3_OUTPUT_DIR", "s3://hf-multiclass-text-classification-bucket-ak/output/")

# Model + tokenizer files
output_model_file = os.path.join(output_dir, "pt_distilbert_news.bin")
output_vocab_file = os.path.join(output_dir, "vocab_distilbert_news.bin") 

# Read the data from s3
df = pd.read_csv(s3_path, sep='\t', names=['ID', 'TITLE', 'URL', 'PUBLISHER', 'CATEGORY', 'STORY', 'HOSTNAME', 'TIMESTAMP'])

# Extracting the TITLE and CATEGORY columns
df = df[['TITLE', 'CATEGORY']]

lookup_table = {
    'e': 'entertainment',
    'b': 'business',
    't': 'science',
    'm': 'health'
}

# Map the categories to the lookup table
df['CATEGORY'] = df['CATEGORY'].map(lookup_table)

"""
    NOTE:
        When training a model, we may spend thousands of dollars training it, if the setup was incorrect to begin with and the model doesn't save to s3, then we waste
        resource and time. Hence, it is always a good practice to run a small model first to test the setup.
"""

# Sample 5% of the data
df = df.sample(frac=0.05, random_state=42)

# Reset the index of the dataframe
df = df.reset_index(drop=True)

# Categorical Encoding:
# Convert the categories to integers
encode_dict = {}

# Define a function to encode the categories
def encode_cat(x):
    if x not in encode_dict:
        encode_dict[x] = len(encode_dict)
    return encode_dict[x]

# Apply the function to the CATEGORY column
df['ENCODE_CATEGORY'] = df['CATEGORY'].apply(lambda x: encode_cat(x))

# Tokenizing titles:
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

class NewsDataset(Dataset): # Dataset class is from pyTorch, used for creating a dataset for the model to train on.
    def __init__(self, df, tokenizer, max_len):
        self.len = len(df)
        self.data = df
        self.tokenizer = tokenizer
        self.max_len = max_len
        
    def __getitem__(self, index):
        title = str(self.data.iloc[index, 0])
        title = " ".join(title.split())
        
        inputs = self.tokenizer.encode_plus(
            title,
            None,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_token_type_ids=True,
            return_attention_mask=True,
        )
        ids = inputs['input_ids']
        mask = inputs['attention_mask']
        
        return {
            'ids': torch.tensor(ids, dtype=torch.long),
            'mask': torch.tensor(mask, dtype=torch.long),
            'targets': torch.tensor(self.data.iloc[index, self.data.columns.get_loc("ENCODE_CATEGORY")], dtype=torch.long)
        }
    
    def __len__(self):
        return self.len

# Splitting the data into train and test sets
train_size = 0.8
train_dataset = df.sample(frac=train_size, random_state=42)
test_dataset = df.drop(train_dataset.index).reset_index(drop=True)

# Reset the index of the train and test datasets
train_dataset.reset_index(drop=True)

# Print the shape of the datasets
print(f'Full Dataset:{df.shape}')
print(f'Train Dataset: {train_dataset.shape}')
print(f'Test Dataset: {test_dataset.shape}')

# Define the parameters for the model
MAX_LEN = 512
TRAIN_BATCH_SIZE = 4
VALID_BATCH_SIZE = 2

# Create the training set
train_set = NewsDataset(train_dataset, tokenizer, MAX_LEN)
test_set = NewsDataset(test_dataset, tokenizer, MAX_LEN)

# Define the parameters for the data loader
train_parameters = {
    'batch_size': TRAIN_BATCH_SIZE,
    'batch_size': VALID_BATCH_SIZE,
    'shuffle': True,
    'num_workers': 0,
}

# Define the parameters for the test loader
test_parameters = {
    'batch_size': VALID_BATCH_SIZE,
    'shuffle': False,
    'num_workers': 2,
}

# Create the data loaders
train_loader = DataLoader(train_set, **train_parameters)
test_loader = DataLoader(test_set, **test_parameters)

class DistilBertClass(torch.nn.Module):     # We need to inherit from torch.nn.Module to build any custom model.
    def __init__(self):
        super(DistilBertClass,self).__init__()
        # DistilBERT model:
        self.l1 = DistilBertModel.from_pretrained('distilbert-base-uncased')
        
        # Pre-classifier layer:
        self.pre_classifier = torch.nn.Linear(768,768)

        # Dropout layer:
        self.dropout = torch.nn.Dropout(0.3)
        
        # Output layer:
        self.classifier = torch.nn.Linear(768,4)
        
    def forward(self, input_ids, attention_mask):   
        """Forward pass takes in input ids, as the distilbert model has a vocabulary reflecting the tokenized input ids, and 
        attention mask as its used to let the model know where to focus on.
        
        NOTE:
            We don't define the model / layers inside forward pass, as we want the model's parameters to be initialized once, and then be learned over during training through backpropagation.
        """
        
        output_1 = self.l1(input_ids=input_ids, attention_mask=attention_mask)
        hidden_state = output_1[0]
        pooler = hidden_state[:, 0] 
        """
        hidden_state has shape (batch, seq_len, hidden_dim)
        pooler has shape (batch, hidden_dim)
        [:, 0] is used to select the first token's hidden state for each sequence in the batch.
        NOTE:
            [CLS] token is the first token in the sequence, and it is used to represent the entire sequence. So, we take the first token's hidden 
            state to represent the entire sequence.
            
            Even with max_len=512, self-attention allows every token to exchange information with all others across layers,
            making each token embedding fully context-aware; however, the [CLS] token is explicitly trained to aggregate
            global sequence information, so its final hidden state is used as the fixed-size sentence representation
            passed to the classification head.
        """

        # Pre-classifier layer:
        pooler = self.pre_classifier(pooler)
        
        # Activation function:
        pooler = torch.nn.ReLU()(pooler)

        # Dropout layer:
        pooler = self.dropout(pooler)

        # Output layer:
        output = self.classifier(pooler)
        
        return output

# Calculating Accuracy
def calculate_accuracy(big_idx, targets):
    n_correct = (big_idx == targets).sum().item()
    return n_correct


def train(epoch, model, device, training_loader, optimizer, loss_function):
    tr_loss=0
    n_correct=0
    nb_tr_steps = 0
    nb_tr_examples=0
    model.train()
    
    for _, data in enumerate(training_loader, 0):
        ids = data['ids'].to(device, dtype=torch.long)         # input ids
        mask = data['mask'].to(device, dtype=torch.long)       # attention mask
        targets = data['targets'].to(device, dtype=torch.long) # true labels
        
        outputs = model(ids, mask) # predicted labels
        
        loss = loss_function(outputs, targets) # loss between predicted and true labels
        tr_loss += loss.item()
        big_val, big_idx = torch.max(outputs.data, dim=1)
        n_correct += calculate_accuracy(big_idx, targets)
        nb_tr_steps += 1
        nb_tr_examples += targets.size(0)
        
        if _%5000 == 0:
            loss_step = tr_loss/nb_tr_steps
            accuracy_step = (n_correct*100)/nb_tr_examples
            print(f"Training Loss per 5000 steps: {loss_step}")
            print(f"Training Accuracy per 5000 steps: {accuracy_step}")
        
        # Optimizing the model:
        optimizer.zero_grad() # Because, gradients are accumulated by default in PyTorch.
        
        # Backpropagation:
        loss.backward()
        
        # Updating the model's parameters:
        optimizer.step()
        
    # Calculating the loss and accuracy for the epoch:
    epoch_loss = tr_loss/nb_tr_steps
    epoch_accuracy = (n_correct*100)/nb_tr_examples
    print(f"Training Loss Epoch: {epoch_loss}")
    print(f"Training Accuracy Epoch: {epoch_accuracy}")
    
    return

def valid(epoch, model, device, loss_function):
    model.eval()
    n_correct=0
    tr_loss=0
    nb_tr_steps=0
    nb_tr_examples=0
    
    with torch.no_grad(): # No need to calculate gradients during forward pass, as we are not training the model, validation = forward pass only; no gradients updation.
        for _, data in enumerate(test_loader, 0):
            ids = data['ids'].to(device, dtype=torch.long)
            mask = data['mask'].to(device, dtype=torch.long)
            targets = data['targets'].to(device, dtype=torch.long)
            
            outputs = model(ids, mask).squeeze()       #squeeze() is used to remove any unexpected singleton dimensions. for example: (batch, 1) -> (batch,) <- this is a singleton dimension.
            
            loss = loss_function(outputs, targets)
            tr_loss += loss.item()
            big_val, big_idx = torch.max(outputs.data, dim=1)
            n_correct += calculate_accuracy(big_idx, targets)
            nb_tr_steps += 1
            nb_tr_examples += targets.size(0)
            
            if _%1000 == 0:
                loss_step = tr_loss/nb_tr_steps
                accuracy_step = (n_correct*100)/nb_tr_examples
                print(f"Validation Loss per 1000 steps: {loss_step}")
                print(f"Validation Accuracy per 1000 steps: {accuracy_step}")
                
            epoch_loss = tr_loss/nb_tr_steps
            epoch_accuracy = (n_correct*100) / nb_tr_examples
            print(f"Validation Loss Epoch: {epoch_loss}")
            print(f"Validation Accuracy Epoch: {epoch_accuracy}")            
            
    return

def main():
    # Parsing the arguments:
    parser = argparse.ArgumentParser()
    
    # Adding the arguments:
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--train_batch_size", type=int, default=4)
    parser.add_argument("--valid_batch_size", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=1e-05)
    
    args = parser.parse_args()
    """
        This is how we can pass the arguments to the script using CLI or SageMaker environment.
    """
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    model = DistilBertClass()
    
    model.to(device)
    
    LEARNING_RATE = 1e-05
    optimizer = torch.optim.Adam(params=model.parameters(), lr=LEARNING_RATE)
    
    loss_function = torch.nn.CrossEntropyLoss()
    
    # Train Loop
    EPOCHS = 4
    
    for epoch in range(EPOCHS):
        print(f"Starting epoch {epoch+1} of {EPOCHS}")
        train(epoch, model, device, train_loader, optimizer, loss_function)
        valid(epoch,model,device,loss_function)
        
    output_dir = os.environ['SM_MODEL_DIR']
    output_model_file = os.path.join(output_dir, "pt_distilbert_news.bin")
    
    output_vocab_file = os.path.join(output_dir, "vocab_distilbert_news.bin")
    
    torch.save(model.state_dict(), output_model_file)
    tokenizer.save_vocabulary(output_vocab_file)

    print(f"Model & tokenizer uploaded to {output_dir}")
    
if __name__ == "__main__":
    main()
    