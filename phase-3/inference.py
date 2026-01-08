# Inference with the model

# Import libraries
import torch
import json
import os
from transformers import DistilBertTokenizer, DistilBertModel

MAX_LEN = 512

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

def model_fn(model_dir):
    """
    This function is used to load the model for inference.
    First we load the model architecture, and then we load the model weights.
    """
    print("Loading model from: ", model_dir)
    
    model = DistilBertClass()
    model_state_dict = torch.load(os.path.join(model_dir, "pytorch_distilbert_news.bin"), map_location = torch.device("cpu"))
    model.load_state_dict(model_state_dict)
    return model

def input_fn(request_body, request_content_type):
    """
    This function is used to load the input data for inference.
    First we load the input data from the request body, and then we return the input data.
    """
    if request_content_type == 'application/json':
        input_data = json.loads(request_body)
        sentence = input_data['inputs']
        
        return sentence
    else:
        raise ValueError(f"Unsupported content type: {request_content_type}")

def predict_fn(input_data, model):
    """
    This function is used to predict the sentiment of the input sentence.
    First we tokenize the input sentence, and then we pass it to the model.
    Finally we return the predicted sentiment.
    """
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    
    input_ids = tokenizer(input_data, return_tensors='pt').to(device)
    
    ids = input_ids['input_ids'].to(device)
    mask = input_ids['attention_mask'].to(device)
    
    model.eval()
    
    with torch.no_grad():
        outputs = model(ids, mask)
    
    probabilities = torch.softmax(outputs, dim=1).cpu().numpy()
    
    class_names = ["Business", "Science", "Entertainment", "Health"]
    predicted_class = probabilities.argmax(axis=1)[0]
    predicted_label = class_names[predicted_class]
    
    return {'predicted_label': predicted_label, 'probabilities': probabilities.tolist()}

def output_fn(prediction, response_content_type):
    """
    This function is used to return the prediction to the client.
    First we convert the prediction to a JSON object, and then we return the JSON object.
    """
    if response_content_type == 'application/json':
        return json.dumps(prediction), response_content_type
    else:
        raise ValueError(f"Unsupported content type: {response_content_type}")