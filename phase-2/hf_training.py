# Training a Hugging Face Model

# Import libraries
import os
import torch
import transformers
import sagemaker
from sagemaker.huggingface import HuggingFace
import logging

# Suppress SageMaker config INFO messages
logging.getLogger('sagemaker.config').setLevel(logging.WARNING)

# from sagemaker import get_execution_role # Only works in AWS SageMaker Studio, not in local VS Code.

"""
    NOTE: get_execution_role() only works in AWS SageMaker Studio, not in local VS Code. Here we need to manually set the role as follows.
"""
# Use env vars instead of hardcoding
role = os.environ.get("AWS_ROLE_ARN")
bucket = os.environ.get("S3_BUCKET")
region = os.environ.get("AWS_REGION")
sagemaker_session = sagemaker.Session()

huggingface_estimator = HuggingFace(
    entry_point='script.py', # This will have the information about the model architecture, training data, loss function, and etc...
    source_dir='./',
    role=role,
    instance_count=1,
    instance_type='ml.p3.2xlarge',
    transformers_version='4.56.2',
    output_path='s3://hf-multiclass-text-classification-bucket-ak/output/',
    py_version='py312',
    pytorch_version='2.8.0',
    environment={
        "S3_BUCKET": "hf-multiclass-text-classification-bucket-ak",
        "AWS_ROLE_ARN": "arn:aws:iam::123456789012:role/YourSageMakerRole", # NOTE: Replace with your own IAM role ARN.
        "AWS_REGION": "ap-southeast-2"
    },
    hyperparameters={
        'epochs': 2,
        'train_batch_size': 4,
        'valid_batch_size': 2,
        'learning_rate': 1e-05,
        'learning_rate': 0.001,
    },
    enable_sagemaker_metrics=True
)

huggingface_estimator.fit() # This line will start the training process, and also start incurring charges.
