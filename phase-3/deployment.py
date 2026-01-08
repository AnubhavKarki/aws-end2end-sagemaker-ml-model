# Deployment

# Import Libraries
import os
from sagemaker.huggingface import HuggingFaceModel

role = os.environ.get("AWS_ROLE_ARN")

model_s3_path = "s3://hf-multiclass-text-classification-bucket-ak/output/huggingface-pytorch-training-2026-01-07-11-05-30-300/output/model.tar.gz"

huggingface_model = HuggingFaceModel(
    model_data=model_s3_path,
    transformers_version="4.6.1",
    role=role,
    py_version="py36",
    pytorch_version="1.8.1",
    entry_point="inference.py",
    name="model-for-deployment-ak-v2-1",
)

predictor = huggingface_model.deploy(
    initial_instance_count=1,
    instance_type="ml.m5.xlarge",
    endpoint_name="hf-multiclass-text-classification-endpoint-ak-v2-1",
)