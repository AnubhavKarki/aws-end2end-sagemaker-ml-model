from sagemaker.huggingface import HuggingFacePredictor

predictor = HuggingFacePredictor(endpoint_name="hf-multiclass-text-classification-endpoint-ak-v2-1")

response = predictor.predict({"inputs": "New major blackhole discovered in the universe."})
print(response)
