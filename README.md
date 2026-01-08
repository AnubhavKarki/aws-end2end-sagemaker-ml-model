# Multi-Class Text Classification using AWS SageMaker

This project implements an end-to-end multi-class text classification pipeline using the News Aggregator dataset to classify news headlines into business, science, entertainment, and health categories. It leverages AWS SageMaker for model training and deployment with a DistilBERT model, AWS Lambda for serverless inference, S3 for data storage, CloudWatch for logging and monitoring, and custom load testing. The solution demonstrates full ML lifecycle management on AWS including data preprocessing, distributed training, real-time inference endpoints, and performance validation.

## Project Structure

```
aws-end2end-sageMaker-ml-model-deployment/
├── datasets/
│   ├── news+aggregator/
│   │   └── newsCorpora.csv          # Tab-delimited news headlines dataset
│   └── readme.txt
├── model/
│   ├── pytorch_distilbert_news.bin  # Trained DistilBERT model weights
│   └── vocab_distilbert_news.bin    # Tokenizer vocabulary
├── phase-1/                         # Exploratory Data Analysis
│   └── eda_multi-class-text-classification.py
├── phase-2/                         # SageMaker Model Training
│   ├── hf_training.py              # SageMaker estimator configuration
│   └── script.py                   # DistilBERT training logic
├── phase-3/                         # SageMaker Endpoint Deployment
│   ├── deployment.py               # Endpoint creation
│   ├── inference.py                # Real-time inference handler
│   ├── modelTest.py                # Endpoint testing
│   └── Deployment.png
├── phase-4/                         # Lambda & Load Testing
│   ├── lambdaFunc/
│   │   └── lambdaFunc.py           # Serverless inference function
│   ├── load-testing/
│   │   └── load_test.py            # Load test payload generator
│   └── test_inputs/                # Test payloads
│       ├── test_data_1.json
│       ├── test_data_2.json
│       ├── test_data_3.json
│       ├── test_data_4.json
│       ├── inputs.tar.gz
│       └── test_inputs.tar.gz
├── snippets/
│   └── tokenization_example.py     # Tokenization demonstration
├── requirements.txt
└── README.md
```

## AWS Services Required

| Service | Purpose | Configuration Required |
|---------|---------|------------------------|
| **S3** | Data storage, model artifacts | `hf-multiclass-text-classification-bucket-ak` bucket with training data at `training_data/newsCorpora.csv` |
| **SageMaker** | Training, deployment | IAM role with SageMaker, S3, CloudWatch permissions; `ml.p3.2xlarge` for training, `ml.m5.xlarge` for inference |
| **IAM** | Permissions | Execution role (`AWS_ROLE_ARN`) with SageMakerFullAccess, AmazonS3FullAccess, CloudWatchLogsFullAccess |
| **Lambda** | Serverless inference | Runtime timeout 15min, IAM role with SageMakerRuntime invoke permissions |
| **CloudWatch** | Logging, metrics | Automatic SageMaker metrics; Lambda logs; custom load test monitoring |
| **EC2** | Optional | Training on SageMaker managed instances (`ml.p3.2xlarge` GPU) |

## Phase 1: Data Exploration and Preprocessing

Analyzes the News Aggregator dataset (1M+ headlines) from S3 and visualizes category distribution.

```python
# phase-1/eda_multi-class-text-classification.py
s3_path = "s3://hf-multiclass-text-classification-bucket-ak/training_data/newsCorpora.csv"
df = pd.read_csv(s3_path, sep='\t', names=['ID','TITLE','URL','PUBLISHER','CATEGORY','STORY','HOSTNAME','TIMESTAMP'])

# Category mapping: b→business, t→science, e→entertainment, m→health
lookup_table = {'b': 'business', 't': 'science', 'e': 'entertainment', 'm': 'health'}
df_work = df[['TITLE', 'CATEGORY']].copy()
df_work['CATEGORY'] = df_work['CATEGORY'].map(lookup_table)

# Distribution visualization with seaborn/matplotlib
sns.countplot(data=df_work, x='CATEGORY')
```

**Key Insight**: Dataset is imbalanced (technology dominant), handled via stratified sampling during training.

## Phase 2: SageMaker Distributed Training

Trains DistilBERT on 5% dataset sample (40K headlines) using SageMaker managed spot instances.

```python
# phase-2/hf_training.py
huggingface_estimator = HuggingFace(
    entry_point='script.py',
    source_dir='./',
    role=role,                          # IAM execution role ARN
    instance_count=1,
    instance_type='ml.p3.2xlarge',     # GPU training instance
    transformers_version='4.56.2',
    py_version='py312',
    pytorch_version='2.8.0',
    output_path='s3://hf-multiclass-text-classification-bucket-ak/output/',
    hyperparameters={
        'epochs': 2,
        'train_batch_size': 4,
        'valid_batch_size': 2,
        'learning_rate': 1e-5
    }
)
huggingface_estimator.fit()  # Triggers training job
```

**Training Script** (`phase-2/script.py`) implements:
- DistilBERT with custom classification head (768→4 classes)
- 80/20 train/validation split
- CrossEntropyLoss + Adam optimizer
- Model artifacts saved to `SM_MODEL_DIR`

## Phase 3: Real-Time Inference Endpoint

Deploys trained model as SageMaker endpoint for <100ms latency predictions.

```python
# phase-3/deployment.py
huggingface_model = HuggingFaceModel(
    model_data="s3://hf-multiclass-text-classification-bucket-ak/output/.../model.tar.gz",
    role=role,
    transformers_version="4.6.1",
    pytorch_version="1.8.1",
    py_version="py36",
    entry_point="inference.py"
)

predictor = huggingface_model.deploy(
    initial_instance_count=1,
    instance_type="ml.m5.xlarge",
    endpoint_name="hf-multiclass-text-classification-endpoint-ak-v2-1"
)
```

**Inference Handler** (`phase-3/inference.py`) implements SageMaker contract:

```python
def model_fn(model_dir):
    model = DistilBertClass()
    model.load_state_dict(torch.load(os.path.join(model_dir, "pytorch_distilbert_news.bin")))
    return model

def predict_fn(input_data, model):
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    inputs = tokenizer(input_data, return_tensors='pt', max_length=512, truncation=True)
    outputs = model(**inputs)
    probs = torch.softmax(outputs, dim=1)
    return {
        'predicted_label': class_names[probs.argmax().item()],
        'probabilities': probs.tolist()
    }
```

**Test endpoint**:
```python
predictor = HuggingFacePredictor("hf-multiclass-text-classification-endpoint-ak-v2-1")
response = predictor.predict({"inputs": "New major blackhole discovered in the universe."})
# {'predicted_label': 'science', 'probabilities': [...]}
```

## Phase 4: Serverless Inference + Load Testing

### AWS Lambda Integration

Serverless wrapper around SageMaker endpoint:

```python
# phase-4/lambdaFunc/lambdaFunc.py
def lambda_handler(event, context):
    sagemaker_runtime = boto3.client('sagemaker-runtime')
    headline = json.loads(event['body'])['query']['headline']
    
    response = sagemaker_runtime.invoke_endpoint(
        EndpointName="hf-multiclass-text-classification-endpoint-ak-v2-1",
        ContentType="application/json",
        Body=json.dumps({"inputs": headline})
    )
    return {'statusCode': 200, 'body': response['Body'].read()}
```

### Load Testing

Generates test payloads and validates endpoint under concurrent load:

```bash
# phase-4/load-testing/load_test.py
python load_test.py  # Creates test_inputs/test_data_*.json + test_inputs.tar.gz
```

Sample payloads test all 4 classes:
- Business: "Tesla Stock Bounces Back After Earnings"
- Health: "Eating healthy is important"  
- Entertainment: "The Penguin is a great show"
- Science: "New Treatment for Cancer Discovered"

## Quick Start

1. **Prerequisites**:
   ```bash
   pip install -r requirements.txt
   export AWS_ROLE_ARN="arn:aws:iam::123456789012:role/YourSageMakerRole"
   export S3_BUCKET="hf-multiclass-text-classification-bucket-ak"
   export AWS_REGION="ap-southeast-2"
   ```

2. **Upload dataset** to `s3://$S3_BUCKET/training_data/newsCorpora.csv`

3. **Run phases sequentially**:
   ```bash
   cd phase-1 && python eda_multi-class-text-classification.py
   cd ../phase-2 && python hf_training.py
   cd ../phase-3 && python deployment.py
   cd ../phase-4/load-testing && python load_test.py
   ```

4. **Deploy Lambda**: Copy `lambdaFunc.py` to AWS Lambda console

## Architecutre:
## ![Architecture](/phase-3/Deployment.png)

## Cost Optimization Notes

- **Training**: `ml.p3.2xlarge` (~$3.06/hr) with 5% data sample completes in ~30min
- **Inference**: `ml.m5.xlarge` (~$0.23/hr) auto-scales with traffic
- **Storage**: Model artifacts ~500MB in S3 (standard storage $0.023/GB/month)
- **Lambda**: Free tier covers development; pay-per-invocation for production

## Monitoring and Logging

- **CloudWatch Metrics**: SageMaker CPU/GPU utilization, invocation latency, error rates
- **CloudWatch Logs**: Training job logs, Lambda execution logs, inference handler logs
- **S3 Events**: Model artifact versioning and access patterns

## Production Considerations

- Add **VPC configuration** for private endpoint access
- Implement **auto-scaling** policies based on invocation metrics
- Enable **model monitoring** for data drift detection
- Use **SageMaker Pipelines** for CI/CD automation
- Configure **CloudWatch alarms** for latency/error thresholds

## Relevant docs:
- [SageMaker HuggingFace Documentation](https://docs.aws.amazon.com/sagemaker/latest/dg/hugging-face.html)
- [SageMaker Endpoint Deployment](https://docs.aws.amazon.com/sagemaker/latest/dg/deploy-model.html)