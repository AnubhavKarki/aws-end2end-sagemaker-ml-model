# Lambda Function
"""
Lambda function is used to load the test data from the S3 bucket and make predictions using the deployed model.
Generally, a lambda function only runs for 15 minutes, so we need to make sure that the function is efficient and does not take too long to run.

NOTE:
    Paste the code below into the AWS lambda and run it.
"""

# Import Libraries
import json
import boto3

def lambda_handler(event, context):
    sagemaker_runtime = boto3.client('sagemaker-runtime')
    
    body = json.loads(event['body'])

    headline = body['query']['headline']

    endpoint_name = "hf-multiclass-text-classification-endpoint-ak-v2-1"

    payload = json.dumps({"inputs": headline})

    response = sagemaker_runtime.invoke_endpoint(
        EndpointName = endpoint_name,
        ContentType = "application/json",
        Body = payload
    )

    result = json.loads(response['Body'].read().decode())

    return {
        'statusCode' : 200,
        'body' : json.dumps(result)
    }