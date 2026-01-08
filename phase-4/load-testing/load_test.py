# Load Test

# Import Libraries
import json
import tarfile
import os

input = [
    {"inputs": "Tesla Stock Bounces Back After Earnings"},
    {"inputs": "New Treatment for Cancer Discovered"},
    {"inputs": "The Penguin is a great show"},
    {"inputs": "Eating healthy is important"},
]

def create_json_files(data, dir_name="test_inputs"):
    os.makedirs(dir_name, exist_ok=True)
    for i, d in enumerate(data, start=1):
        filename = os.path.join(dir_name, f"test_data_{i}.json")
        with open(filename, 'w') as f:
            json.dump(d, f, indent=4)

def create_tar_file(input_dir, output_filename='test_inputs.tar.gz'):
    if not os.path.exists(input_dir):
        raise ValueError(f"Directory {input_dir} does not exist")
    
    output_path = os.path.join(input_dir, output_filename)
    with tarfile.open(output_path, 'w:gz') as tar:
        for file in os.listdir(input_dir):
            if file != output_filename:
                tar.add(os.path.join(input_dir, file), arcname=file)
    return output_path

def main():
    dir_name = "test_inputs"
    create_json_files(input, dir_name)
    create_tar_file(dir_name)

if __name__ == '__main__':
    main()
