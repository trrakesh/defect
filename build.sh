aws ecr create-repository --repository-name sdxl-lora 2>/dev/null || echo "Repository already exists or failed to create"

aws ecr get-login-password --region us-east-1 \
  | docker login --username AWS --password-stdin 113313528663.dkr.ecr.us-east-1.amazonaws.com

docker build -t sdxl-lora .

docker tag sdxl-lora:latest 113313528663.dkr.ecr.us-east-1.amazonaws.com/sdxl-lora:latest
docker push 113313528663.dkr.ecr.us-east-1.amazonaws.com/sdxl-lora:latest