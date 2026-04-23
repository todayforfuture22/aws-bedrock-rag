from __future__ import annotations

import boto3
from botocore.config import Config
from src.core.config import settings


def get_bedrock_runtime_client():
    return boto3.client(
        "bedrock-runtime",
        region_name=settings.aws_region,
        config=Config(retries={"max_attempts": 5, "mode": "standard"}),
    )
