import os
import time

import boto3

client = boto3.client("s3")
bucket = os.environ["WIKI_BUCKET"]
for attempt in range(60):
    try:
        client.head_bucket(Bucket=bucket)
        break
    except Exception:
        try:
            client.create_bucket(Bucket=bucket)
            break
        except Exception:
            if attempt == 59:
                raise
            time.sleep(1)
